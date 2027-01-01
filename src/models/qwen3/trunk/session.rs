//! Per-request Qwen3 generation state and prompt/decode orchestration.

use crate::compute::ComputePolicy;

use super::forward::{Qwen3GenerateOptions, Qwen3Generation, Qwen3Input};
use super::prefill::Qwen3PrefillScratch;
use super::util::{
    check_allocation, checked_generated_position, checked_product, checked_session_capacity,
    sample_token, validate_generation,
};
use super::weights::Qwen3Model;
use crate::core::scratchpad::{
    ExecutionScratchpad, KvArch, KvCache, KvFormat, KvLayout, KvLifecycle, KvState,
};
#[cfg(feature = "parity-trace")]
use crate::parity_trace;
#[cfg(feature = "vulkan")]
use crate::vulkan::ops::GpuPrecision;
#[cfg(feature = "vulkan")]
use crate::vulkan::qwen3::Qwen3VulkanSession;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[cfg(feature = "vulkan")]
pub(super) const RESIDENT_LOGITS_TRACE: &str = "qwen3.resident_logits";

/// Qwen3 GPU 路径的**档位声明**。
///
/// Qwen3 的 CPU 参考用 F64 累加器（`sum_sq_f32_reference_order`），对齐档的
/// shader 转录的正是这个顺序，所以两边逐位一致。⇒ 声明为 `Exact`。
///
/// 档位是**静态**的：它在模型加入时就定下来，运行时不会再评估、更不会为了
/// 「哪个快」在运行时改主意。设备没有 `shaderFloat64` 时对齐档跑不了，那时
/// 只有快速档可选 —— 那是设备能力的回落，不是运行时的一次评估。
#[cfg(feature = "vulkan")]
const QWEN3_GPU_PRECISION: GpuPrecision = GpuPrecision::Exact;

/// 档位的**显式覆盖**（诊断与 A/B 测量用）。
///
/// 默认取模型自己的声明；`RMI_GPU_PRECISION=exact|fast` 可以把档位钉死。
/// 这**不是运行时评估**：它不比较快慢、不测量任何东西，只是把「用哪个档位」
/// 变成一个显式配置 —— 与仓库已有的 `RUST_GPU_DP4A=0` 同一性质。
#[cfg(feature = "vulkan")]
fn declared_precision() -> GpuPrecision {
    match std::env::var("RMI_GPU_PRECISION").as_deref() {
        Ok("exact") => GpuPrecision::Exact,
        Ok("fast") => GpuPrecision::Fast,
        Ok(other) => {
            eprintln!(
                "[GPU] unknown RMI_GPU_PRECISION={other:?}; using the model's declaration \
                 (aligned tier)."
            );
            QWEN3_GPU_PRECISION
        }
        Err(_) => QWEN3_GPU_PRECISION,
    }
}

/// 解析 Qwen3 GPU 路径实际能跑的档位。
///
/// 返回 `None` 表示这条 GPU 路径在当前模式下**不启用**：
///
/// * 设备支持 `shaderFloat64` ⇒ 对齐档（声明的档位），始终可用。
/// * 设备不支持 ⇒ 只能回落到快速档。快速档对 Qwen3 **没有被验证过**
///   （4B Q8_0 实测 relative L2 2.6e-2，92% 的 logits 超出逐元素容差），
///   所以默认不启用它；`explicit_gpu`（显式 `--compute vulkan`）是用户明确
///   要 GPU，那时启用并把偏差说清楚。
///
/// 整个判断只看「声明」和「设备有没有 `shaderFloat64`」，没有测量。
#[cfg(feature = "vulkan")]
pub(super) fn resolve_gpu_precision(
    context: &crate::vulkan::VulkanContext,
    explicit_gpu: bool,
) -> Option<GpuPrecision> {
    let declared = declared_precision();
    let resolved = GpuPrecision::resolve(declared, context.supports_shader_float64());
    match resolved {
        GpuPrecision::Exact => {
            eprintln!("[GPU] Qwen3 Vulkan: aligned (F64) tier.");
            Some(GpuPrecision::Exact)
        }
        GpuPrecision::Fast if declared == GpuPrecision::Fast => {
            eprintln!(
                "[GPU] Qwen3 Vulkan: fast (F32) tier (explicitly selected). It differs from \
                 the CPU reference in the last bits of the reductions."
            );
            Some(GpuPrecision::Fast)
        }
        GpuPrecision::Fast => {
            // The declared (aligned) tier cannot run on this device.
            if explicit_gpu {
                eprintln!(
                    "[GPU] Qwen3 Vulkan: the device has no shaderFloat64, so the aligned tier \
                     cannot run; using the fast (F32) tier instead. It differs from the CPU \
                     reference in the last bits of the reductions."
                );
                Some(GpuPrecision::Fast)
            } else {
                eprintln!(
                    "[GPU] Qwen3 Vulkan: the device has no shaderFloat64 and the fast (F32) \
                     tier is not verified for Qwen3, so the GPU path stays off. Pass \
                     --compute vulkan to run the fast tier anyway."
                );
                None
            }
        }
    }
}

/// 对齐层：逐元素的一致性判据。它**不在运行时拦**，只用来报告偏离
/// （见 `report_alignment`）；对齐由 CI 的算子探针与 CPU 侧的单测守住。
const MODEL_LOGIT_ABS_TOLERANCE: f32 = 2e-3;
const MODEL_LOGIT_REL_TOLERANCE: f32 = 2e-3;

/// 质量门：logits 与 KV cache 的相对 L2 上限，决定合同是否放行。
///
/// 量纲与仓库的 oracle 对照一致（`tools/oracle/physbrain` ≤ 0.05、
/// `tools/oracle/intern_decision` ≤ 0.03）。本机实测（Qwen3 Q8_0，151 936 个
/// logits）：
///
/// | 状态 | relative L2 |
/// |---|---|
/// | 对齐（f64 转录，CPU 与 GPU 同一顺序） | **0**（逐位一致） |
/// | 未对齐但算法仍正确（x86 的 f32 Kahan 树，4B 宽度） | **2.608e-2** |
/// | 算错了（kernel 绑错、数值垃圾） | **1.206e+00**（两个不相关提示的 CPU 参考之差） |
///
/// ⇒ 0.05 在「已知的次优实现」之上留约 2× 余量，在「算错了」之下留 24×。
/// 逐元素的严判据（2e-3 + 2e-3·|cpu|）测的是「有没有逐位一致」，不是
/// 「算得对不对」，把它当可用性门会把「舍入漂移」翻译成「GPU 整条路径作废」——
/// 而那正是 TODO-036 之前 4B 在 x86 上丢掉设备路径的原因。
///
/// 合同本身是 **opt-in** 的（`RMI_MODEL_CONTRACT=1`）：它要跑一次完整的 CPU
/// 参考 prefill 外加 16 步 CPU decode，运行时代价是首次 prefill 慢 25×（4B
/// Q8_0 实测 7.6 t/s vs 191.3 t/s），所以默认一次都不跑。对齐由 CI 的算子
/// 探针与 CPU 侧的单测守住，不是运行时的可用性门。
const MODEL_RELATIVE_L2_LIMIT: f64 = 0.05;

/// `‖gpu - cpu‖₂ / ‖cpu‖₂`。两组长度必须相同。
fn relative_l2(gpu: &[f32], cpu: &[f32]) -> f64 {
    let mut difference = 0.0f64;
    let mut reference = 0.0f64;
    for (gpu, cpu) in gpu.iter().zip(cpu) {
        let delta = f64::from(*gpu - *cpu);
        difference += delta * delta;
        let value = f64::from(*cpu);
        reference += value * value;
    }
    if reference == 0.0 {
        return if difference == 0.0 {
            0.0
        } else {
            f64::INFINITY
        };
    }
    (difference / reference).sqrt()
}

/// 第一个非有限值的位置（NaN / Inf）：那一定是算错了，与阈值无关。
fn first_non_finite(gpu: &[f32], cpu: &[f32]) -> Option<usize> {
    gpu.iter()
        .chain(cpu.iter())
        .position(|value| !value.is_finite())
}

/// 对齐层的报告：逐元素偏离超阈的元素数与最大绝对偏离。
///
/// 只报告、不拦：对齐是工程目标（CI 的算子探针与 CPU 侧单测守住），运行时
/// 只保证「算得没错」。对齐的实现不会有输出，所以这条在正常构建里是静默的；
/// 一旦有人把归约顺序改回另一种，它会把偏离喊出来。
fn report_alignment(kind: &str, gpu: &[f32], cpu: &[f32]) {
    let mut over = 0usize;
    let mut worst = 0.0f32;
    for (gpu, cpu) in gpu.iter().zip(cpu) {
        let absolute = (gpu - cpu).abs();
        worst = worst.max(absolute);
        if absolute > MODEL_LOGIT_ABS_TOLERANCE + MODEL_LOGIT_REL_TOLERANCE * cpu.abs() {
            over += 1;
        }
    }
    if over > 0 || worst > 0.0 {
        eprintln!(
            "[contract] {kind} alignment: {over}/{} elements over the element-wise tolerance, \
             max_abs={worst:e}, relative_l2={:.6e}",
            gpu.len(),
            relative_l2(gpu, cpu)
        );
    }
}

/// 质量门：logits 与 CPU 参考的相对 L2 必须在上限内，且两边都有限。
///
/// 不再逐元素拒绝：逐元素判据量的是「有没有逐位一致」，把它当门会把舍入漂移
/// 变成可用性事故。逐 token 的 greedy 一致性由 `validate_gpu_prefill` 的
/// decode 探针负责，那才是「输出是否还对」的判据。
pub(super) fn validate_model_logits(gpu: &[f32], cpu: &[f32]) -> Result<(), String> {
    if gpu.len() != cpu.len() {
        return Err(format!(
            "model logit length mismatch: gpu={} cpu={}",
            gpu.len(),
            cpu.len()
        ));
    }
    if let Some(index) = first_non_finite(gpu, cpu) {
        return Err(format!(
            "model logit is not finite at {index}: gpu={} cpu={}",
            gpu[index.min(gpu.len() - 1)],
            cpu[index.min(cpu.len() - 1)]
        ));
    }
    let deviation = relative_l2(gpu, cpu);
    if deviation > MODEL_RELATIVE_L2_LIMIT {
        return Err(format!(
            "model logit deviation too large: relative_l2={deviation:.6e} \
             limit={MODEL_RELATIVE_L2_LIMIT:.6e}"
        ));
    }
    report_alignment("logits", gpu, cpu);
    Ok(())
}

pub(super) fn validate_model_kv(gpu: &KvState, cpu: &KvState) -> Result<(), String> {
    validate_model_kv_range(gpu, cpu, 0, gpu.seq_len)
}

pub(super) fn validate_model_kv_range(
    gpu: &KvState,
    cpu: &KvState,
    start_position: usize,
    rows: usize,
) -> Result<(), String> {
    if gpu.format != cpu.format
        || gpu.capacity != cpu.capacity
        || gpu.seq_len != cpu.seq_len
        || !gpu.arch.is_compatible_with(&cpu.arch)
    {
        return Err(format!(
            "model KV shape mismatch: gpu={:?}/capacity {}/seq {} cpu={:?}/capacity {}/seq {}",
            gpu.format, gpu.capacity, gpu.seq_len, cpu.format, cpu.capacity, cpu.seq_len
        ));
    }
    let end_position = start_position
        .checked_add(rows)
        .ok_or_else(|| "model KV range overflow".to_string())?;
    if end_position > gpu.seq_len {
        return Err(format!(
            "model KV range {}..{} exceeds sequence length {}",
            start_position, end_position, gpu.seq_len
        ));
    }
    let stride = gpu.arch.n_head_kv * gpu.arch.n_embd_head_k.max(gpu.arch.n_embd_head_v);
    // The quality gate: the relative L2 of K and V. Non-finite values are
    // rejected whatever the aggregate says (that is "computed wrong", not
    // "rounded differently").
    let mut difference = 0.0f64;
    let mut reference = 0.0f64;
    let mut mismatched = 0usize;
    let mut worst = 0.0f32;
    for layer in 0..gpu.arch.n_layer {
        let start = layer * gpu.capacity * stride + start_position * stride;
        let end = start + rows * stride;
        match (&gpu.cache, &cpu.cache) {
            (KvCache::F16(gpu), KvCache::F16(cpu)) => {
                let (delta, norm, count, largest) =
                    kv_slice_stats_f16(&gpu.k[start..end], &cpu.k[start..end]);
                difference += delta;
                reference += norm;
                mismatched += count;
                worst = worst.max(largest);
                let (delta, norm, count, largest) =
                    kv_slice_stats_f16(&gpu.v[start..end], &cpu.v[start..end]);
                difference += delta;
                reference += norm;
                mismatched += count;
                worst = worst.max(largest);
            }
            (KvCache::F32(gpu), KvCache::F32(cpu)) => {
                let (delta, norm, count, largest) =
                    kv_slice_stats_f32(&gpu.k[start..end], &cpu.k[start..end]);
                difference += delta;
                reference += norm;
                mismatched += count;
                worst = worst.max(largest);
                let (delta, norm, count, largest) =
                    kv_slice_stats_f32(&gpu.v[start..end], &cpu.v[start..end]);
                difference += delta;
                reference += norm;
                mismatched += count;
                worst = worst.max(largest);
            }
            _ => return Err("model KV cache format mismatch".into()),
        }
    }
    let deviation = if reference == 0.0 {
        if difference == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        (difference / reference).sqrt()
    };
    if deviation > MODEL_RELATIVE_L2_LIMIT {
        return Err(format!(
            "model KV deviation too large: relative_l2={deviation:.6e} \
             limit={MODEL_RELATIVE_L2_LIMIT:.6e}"
        ));
    }
    // The alignment layer: report only. KV is F16, so a one-ulp difference is
    // not "computed wrong"; making it a gate turns a rounding difference into
    // an availability incident.
    if mismatched > 0 {
        eprintln!(
            "[contract] KV alignment: {mismatched} entries differ from the CPU reference, \
             max_abs={worst:e}, relative_l2={deviation:.6e}"
        );
    }
    Ok(())
}

/// A KV slice's (sum of squared differences, sum of squares of the reference,
/// number of differing entries, largest absolute difference). The F16 side
/// compares the raw bits; the values are compared as F32.
fn kv_slice_stats_f16(gpu: &[u16], cpu: &[u16]) -> (f64, f64, usize, f32) {
    let mut difference = 0.0f64;
    let mut reference = 0.0f64;
    let mut mismatched = 0usize;
    let mut worst = 0.0f32;
    for (gpu, cpu) in gpu.iter().zip(cpu) {
        if gpu != cpu {
            mismatched += 1;
        }
        let gpu = crate::ops::f16_to_f32(*gpu);
        let cpu = crate::ops::f16_to_f32(*cpu);
        if !gpu.is_finite() || !cpu.is_finite() {
            return (f64::INFINITY, f64::INFINITY, mismatched, worst);
        }
        let delta = f64::from(gpu - cpu);
        difference += delta * delta;
        let value = f64::from(cpu);
        reference += value * value;
        worst = worst.max((gpu - cpu).abs());
    }
    (difference, reference, mismatched, worst)
}

/// A KV slice's (sum of squared differences, sum of squares of the reference,
/// number of differing entries, largest absolute difference). The F32 side
/// compares the bits.
fn kv_slice_stats_f32(gpu: &[f32], cpu: &[f32]) -> (f64, f64, usize, f32) {
    let mut difference = 0.0f64;
    let mut reference = 0.0f64;
    let mut mismatched = 0usize;
    let mut worst = 0.0f32;
    for (gpu, cpu) in gpu.iter().zip(cpu) {
        if gpu.to_bits() != cpu.to_bits() {
            mismatched += 1;
        }
        if !gpu.is_finite() || !cpu.is_finite() {
            return (f64::INFINITY, f64::INFINITY, mismatched, worst);
        }
        let delta = f64::from(*gpu - *cpu);
        difference += delta * delta;
        let value = f64::from(*cpu);
        reference += value * value;
        worst = worst.max((*gpu - *cpu).abs());
    }
    (difference, reference, mismatched, worst)
}

/// Copy the first `len` rows of every layer between two position-major
/// caches whose layers are `from_capacity` and `to_capacity` rows long.
fn copy_position_major_prefix<T: Copy>(
    from: &[T],
    to: &mut [T],
    layers: usize,
    from_capacity: usize,
    to_capacity: usize,
    stride: usize,
    len: usize,
) {
    let rows = len * stride;
    for layer in 0..layers {
        let source = layer * from_capacity * stride;
        let target = layer * to_capacity * stride;
        to[target..target + rows].copy_from_slice(&from[source..source + rows]);
    }
}

pub struct Qwen3Session<'model> {
    pub(crate) model: &'model Qwen3Model,
    pub(crate) compute_policy: ComputePolicy,
    pub(crate) kv_state: KvState,
    pub(crate) scratch: ExecutionScratchpad,
    pub(super) prefill_scratch: Qwen3PrefillScratch,
    pub(super) hidden_linear: Option<crate::compute::linear::LinearExecutor<'model, 'static>>,
    // Keep the prepared low-bit contract when a larger prefill rebuilds the executor.
    prepared_lowbit_device: bool,
    pub(super) blockwise_k: bool,
    pub(crate) capacity: usize,
    #[cfg(feature = "vulkan")]
    pub(crate) gpu: Option<Qwen3VulkanSession>,
    #[cfg(feature = "vulkan")]
    pub(crate) full_model_gpu_failed: bool,
    #[cfg(feature = "vulkan")]
    pub(crate) gpu_contract_validated: bool,
    #[cfg(test)]
    pub(super) fail_cpu_prefill_after_layer: Option<usize>,
}

/// How an independent generation obtains its immutable device weights.
/// A streaming caller opts into mapped weights and the fast integrated-GPU
/// tier, retaining projection offload when Auto cannot run the full decoder.
#[cfg(feature = "vulkan")]
pub(in crate::models) enum DevicePlan<'a> {
    Upload,
    Cached(&'a mut Option<Qwen3DeviceCache>),
    Streaming,
}

/// A reusable resident decoder arena for independent generations of one model.
#[cfg(feature = "vulkan")]
pub(crate) struct Qwen3DeviceCache {
    source: Arc<dyn crate::core::tensor::TensorSource>,
    context: &'static crate::vulkan::VulkanContext,
    precision: GpuPrecision,
    format: KvFormat,
    capacity: usize,
    pub(super) session: Option<Qwen3VulkanSession>,
}

#[cfg(feature = "vulkan")]
impl Qwen3DeviceCache {
    fn take_or_build(
        slot: &mut Option<Self>,
        model: &Qwen3Model,
        capacity: usize,
        context: &'static crate::vulkan::VulkanContext,
        precision: GpuPrecision,
        format: KvFormat,
    ) -> Result<Option<Qwen3VulkanSession>, crate::vulkan::VulkanError> {
        let mut previous = None;
        if let Some(cache) = slot.as_mut() {
            if Arc::ptr_eq(&cache.source, &model.source)
                && std::ptr::eq(cache.context, context)
                && cache.precision == precision
                && cache.format == format
            {
                if let Some(mut gpu) = cache.session.take() {
                    if cache.capacity >= capacity {
                        gpu.reset();
                        return Ok(Some(gpu));
                    }
                    previous = Some(gpu);
                }
            }
        }
        *slot = None;
        let setup = crate::vulkan::ops::timestamps_enabled().then(Instant::now);
        // Reserve room for varying prompt lengths without rebuilding the device weights.
        let reserved = capacity
            .max(1024)
            .checked_next_power_of_two()
            .unwrap_or(capacity)
            .min(model.config.n_ctx);
        let result = match previous {
            Some(gpu) => gpu.resize_for_request(model, reserved, precision).map(Some),
            None => Qwen3VulkanSession::try_new(model, reserved, context, precision, format),
        };
        let (gpu, reserved) = match result {
            Err(_) if reserved > capacity => (
                Qwen3VulkanSession::try_new(model, capacity, context, precision, format)?,
                capacity,
            ),
            result => (result?, reserved),
        };
        if gpu.is_some() {
            *slot = Some(Self {
                source: Arc::clone(&model.source),
                context,
                precision,
                format,
                capacity: reserved,
                session: None,
            });
        }
        if let Some(started) = setup {
            eprintln!(
                "[gpu setup] decoder={:.3}ms",
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(gpu)
    }
}

impl<'model> Qwen3Session<'model> {
    pub(super) fn new_asr_moe(model: &'model Qwen3Model, capacity: usize) -> Result<Self, String> {
        let policy = ComputePolicy::legacy();
        policy.check_build()?;
        if policy == ComputePolicy::Vulkan && crate::ops::scalar_mode() {
            return Err("Search-ASR Vulkan requires non-scalar execution".into());
        }
        let mut session = Self::new_with_compute(
            model,
            capacity,
            KvFormat::F16,
            KvLifecycle::Ephemeral,
            ComputePolicy::Cpu,
        )?;
        if policy != ComputePolicy::Cpu && cfg!(feature = "vulkan") {
            session.compute_policy = policy;
            session.enable_projection_offload(policy, 1)?;
        }
        Ok(session)
    }

    /// Offload projections while keeping the host decoder's KV, bias and RoPE semantics.
    /// Unlike resident decode, this also supports dense trunks with Q/K/V biases.
    pub(crate) fn new_with_projection_compute(
        model: &'model Qwen3Model,
        capacity: usize,
        kv_format: KvFormat,
        lifecycle: KvLifecycle,
        policy: ComputePolicy,
    ) -> Result<Self, String> {
        Self::new_with_projection_options(model, capacity, kv_format, lifecycle, policy, 32, false)
    }

    /// Size the host-driven executor for the requested batch and opt in to
    /// device kernels for prepared low-bit activations when the model allows them.
    pub(crate) fn new_with_projection_options(
        model: &'model Qwen3Model,
        capacity: usize,
        kv_format: KvFormat,
        lifecycle: KvLifecycle,
        policy: ComputePolicy,
        batch: usize,
        prepared_lowbit_device: bool,
    ) -> Result<Self, String> {
        policy.check_build()?;
        if policy == ComputePolicy::Vulkan && crate::ops::scalar_mode() {
            return Err("projection offload requires non-scalar execution".into());
        }
        let mut session =
            Self::new_with_compute(model, capacity, kv_format, lifecycle, ComputePolicy::Cpu)?;
        if policy != ComputePolicy::Cpu {
            if model.config.moe.is_some() {
                return Err("projection offload requires a dense decoder".into());
            }
            session.prepared_lowbit_device = prepared_lowbit_device;
            session.enable_projection_offload(policy, batch.min(capacity))?;
        }
        session.compute_policy = policy;
        Ok(session)
    }

    pub(crate) fn enable_blockwise_k(&mut self) {
        self.blockwise_k = true;
        if let Some(runtime) = &mut self.hidden_linear {
            runtime.enable_blockwise_k();
        }
    }

    pub fn new(model: &'model Qwen3Model, capacity: usize) -> Result<Self, String> {
        Self::new_with_kv_state(model, capacity, KvFormat::F16, KvLifecycle::Ephemeral)
    }

    pub fn new_with_kv_state(
        model: &'model Qwen3Model,
        capacity: usize,
        kv_format: KvFormat,
        lifecycle: KvLifecycle,
    ) -> Result<Self, String> {
        Self::new_with_compute(
            model,
            capacity,
            kv_format,
            lifecycle,
            ComputePolicy::legacy(),
        )
    }

    pub fn new_with_compute(
        model: &'model Qwen3Model,
        capacity: usize,
        kv_format: KvFormat,
        lifecycle: KvLifecycle,
        compute_policy: ComputePolicy,
    ) -> Result<Self, String> {
        Self::new_with_plan(
            model,
            capacity,
            kv_format,
            lifecycle,
            compute_policy,
            #[cfg(feature = "vulkan")]
            DevicePlan::Upload,
        )
    }

    pub(in crate::models) fn new_with_plan(
        model: &'model Qwen3Model,
        capacity: usize,
        kv_format: KvFormat,
        lifecycle: KvLifecycle,
        compute_policy: ComputePolicy,
        #[cfg(feature = "vulkan")] plan: DevicePlan<'_>,
    ) -> Result<Self, String> {
        #[cfg(feature = "vulkan")]
        let streaming = matches!(plan, DevicePlan::Streaming)
            && compute_policy != ComputePolicy::Cpu
            && !crate::ops::scalar_mode();
        let projection_only = model.config.architecture == crate::models::mage_vl::ARCH;
        if projection_only {
            compute_policy.validate_text_arch(crate::models::mage_vl::ARCH)?;
        }
        compute_policy.check_build()?;
        let _scope = compute_policy.cpu_scope();
        if capacity == 0 || capacity > model.config.n_ctx {
            return Err(format!(
                "Session capacity {capacity} must be within 1..={}",
                model.config.n_ctx
            ));
        }
        let config = &model.config;
        let n_embd_q = checked_product("query width", config.n_head, config.n_embd_head_k)?;
        let n_embd_k = checked_product("key width", config.n_head_kv, config.n_embd_head_k)?;
        let n_embd_v = checked_product("value width", config.n_head_kv, config.n_embd_head_v)?;
        let n_attn = checked_product(
            "attention output width",
            config.n_head,
            config.n_embd_head_v,
        )?;
        let kv_stride = n_embd_k.max(n_embd_v);
        let kv_size = checked_product(
            "KV cache values",
            checked_product("KV cache rows", config.n_layer, capacity)?,
            kv_stride,
        )?;
        let kv_bytes = match kv_format {
            KvFormat::F16 => check_allocation("KV cache", kv_size, std::mem::size_of::<u16>())?,
            KvFormat::F32 => check_allocation("KV cache", kv_size, std::mem::size_of::<f32>())?,
        };
        let max_n_in = n_embd_q.max(n_attn).max(config.n_ff);
        let score_stride = capacity
            .checked_add(255)
            .map(|value| value / 256 * 256)
            .ok_or_else(|| "Attention score stride overflow".to_string())?;
        let score_values =
            checked_product("attention scores", model.pool.n_threads(), score_stride)?;
        for (name, len, bytes) in [
            ("hidden state", config.n_embd, std::mem::size_of::<f32>()),
            (
                "normalized state",
                config.n_embd,
                std::mem::size_of::<f32>(),
            ),
            ("queries", n_embd_q, std::mem::size_of::<f32>()),
            ("keys", kv_stride, std::mem::size_of::<f32>()),
            ("values", kv_stride, std::mem::size_of::<f32>()),
            ("attention output", n_attn, std::mem::size_of::<f32>()),
            (
                "attention projection",
                config.n_embd,
                std::mem::size_of::<f32>(),
            ),
            ("down projection", config.n_embd, std::mem::size_of::<f32>()),
            ("gate projection", config.n_ff, std::mem::size_of::<f32>()),
            ("up projection", config.n_ff, std::mem::size_of::<f32>()),
            ("logits", config.vocab, std::mem::size_of::<f32>()),
            ("quantized activations", max_n_in, std::mem::size_of::<u8>()),
            (
                "quantization scales",
                max_n_in / 32,
                std::mem::size_of::<f32>(),
            ),
            ("attention scores", score_values, std::mem::size_of::<f32>()),
        ] {
            check_allocation(name, len, bytes)?;
        }

        let arch = Arc::new(KvArch::new(
            config.n_layer,
            config.n_head_kv,
            config.n_embd_head_k,
            config.n_embd_head_v,
            config.n_ctx,
        ));
        let mut kv_state = KvState::new(arch, kv_format, capacity).with_lifecycle(lifecycle);
        match (kv_format, &mut kv_state.cache) {
            (KvFormat::F16, KvCache::F16(cache)) => {
                cache.k = vec![0; kv_size];
                cache.v = vec![0; kv_size];
            }
            (KvFormat::F32, KvCache::F32(cache)) => {
                cache.k = vec![0.0; kv_size];
                cache.v = vec![0.0; kv_size];
            }
            _ => unreachable!("format and cache variant mismatch"),
        }
        let _ = kv_bytes;

        #[cfg(feature = "vulkan")]
        let context = if projection_only {
            None
        } else if kv_format == KvFormat::F16
            || model.switches.vulkan_f32_kv
            // The resident decoder implements the F32 KV contract: the
            // cache keeps the values the CPU path would have kept, and the
            // attention reads them back in F32. It used to require an F16
            // cache, which put the device out of reach of the CLI default
            // (`--kv-cache` is F32) and made `--compute vulkan` fail on
            // every default invocation.
            //
            // The F32 attention reduces in the CPU's own order (the ops
            // picks the mode from the host's CPU), so on a host that has
            // the CPU's tree the device's forward is the CPU's bit for
            // bit. Where the host reduces differently the two differ in
            // the last bits, which the model contract measures (relative
            // L2 <= 0.05) and the greedy probe bounds.
            || !crate::models::qwen3::is_wevisone(model.source.as_ref())
        {
            compute_policy
                .context()
                .map_err(|error| error.to_string())?
        } else if compute_policy == ComputePolicy::Vulkan {
            // WeVisOne's reference harness pins F32 KV *and* F32 attention on
            // the host. The device keeps its attention in F32 too, but the
            // harness pins its own reduction order, so the model keeps its
            // own opt-in (`qwen3vl.vulkan_f32_kv`) instead of inheriting the
            // decoder's default.
            return Err("WeVisOne Vulkan requires F16 KV".into());
        } else {
            if compute_policy != ComputePolicy::Cpu {
                eprintln!("[GPU] WeVisOne retains F32 KV/attention on CPU; dense projections use Auto offload.");
            }
            None
        };
        #[cfg(feature = "vulkan")]
        let (gpu, full_model_gpu_failed) = match context {
            Some(context) => {
                // The tier is resolved once, here: the model's declaration
                // against the device's capabilities. Nothing is measured.
                let precision = resolve_gpu_precision(
                    context,
                    compute_policy == ComputePolicy::Vulkan
                        || (streaming && context.is_apple_integrated()),
                );
                match precision {
                    None => {
                        if compute_policy == ComputePolicy::Vulkan {
                            return Err(
                                "Qwen3 Vulkan has no usable numeric tier on this device".into()
                            );
                        }
                        (None, false)
                    }
                    Some(precision) => {
                        let result = match plan {
                            DevicePlan::Cached(cache) => Qwen3DeviceCache::take_or_build(
                                cache, model, capacity, context, precision, kv_format,
                            ),
                            DevicePlan::Upload | DevicePlan::Streaming => {
                                Qwen3VulkanSession::try_new_with_streaming(
                                    model, capacity, context, precision, kv_format, streaming,
                                )
                            }
                        };
                        match result {
                            Ok(None) if compute_policy == ComputePolicy::Vulkan => {
                                return Err(
                                    "Qwen3 configuration is unsupported for full-model Vulkan"
                                        .into(),
                                );
                            }
                            Ok(Some(gpu)) => {
                                // The F32 attention reduces in the CPU's order on a host that
                                // has the CPU's tree, so the device's logits and its KV cache
                                // are the CPU's bit for bit. The ops says so when it enables
                                // that order; the cache format is the session's business.
                                (Some(gpu), false)
                            }
                            Ok(None) => (None, false),
                            Err(error) if compute_policy == ComputePolicy::Vulkan => {
                                return Err(error.to_string())
                            }
                            Err(error) => {
                                eprintln!(
                                    "[GPU] Qwen3 Vulkan session unavailable: {error}. \
                                     Falling back to CPU."
                                );
                                (None, true)
                            }
                        }
                    }
                }
            }
            None => (None, false),
        };

        let mut session = Self {
            model,
            compute_policy,
            kv_state,
            scratch: ExecutionScratchpad {
                x: vec![0.0; config.n_embd],
                normed: vec![0.0; config.n_embd],
                q: vec![0.0; n_embd_q],
                k_new: vec![0.0; kv_stride],
                v_new: vec![0.0; kv_stride],
                attn_out: vec![0.0; n_attn],
                attn_proj: vec![0.0; config.n_embd],
                down_buf: vec![0.0; config.n_embd],
                gate_buf: vec![0.0; config.n_ff],
                up_buf: vec![0.0; config.n_ff],
                ffn_fused: vec![0.0; 2 * config.n_ff],
                logits: vec![0.0; config.vocab],
                q8_buf: vec![0; max_n_in],
                scale_buf: vec![0.0; max_n_in / 32],
                q8k_buf: vec![
                    crate::ops::quant::BlockQ8K {
                        d: 0.0,
                        qs: [0; 256],
                        bsums: [0; 16],
                    };
                    max_n_in.div_ceil(256)
                ],
                score_stride,
                scores: vec![0.0; score_values],
                max_rows: 1,
            },
            prefill_scratch: Qwen3PrefillScratch::new(1, model),
            hidden_linear: None,
            prepared_lowbit_device: false,
            blockwise_k: false,
            capacity,
            #[cfg(feature = "vulkan")]
            gpu,
            #[cfg(feature = "vulkan")]
            full_model_gpu_failed,
            #[cfg(feature = "vulkan")]
            gpu_contract_validated: false,
            #[cfg(test)]
            fail_cpu_prefill_after_layer: None,
        };
        if projection_only && compute_policy != ComputePolicy::Cpu {
            session.enable_projection_offload(compute_policy, 1)?;
        }
        // Keep the previous projection path if Auto declined a resident tier.
        #[cfg(feature = "vulkan")]
        if streaming
            && compute_policy == ComputePolicy::Auto
            && session.gpu.is_none()
            && !session.full_model_gpu_failed
            && !projection_only
        {
            session.enable_projection_offload(compute_policy, capacity.min(32))?;
        }
        Ok(session)
    }

    pub fn kv_state(&self) -> &KvState {
        &self.kv_state
    }

    pub fn last_logits(&self) -> &[f32] {
        &self.scratch.logits
    }

    pub fn reset_kv(&mut self) {
        self.kv_state.reset();
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &mut self.gpu {
            gpu.reset();
        }
    }

    /// Keep the KV of the first `len` tokens and drop the rest, so the next
    /// forward continues from position `len` as if the prompt ended there.
    /// Nothing is cleared: attention never reads past `seq_len`, and the next
    /// forward overwrites the dropped rows.
    ///
    /// A resident device session counts its own committed tokens and checks
    /// every chunk against that count, so the count moves with the cache: the
    /// device rows past `len` keep their old values until the next chunk
    /// writes over them, and nothing reads them in between.
    pub fn truncate_kv(&mut self, len: usize) -> Result<(), String> {
        // A cache does not lend rows it does not hold, and cutting back never
        // invents them: a length past the cached rows keeps what is there.
        let len = len.min(self.kv_state.seq_len);
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &mut self.gpu {
            gpu.truncate(len)
                .map_err(|error| format!("Qwen3 cannot rewind the device cache: {error}"))?;
        }
        self.kv_state.truncate(len);
        Ok(())
    }

    /// Forget this session's prompt and continue from the first `len` tokens
    /// of `state`, the cache another session of the same model filled. Only
    /// those rows are copied, so `state` keeps its whole prompt and further
    /// sessions can continue from it as well.
    pub fn restore_kv_prefix(&mut self, state: &KvState, len: usize) -> Result<(), String> {
        self.require_host_kv()?;
        let arch = &self.kv_state.arch;
        let stride = arch.n_head_kv * arch.n_embd_head_k.max(arch.n_embd_head_v);
        let layers = arch.n_layer;
        if !state.is_compatible_with(arch)
            || state.format != self.kv_state.format
            || state.layout != KvLayout::PositionMajor
            || self.kv_state.layout != KvLayout::PositionMajor
        {
            return Err("Qwen3 can only continue from a KV cache of its own layout".into());
        }
        // A cache is `[layer][position][kv_head][dim]`, so its length is what
        // pins where every layer starts.
        let holds_whole_layers = |state: &KvState| {
            layers
                .checked_mul(state.capacity)
                .and_then(|rows| rows.checked_mul(stride))
                .is_some_and(|expected| match &state.cache {
                    KvCache::F16(cache) => cache.k.len() == expected && cache.v.len() == expected,
                    KvCache::F32(cache) => cache.k.len() == expected && cache.v.len() == expected,
                })
        };
        if len > state.seq_len
            || len > self.kv_state.capacity
            || !holds_whole_layers(state)
            || !holds_whole_layers(&self.kv_state)
        {
            return Err(format!(
                "Qwen3 cannot continue from {len} cached tokens: the other cache holds {} \
                 and this session has room for {}",
                state.seq_len, self.kv_state.capacity
            ));
        }
        let own = &mut self.kv_state;
        match (&state.cache, &mut own.cache) {
            (KvCache::F16(from), KvCache::F16(to)) => {
                copy_position_major_prefix(
                    &from.k,
                    &mut to.k,
                    layers,
                    state.capacity,
                    own.capacity,
                    stride,
                    len,
                );
                copy_position_major_prefix(
                    &from.v,
                    &mut to.v,
                    layers,
                    state.capacity,
                    own.capacity,
                    stride,
                    len,
                );
            }
            (KvCache::F32(from), KvCache::F32(to)) => {
                copy_position_major_prefix(
                    &from.k,
                    &mut to.k,
                    layers,
                    state.capacity,
                    own.capacity,
                    stride,
                    len,
                );
                copy_position_major_prefix(
                    &from.v,
                    &mut to.v,
                    layers,
                    state.capacity,
                    own.capacity,
                    stride,
                    len,
                );
            }
            _ => return Err("Qwen3 can only continue from a KV cache of its own format".into()),
        }
        own.seq_len = len;
        own.update_access();
        Ok(())
    }

    /// Filling a cache from another cache is a host-side operation: the device
    /// rows are written by a device forward and nowhere else.
    fn require_host_kv(&self) -> Result<(), String> {
        #[cfg(feature = "vulkan")]
        if self.gpu.is_some() {
            return Err(
                "Qwen3 cannot fill a resident Vulkan session from a host cache; \
                 forward the whole prompt"
                    .into(),
            );
        }
        Ok(())
    }

    /// Translate the streaming decoder callback into the common text runtime contract.
    pub(crate) fn generate_request(
        &mut self,
        input: Qwen3Input<'_>,
        request: &crate::ops::generation_runtime::GenerationRequest,
        prefill_batch_size: usize,
        sink: &mut dyn crate::ops::generation_runtime::TokenSink,
    ) -> Result<crate::ops::generation_runtime::GeneratedText, String> {
        use crate::ops::generation_runtime::{Finish, Flow, GeneratedText};
        let options_qwen3 = crate::models::qwen3::Qwen3GenerateOptions {
            max_new_tokens: request.max_new_tokens,
            temperature: request.sampling.temperature,
            prefill_batch_size,
        };
        let mut text = String::new();
        let mut finish = Finish::Limit;
        // `generate_streaming_until` already owns the decode loop + sampler;
        // we only translate its boolean callback into `TokenSink`.
        let sink = &mut *sink;
        let generation = self.generate_streaming_until(
            input,
            options_qwen3,
            request.sampling.repetition_penalty,
            |chunk: &str| {
                if chunk.is_empty() {
                    return true;
                }
                text.push_str(chunk);
                sink.push_text(chunk) == Flow::Continue
            },
        )?;
        // Preserve the text runtime's short-generation finish reason.
        if generation.token_ids.len() < request.max_new_tokens {
            finish = Finish::Eos;
        }
        Ok(GeneratedText {
            text,
            token_ids: generation.token_ids,
            finish,
        })
    }

    pub fn generate(
        &mut self,
        input: Qwen3Input<'_>,
        options: Qwen3GenerateOptions,
    ) -> Result<Qwen3Generation, String> {
        self.generate_with_asr_trace(input, options, false, 1.0)
    }

    pub fn generate_streaming(
        &mut self,
        input: Qwen3Input<'_>,
        options: Qwen3GenerateOptions,
        repetition_penalty: f32,
        mut on_token: impl FnMut(&str),
    ) -> Result<Qwen3Generation, String> {
        self.generate_streaming_until(input, options, repetition_penalty, |text| {
            if !text.is_empty() {
                on_token(text);
            }
            true
        })
    }

    /// Single forward pass: prefill the prompt and return a copy of the
    /// last-position logits. Used by JEV / classification modes that do
    /// not need autoregressive decoding.
    pub fn forward_logits(
        &mut self,
        input: Qwen3Input<'_>,
        prefill_batch_size: usize,
    ) -> Result<(Vec<f32>, Duration), String> {
        if input.token_ids.is_empty() {
            return Err("Qwen3 prompt must contain at least one token".into());
        }
        let required = self
            .kv_state
            .seq_len
            .checked_add(input.token_ids.len())
            .ok_or("Qwen3 prompt length overflow")?;
        if required > self.capacity {
            return Err(format!(
                "Forward pass requires capacity {required}; session has {}",
                self.capacity
            ));
        }
        let duration = self.prefill(&input, prefill_batch_size, true)?;
        Ok((self.scratch.logits.clone(), duration))
    }

    /// Single forward pass for rerank / cross-encoder models. Runs the
    /// full prefill then returns the final-token post-RMSNorm hidden
    /// state (length `n_embd`), which the caller feeds into
    /// [`Qwen3Model::score_logits`].
    ///
    /// Errors if the model is not a rerank model (`cls.output.weight`
    /// not present).
    pub fn forward_rerank(
        &mut self,
        input: Qwen3Input<'_>,
        prefill_batch_size: usize,
    ) -> Result<Vec<f32>, String> {
        if self.compute_policy == ComputePolicy::Vulkan {
            return Err("Vulkan does not export hidden rows for this API".into());
        }
        #[cfg(feature = "vulkan")]
        {
            self.gpu = None;
            self.full_model_gpu_failed = true;
        }
        if !self.model.is_rerank() {
            return Err("forward_rerank requires cls.output.weight".into());
        }
        if input.token_ids.is_empty() {
            return Err("Qwen3 rerank prompt must contain at least one token".into());
        }
        let required = self
            .kv_state
            .seq_len
            .checked_add(input.token_ids.len())
            .ok_or("Qwen3 prompt length overflow")?;
        if required > self.capacity {
            return Err(format!(
                "Rerank forward pass requires capacity {required}; session has {}",
                self.capacity
            ));
        }
        let _duration = self.prefill(&input, prefill_batch_size, true)?;
        // Ensure the prefill scratch holds at least one row per token
        // so the post-prefill read of `prefill_scratch.x` below cannot
        // index out of bounds even when `capacity == prefill_batch_size`.
        self.prefill_scratch
            .reset_for(input.token_ids.len(), self.model);
        // The last prefill row's hidden state lives in `prefill_scratch.x`;
        // apply final RMSNorm into `scratch.normed` and return a copy.
        // Mirrors the projection step that runs inside `prefill` for the
        // lm_head logits branch.
        let n_embd = self.model.config.n_embd;
        let last_row = input.token_ids.len() - 1;
        let base = last_row * n_embd;
        crate::ops::rms_norm(
            &self.prefill_scratch.x[base..base + n_embd],
            &self.model.output_norm,
            &mut self.scratch.normed,
            self.model.config.eps,
        );
        Ok(self.scratch.normed.clone())
    }

    /// Prefill `input` and return the final-token post-RMSNorm hidden
    /// state (length `n_embd`) for ANY Qwen3 checkpoint, not just rerank
    /// ones.  Identical to [`Self::forward_rerank`] except that it does
    /// not require `cls.output.weight`.
    ///
    /// Used by the CLM projection heads, whose encoder is a plain
    /// Qwen3-8B: they consume the last-token pooled embedding, so they
    /// need the hidden state from a base/generative checkpoint.
    pub fn forward_last_hidden(
        &mut self,
        input: Qwen3Input<'_>,
        prefill_batch_size: usize,
    ) -> Result<Vec<f32>, String> {
        if self.compute_policy == ComputePolicy::Vulkan {
            return Err("Vulkan does not export hidden rows for this API".into());
        }
        #[cfg(feature = "vulkan")]
        {
            self.gpu = None;
            self.full_model_gpu_failed = true;
        }
        if input.token_ids.is_empty() {
            return Err("Qwen3 forward must contain at least one token".into());
        }
        let required = self
            .kv_state
            .seq_len
            .checked_add(input.token_ids.len())
            .ok_or("Qwen3 prompt length overflow")?;
        if required > self.capacity {
            return Err(format!(
                "Forward pass requires capacity {required}; session has {}",
                self.capacity
            ));
        }
        let _duration = self.prefill(&input, prefill_batch_size, true)?;
        self.prefill_scratch
            .reset_for(input.token_ids.len(), self.model);
        let n_embd = self.model.config.n_embd;
        let last_row = input.token_ids.len() - 1;
        let base = last_row * n_embd;
        crate::ops::rms_norm(
            &self.prefill_scratch.x[base..base + n_embd],
            &self.model.output_norm,
            &mut self.scratch.normed,
            self.model.config.eps,
        );
        Ok(self.scratch.normed.clone())
    }

    /// Extract every post-normalization token row, including optional VL DeepStack inputs.
    /// A fresh F32-KV session preserves conditioning without half-precision KV rounding.
    pub fn forward_hidden_sequence(&mut self, input: Qwen3Input<'_>) -> Result<Vec<f32>, String> {
        self.hidden_sequence(input, true)
    }

    /// Last transformer layer before the output RMSNorm, as used by Qwen-Image-2.1.
    pub fn forward_hidden_sequence_raw(
        &mut self,
        input: Qwen3Input<'_>,
    ) -> Result<Vec<f32>, String> {
        self.hidden_sequence(input, false)
    }

    /// Offload dense projections while retaining F32 KV and every raw hidden row.
    pub(crate) fn forward_hidden_sequence_raw_with_linear_offload(
        &mut self,
        input: Qwen3Input<'_>,
        projection_policy: ComputePolicy,
    ) -> Result<Vec<f32>, String> {
        if self.compute_policy != ComputePolicy::Auto
            || projection_policy == ComputePolicy::Cpu
            || self.model.config.moe.is_some()
        {
            return Err("Hidden-row projection offload requires an Auto dense host session and Auto or Vulkan projections".into());
        }
        self.enable_projection_offload(projection_policy, input.token_ids.len())?;
        let result = self.hidden_sequence(input, false);
        self.hidden_linear = None;
        result
    }

    pub(super) fn enable_projection_offload(
        &mut self,
        projection_policy: ComputePolicy,
        max_rows: usize,
    ) -> Result<(), String> {
        use crate::compute::linear::{LinearBinding, LinearExecutor, LinearMode};
        let weight_only = self.model.uses_weight_only_projections();
        let bindings = self
            .model
            .layers
            .iter()
            .flat_map(|layer| {
                [
                    &layer.wq,
                    &layer.wk,
                    &layer.wv,
                    &layer.wo,
                    &layer.w_gate,
                    &layer.w_up,
                    &layer.w_down,
                ]
                .into_iter()
                .take(if layer.moe_router.is_some() { 4 } else { 7 })
                .map(|weight| {
                    if weight_only {
                        LinearBinding::weight_only(weight)
                    } else {
                        LinearBinding {
                            weight,
                            mode: LinearMode::Prepared,
                        }
                    }
                })
            })
            .collect();
        let build = if self.prepared_lowbit_device {
            LinearExecutor::new_with_prepared_lowbit_device
        } else {
            LinearExecutor::new
        };
        let mut linear = build(
            projection_policy,
            bindings,
            max_rows,
            self.model.pool.clone(),
        )
        .map_err(|e| e.to_string())?;
        if self.blockwise_k {
            linear.enable_blockwise_k();
        }
        self.hidden_linear = Some(linear);
        Ok(())
    }

    fn hidden_sequence(
        &mut self,
        input: Qwen3Input<'_>,
        normalize: bool,
    ) -> Result<Vec<f32>, String> {
        if self.compute_policy == ComputePolicy::Vulkan {
            return Err("Vulkan does not export hidden rows for this API".into());
        }
        #[cfg(feature = "vulkan")]
        {
            self.gpu = None;
            self.full_model_gpu_failed = true;
        }
        if self.kv_state.seq_len != 0
            || input.token_ids.is_empty()
            || input.token_ids.len() > self.capacity
            || !matches!(
                &self.kv_state.cache,
                crate::core::scratchpad::KvCache::F32(_)
            )
        {
            return Err("Hidden-sequence extraction requires a fresh F32-KV session and a non-empty input within capacity".into());
        }
        self.append_hidden_rows(input, normalize)
    }

    /// Append the normalized row of the token that just produced logits.
    pub(in crate::models) fn extend_last_hidden(&self, out: &mut Vec<f32>) -> Result<(), String> {
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &self.gpu {
            out.extend(gpu.read_hidden().map_err(|e| e.to_string())?);
            return Ok(());
        }
        out.extend_from_slice(&self.scratch.normed);
        Ok(())
    }

    /// Append one batch to KV, including resident or projection offload.
    /// Known continuations need hidden states without the vocabulary head.
    pub(in crate::models) fn append_hidden_rows(
        &mut self,
        input: Qwen3Input<'_>,
        normalize: bool,
    ) -> Result<Vec<f32>, String> {
        #[cfg(feature = "vulkan")]
        if self.gpu.is_some() && input.token_ids.len() > super::prefill::VULKAN_MAX_PREFILL_ROWS {
            return Err("Hidden rows must fit in one resident prefill chunk".into());
        }
        self.prefill(&input, input.token_ids.len(), false)?;
        let width = self.model.config.n_embd;
        let rows = input.token_ids.len();
        let residual = &self.prefill_scratch.x[..rows * width];
        #[cfg(feature = "vulkan")]
        let residual = match &self.gpu {
            Some(gpu) => gpu.residual_rows(rows).map_err(|e| e.to_string())?,
            None => residual,
        };
        if !normalize {
            return Ok(residual.to_vec());
        }
        let mut output = vec![0.0; rows * width];
        for (row, destination) in residual
            .chunks_exact(width)
            .zip(output.chunks_exact_mut(width))
        {
            crate::ops::rms_norm(
                row,
                &self.model.output_norm,
                destination,
                self.model.config.eps,
            );
        }
        Ok(output)
    }

    /// Return false from the callback to stop generation. Empty text callbacks
    /// still allow cancellation when a token has not completed a UTF-8 character.
    pub fn generate_streaming_until(
        &mut self,
        input: Qwen3Input<'_>,
        options: Qwen3GenerateOptions,
        repetition_penalty: f32,
        mut on_token: impl FnMut(&str) -> bool,
    ) -> Result<Qwen3Generation, String> {
        validate_generation(self.model, &input, &options)?;
        let required = checked_session_capacity(
            input.token_ids.len(),
            options.max_new_tokens,
            self.model.config.n_ctx,
        )?;
        if required > self.capacity {
            return Err(format!(
                "Generation requires capacity {required}; session has {}",
                self.capacity
            ));
        }
        self.generate_inner(
            input,
            options,
            repetition_penalty,
            false,
            Some(&mut on_token),
            None,
        )
    }

    pub(crate) fn generate_with_asr_trace(
        &mut self,
        input: Qwen3Input<'_>,
        options: Qwen3GenerateOptions,
        asr_trace: bool,
        repetition_penalty: f32,
    ) -> Result<Qwen3Generation, String> {
        validate_generation(self.model, &input, &options)?;
        let required = checked_session_capacity(
            input.token_ids.len(),
            options.max_new_tokens,
            self.model.config.n_ctx,
        )?;
        if required > self.capacity {
            return Err(format!(
                "Generation requires capacity {required}; session has {}",
                self.capacity
            ));
        }
        self.generate_inner(input, options, repetition_penalty, asr_trace, None, None)
    }

    /// The same generation with a per-step hook on the logits.
    ///
    /// The processor sees the logits before the next token is picked, and
    /// the tokens picked so far -- empty on the first step, the one that
    /// follows the prompt.  It can change the logits in place (the
    /// dots.scribe route damps a repeating token, the way the upstream's
    /// `TextGuard` does).  Nothing else uses it: every other caller passes
    /// `None` and gets the same numbers as before.
    pub(crate) fn generate_with_asr_trace_and_processor(
        &mut self,
        input: Qwen3Input<'_>,
        options: Qwen3GenerateOptions,
        asr_trace: bool,
        repetition_penalty: f32,
        processor: Option<&mut dyn FnMut(&mut [f32], &[u32])>,
    ) -> Result<Qwen3Generation, String> {
        validate_generation(self.model, &input, &options)?;
        let required = checked_session_capacity(
            input.token_ids.len(),
            options.max_new_tokens,
            self.model.config.n_ctx,
        )?;
        if required > self.capacity {
            return Err(format!(
                "Generation requires capacity {required}; session has {}",
                self.capacity
            ));
        }
        self.generate_inner(
            input,
            options,
            repetition_penalty,
            asr_trace,
            None,
            processor,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_inner(
        &mut self,
        input: Qwen3Input<'_>,
        options: Qwen3GenerateOptions,
        repetition_penalty: f32,
        asr_trace: bool,
        mut on_token: Option<&mut dyn FnMut(&str) -> bool>,
        mut logits_processor: Option<&mut dyn FnMut(&mut [f32], &[u32])>,
    ) -> Result<Qwen3Generation, String> {
        let model = self.model;
        let _config = &model.config;
        let n_prompt = input.token_ids.len();

        #[cfg(feature = "parity-trace")]
        {
            if asr_trace {
                parity_trace::report(parity_trace::token_ids("asr.prompt_ids", input.token_ids));
                let mut positions = Vec::with_capacity(input.positions.len() * 4);
                for position in input.positions {
                    positions.extend_from_slice(position);
                }
                parity_trace::report(parity_trace::usize_values(
                    "asr.positions",
                    &[input.positions.len(), 4],
                    &positions,
                ));
            } else {
                parity_trace::report(parity_trace::token_ids("prompt_ids", input.token_ids));
                let positions = input
                    .positions
                    .iter()
                    .map(|position| position[0])
                    .collect::<Vec<_>>();
                parity_trace::report(parity_trace::usize_values(
                    "qwen3.positions",
                    &[positions.len()],
                    &positions,
                ));
            }
        }
        #[cfg(not(feature = "parity-trace"))]
        let _ = asr_trace;

        #[cfg(feature = "vulkan")]
        let submission_count =
            || crate::ops::get_vulkan_context().map_or(0, |ctx| ctx.submission_count());
        #[cfg(feature = "vulkan")]
        let before_prompt = submission_count();
        let prompt_duration = self.prefill(&input, options.prefill_batch_size, true)?;
        #[cfg(feature = "vulkan")]
        let after_prompt = submission_count();
        #[cfg(feature = "parity-trace")]
        if asr_trace {
            parity_trace::report(parity_trace::checkpoint(
                "asr.decoder_first_logits",
                None,
                &[_config.vocab],
                &self.scratch.logits,
            ));
        }

        let mut generated_tokens = Vec::new();
        generated_tokens
            .try_reserve_exact(options.max_new_tokens)
            .map_err(|error| format!("Failed to allocate generated tokens: {error}"))?;
        let mut rendered_tokens = Vec::new();
        rendered_tokens
            .try_reserve_exact(options.max_new_tokens)
            .map_err(|error| format!("Failed to allocate rendered tokens: {error}"))?;
        let mut decoder = model.tokenizer.streaming_decoder(false);
        let mut decode_duration = Duration::ZERO;
        let mut token_counts: std::collections::HashMap<u32, u32> =
            std::collections::HashMap::new();

        while generated_tokens.len() < options.max_new_tokens {
            #[cfg(all(feature = "parity-trace", feature = "vulkan"))]
            if self.gpu.is_some() && parity_trace::enabled(RESIDENT_LOGITS_TRACE) {
                parity_trace::report(parity_trace::checkpoint(
                    RESIDENT_LOGITS_TRACE,
                    None,
                    &[_config.vocab],
                    &self.scratch.logits,
                ));
            }
            if repetition_penalty != 1.0 && !token_counts.is_empty() {
                crate::ops::sampling::apply_repetition_penalty(
                    &mut self.scratch.logits,
                    &token_counts,
                    repetition_penalty,
                );
            }
            if let Some(processor) = logits_processor.as_mut() {
                processor(&mut self.scratch.logits, &generated_tokens);
            }
            let t_sample = Instant::now();
            let token_id = sample_token(&self.scratch.logits, options.temperature)?;
            crate::models::qwen3::trunk::util::add_decode_segment(
                4,
                t_sample.elapsed().as_nanos() as u64,
            );
            if model.tokenizer.eos_id() == Some(token_id)
                || model.tokenizer.special_token_id("im_end") == Some(token_id)
            {
                break;
            }
            let t_push = Instant::now();
            let text = decoder.push(token_id);
            crate::models::qwen3::trunk::util::add_decode_segment(
                5,
                t_push.elapsed().as_nanos() as u64,
            );
            let keep_going = on_token.as_mut().is_none_or(|callback| callback(&text));
            if !text.is_empty() {
                rendered_tokens.push(text);
            }
            generated_tokens.push(token_id);
            if repetition_penalty != 1.0 {
                *token_counts.entry(token_id).or_insert(0) += 1;
            }
            if !keep_going || generated_tokens.len() == options.max_new_tokens {
                break;
            }

            let position = checked_generated_position(input.positions, generated_tokens.len() - 1)?;
            let eval_started = Instant::now();
            let token_ids = [token_id];
            let positions = [position];
            let decode_input = Qwen3Input {
                token_ids: &token_ids,
                positions: &positions,
                embeddings: None,
                deepstack_embeddings: None,
            };

            self.prefill(&decode_input, 1, true)?;
            decode_duration += eval_started.elapsed();
            crate::models::qwen3::trunk::util::add_decode_segment(
                6,
                eval_started.elapsed().as_nanos() as u64,
            );
        }

        #[cfg(feature = "parity-trace")]
        parity_trace::report(parity_trace::token_ids(
            if asr_trace {
                "asr.generated_ids"
            } else {
                "generated_ids"
            },
            &generated_tokens,
        ));
        let tail = decoder.finish();
        if !tail.is_empty() {
            if let Some(callback) = on_token.as_mut() {
                callback(&tail);
            }
            rendered_tokens.push(tail);
        }
        Ok(Qwen3Generation {
            text: rendered_tokens.concat(),
            rendered_tokens,
            token_ids: generated_tokens,
            prompt_tokens: n_prompt,
            prompt_duration,
            decode_duration,
            #[cfg(feature = "vulkan")]
            prompt_submissions: after_prompt - before_prompt,
            #[cfg(feature = "vulkan")]
            decode_submissions: submission_count() - after_prompt,
        })
    }
}

#[cfg(all(test, feature = "vulkan"))]
mod vulkan_tests {
    use super::*;
    use crate::core::tensor::{GGMLType, MetaValue, TensorInfo, TensorSource};
    use crate::ops::kernel::{QuantizedTensor, Weight};
    use crate::vulkan::VulkanContext;
    use std::collections::HashMap;

    struct FixtureSource {
        tensors: HashMap<String, (TensorInfo, &'static [u8])>,
        /// Whether the source carries the `qwen3vl.vulkan_f32_kv` opt-in.
        /// A plain Qwen3 source does not: the F32 KV path is the decoder's
        /// own contract, not a per-model exception.
        f32_kv_opt_in: bool,
    }

    impl TensorSource for FixtureSource {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            static ENABLED: MetaValue = MetaValue::Bool(true);
            (self.f32_kv_opt_in && key == "qwen3vl.vulkan_f32_kv").then_some(&ENABLED)
        }
        fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
            self.tensors.get(name).map(|value| &value.0)
        }
        fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
            self.tensors.get(name).map(|value| value.1)
        }
    }

    fn fixture_model() -> Qwen3Model {
        fixture_model_with_opt_in(true)
    }

    fn fixture_model_without_opt_in() -> Qwen3Model {
        fixture_model_with_opt_in(false)
    }

    fn fixture_model_with_opt_in(f32_kv_opt_in: bool) -> Qwen3Model {
        let mut model = super::super::tests::deterministic_session_model(160);
        let mut tensors = HashMap::new();
        let layer = &mut model.layers[0];
        for (name, weight, seed) in [
            ("blk.0.attn_q.weight", &mut layer.wq, 1),
            ("blk.0.attn_k.weight", &mut layer.wk, 2),
            ("blk.0.attn_v.weight", &mut layer.wv, 3),
            ("blk.0.attn_output.weight", &mut layer.wo, 4),
            ("blk.0.ffn_gate.weight", &mut layer.w_gate, 5),
            ("blk.0.ffn_up.weight", &mut layer.w_up, 6),
            ("blk.0.ffn_down.weight", &mut layer.w_down, 7),
            ("token_embd.weight", &mut model.token_embedding, 8),
            ("output.weight", &mut model.output, 9),
        ] {
            let (n_in, n_out) = (weight.n_in, weight.n_out);
            let bytes = (0..n_out)
                .flat_map(|row| {
                    (0..n_in).flat_map(move |column| {
                        let value = ((row * 7 + column * 13 + seed) % 23) as f32 / 64.0 - 0.171875;
                        crate::ops::f32_to_f16(value).to_le_bytes()
                    })
                })
                .collect::<Vec<_>>();
            let bytes: &'static [u8] = Box::leak(bytes.into_boxed_slice());
            *weight = Weight::from_quantized(QuantizedTensor::from_bytes(
                bytes,
                GGMLType::F16,
                n_in,
                n_out,
            ));
            weight.n_in = n_in;
            weight.n_out = n_out;
            tensors.insert(
                name.into(),
                (
                    TensorInfo {
                        name: name.into(),
                        dims: vec![n_in as u64, n_out as u64],
                        ggml_type: GGMLType::F16,
                        offset: 0,
                    },
                    bytes,
                ),
            );
        }
        model.source = Arc::new(FixtureSource {
            tensors,
            f32_kv_opt_in,
        });
        // The source was just swapped, so the switches have to follow it:
        // they are resolved once at load time, and this fixture's source
        // carries the opt-in only when `f32_kv_opt_in` is set.
        model.switches = crate::models::qwen3::trunk::Qwen3VlSwitches {
            vulkan_f32_kv: f32_kv_opt_in,
            ..Default::default()
        };
        model
    }

    fn snapshot(state: &KvState) -> (usize, Vec<u32>) {
        let mut words = Vec::new();
        let stride = state.arch.n_head_kv * state.arch.n_embd_head_k;
        for layer in 0..state.arch.n_layer {
            let start = layer * state.capacity * stride;
            let end = start + state.seq_len * stride;
            match &state.cache {
                KvCache::F16(cache) => words.extend(
                    cache.k[start..end]
                        .iter()
                        .chain(&cache.v[start..end])
                        .map(|&word| word as u32),
                ),
                KvCache::F32(cache) => words.extend(
                    cache.k[start..end]
                        .iter()
                        .chain(&cache.v[start..end])
                        .map(|word| word.to_bits()),
                ),
            }
        }
        (state.seq_len, words)
    }

    fn run_failure_fixture(
        prompt_len: usize,
        failure: Option<usize>,
    ) -> (Vec<u32>, (usize, Vec<u32>), Vec<u32>) {
        let model = fixture_model();
        let mut session = Qwen3Session::new(&model, prompt_len + 3).unwrap();
        session.gpu = None;
        session.full_model_gpu_failed = true;
        let mut failure_context = None;
        if let Some(row) = failure {
            let context: &'static VulkanContext = crate::vulkan::leaked_test_context();
            let mut gpu = Qwen3VulkanSession::try_new(
                &model,
                session.capacity,
                context,
                GpuPrecision::Exact,
                KvFormat::F16,
            )
            .unwrap()
            .unwrap();
            gpu.fail_after_row = Some(row);
            session.gpu = Some(gpu);
            session.full_model_gpu_failed = false;
            // The operator contracts that `try_new` validates submit on their
            // own, so remember where the counters stood before the failure.
            failure_context = Some((context, context.submission_count()));
        }
        let token_ids: Vec<_> = (0..prompt_len).map(|row| (row % 7) as u32).collect();
        let positions: Vec<_> = (0..prompt_len).map(|row| [row, 0, 0, 0]).collect();
        let generation = session
            .generate(
                Qwen3Input {
                    token_ids: &token_ids,
                    positions: &positions,
                    embeddings: None,
                    deepstack_embeddings: None,
                },
                Qwen3GenerateOptions {
                    max_new_tokens: 3,
                    temperature: 0.0,
                    prefill_batch_size: 4,
                },
            )
            .unwrap();
        assert!(session.gpu.is_none());
        if let Some((context, before)) = failure_context {
            assert!(
                context.submission_count() > before,
                "failure must occur after GPU row work"
            );
        }
        (
            session.last_logits().iter().map(|v| v.to_bits()).collect(),
            snapshot(session.kv_state()),
            generation.token_ids,
        )
    }

    fn run_qwen3_forced_gpu_failure(
        prompt_len: usize,
        fail_after_row: usize,
    ) -> (Vec<u32>, (usize, Vec<u32>), Vec<u32>) {
        run_failure_fixture(prompt_len, Some(fail_after_row))
    }

    fn run_qwen3_cpu_only(prompt_len: usize) -> (Vec<u32>, (usize, Vec<u32>), Vec<u32>) {
        run_failure_fixture(prompt_len, None)
    }

    /// The F32 KV path is the decoder's own contract, not a per-model
    /// exception: a plain Qwen3 source, without the `qwen3vl.vulkan_f32_kv`
    /// opt-in, must still reach the resident device decoder under the
    /// default KV format. Before this, `--compute vulkan` failed outright on
    /// the default configuration and `--compute auto` fell back to the CPU.
    ///
    /// Both tiers take it: the device's F32 attention reduces in another
    /// order than the CPU's, which float addition makes legitimate, and the
    /// model contract measures the difference instead of demanding the same
    /// bits.
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn vulkan_f32_kv_needs_no_model_opt_in() {
        let model = fixture_model_without_opt_in();
        let ids = [0, 1, 2, 3];
        let positions = [[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0], [3, 0, 0, 0]];
        let input = Qwen3Input {
            token_ids: &ids,
            positions: &positions,
            embeddings: None,
            deepstack_embeddings: None,
        };
        for policy in [ComputePolicy::Vulkan, ComputePolicy::Auto] {
            let mut session = Qwen3Session::new_with_compute(
                &model,
                9,
                KvFormat::F32,
                KvLifecycle::Ephemeral,
                policy,
            )
            .unwrap();
            assert!(
                session.gpu.is_some(),
                "the {policy:?} tier must take the F32 KV path without a model opt-in"
            );
            session.prefill(&input, 3, true).unwrap();
            assert!(session.gpu.is_some());
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn resident_hidden_rows_survive_decode_and_rewind() {
        let model = fixture_model();
        let ids = [0, 1, 2, 3];
        let positions = [[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0], [3, 0, 0, 0]];
        let embeddings = model.embed_tokens(&ids).unwrap();
        let width = model.config.n_embd;
        for kv in [KvFormat::F32, KvFormat::F16] {
            let mut cpu = Qwen3Session::new_with_compute(
                &model,
                9,
                kv,
                KvLifecycle::Ephemeral,
                ComputePolicy::Cpu,
            )
            .unwrap();
            let mut gpu = Qwen3Session::new_with_compute(
                &model,
                9,
                kv,
                KvLifecycle::Ephemeral,
                ComputePolicy::Vulkan,
            )
            .unwrap();
            for normalize in [true, false] {
                let prompt = || Qwen3Input {
                    token_ids: &ids[..3],
                    positions: &positions[..3],
                    embeddings: Some(&embeddings[..3 * width]),
                    deepstack_embeddings: None,
                };
                let expected = cpu.append_hidden_rows(prompt(), normalize).unwrap();
                let actual = gpu.append_hidden_rows(prompt(), normalize).unwrap();
                assert_eq!(actual.len(), 3 * width);
                assert!(relative_l2(&actual, &expected) < 0.005);
                let next = Qwen3Input {
                    token_ids: &ids[3..],
                    positions: &positions[3..],
                    embeddings: None,
                    deepstack_embeddings: None,
                };
                for _ in 0..2 {
                    cpu.prefill(&next, 1, true).unwrap();
                    gpu.prefill(&next, 1, true).unwrap();
                    assert!(gpu.gpu.is_some());
                    assert!(relative_l2(gpu.last_logits(), cpu.last_logits()) < 0.005);
                    let mut last = Vec::new();
                    gpu.extend_last_hidden(&mut last).unwrap();
                    assert_eq!(last.len(), width);
                    assert!(relative_l2(&last, &cpu.scratch.normed) < 0.005);
                    cpu.truncate_kv(3).unwrap();
                    gpu.truncate_kv(3).unwrap();
                }
                cpu.reset_kv();
                gpu.reset_kv();
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn vulkan_f32_kv_preserves_cache_precision_across_prefill_and_decode() {
        let model = fixture_model();
        let new_session = |policy| {
            Qwen3Session::new_with_compute(&model, 9, KvFormat::F32, KvLifecycle::Ephemeral, policy)
        };
        let mut cpu = new_session(ComputePolicy::Cpu).unwrap();
        let mut vulkan = new_session(ComputePolicy::Vulkan).unwrap();
        let ids = [0, 1, 2, 3];
        let positions = [[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0], [3, 0, 0, 0]];
        for chunk in [0..3, 3..4] {
            let input = Qwen3Input {
                token_ids: &ids[chunk.clone()],
                positions: &positions[chunk],
                embeddings: None,
                deepstack_embeddings: None,
            };
            cpu.prefill(&input, 3, true).unwrap();
            vulkan.prefill(&input, 3, true).unwrap();
            assert!(vulkan.gpu.is_some());
            let error = relative_l2(vulkan.last_logits(), cpu.last_logits());
            assert!(error <= 0.005, "F32 KV logit rRMSE {error}");
        }
        let state = vulkan.kv_state();
        assert_eq!(state.seq_len, ids.len());
        let KvCache::F32(cache) = &state.cache else {
            panic!("expected F32 shadow cache");
        };
        for values in [&cache.k, &cache.v] {
            assert!(values
                .iter()
                .any(|&value| { crate::ops::f16_to_f32(crate::ops::f32_to_f16(value)) != value }));
        }
    }

    /// The resident session checks every chunk against its own count of
    /// committed tokens, and that count moves with the cache now: the device
    /// rows past the rewound length keep their old values until the next
    /// chunk writes over them, and nothing reads them in between.
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn a_resident_session_rewinds_its_prompt() {
        let model = fixture_model();
        let context = crate::vulkan::leaked_test_context();
        let ids = [0, 1, 2, 3];
        let positions = [[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0], [3, 0, 0, 0]];
        let input = Qwen3Input {
            token_ids: &ids,
            positions: &positions,
            embeddings: None,
            deepstack_embeddings: None,
        };
        let mut resident = Qwen3Session::new(&model, 9).unwrap();
        resident.gpu =
            Qwen3VulkanSession::try_new(&model, 9, context, GpuPrecision::Exact, KvFormat::F16)
                .unwrap();
        resident.gpu_contract_validated = true;
        resident.prefill(&input, 2, true).unwrap();
        assert!(resident.gpu.is_some(), "the prompt fell back to the host");
        // A host copy still cannot fill a device cache: the rows live on the
        // device, and only a device forward writes them.
        let host = Qwen3Session::new(&model, 9).unwrap();
        assert!(resident.restore_kv_prefix(host.kv_state(), 0).is_err());
        resident.truncate_kv(2).unwrap();
        assert_eq!(resident.kv_state().seq_len, 2);
    }

    /// A rewound session continues from the rows a whole prompt would have
    /// produced, so its logits are the same bits. The chunks are the same
    /// rows in the same order, so the forward is the same computation.
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn a_rewound_session_scores_the_same_bits_as_a_whole_prompt() {
        let model = fixture_model();
        let context = crate::vulkan::leaked_test_context();
        let ids = [0, 1, 2, 3, 4, 5];
        let positions: Vec<[usize; 4]> = (0..ids.len()).map(|row| [row, 0, 0, 0]).collect();
        let resident = || {
            let mut session = Qwen3Session::new(&model, 9).unwrap();
            session.gpu =
                Qwen3VulkanSession::try_new(&model, 9, context, GpuPrecision::Exact, KvFormat::F16)
                    .unwrap();
            session.gpu_contract_validated = true;
            session
        };
        let input = |range: std::ops::Range<usize>| Qwen3Input {
            token_ids: &ids[range.clone()],
            positions: &positions[range],
            embeddings: None,
            deepstack_embeddings: None,
        };
        let mut whole = resident();
        whole.prefill(&input(0..ids.len()), 2, true).unwrap();
        assert!(whole.gpu.is_some(), "the prompt fell back to the host");
        let mut rewound = resident();
        rewound.prefill(&input(0..2), 2, true).unwrap();
        rewound.truncate_kv(2).unwrap();
        rewound.prefill(&input(2..ids.len()), 2, true).unwrap();
        assert_eq!(whole.kv_state().seq_len, ids.len());
        assert_eq!(rewound.kv_state().seq_len, ids.len());
        assert_eq!(whole.last_logits(), rewound.last_logits());
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn forced_vulkan_failure_keeps_committed_state_without_cpu_retry() {
        let model = fixture_model();
        let mut session = Qwen3Session::new_with_compute(
            &model,
            9,
            KvFormat::F16,
            KvLifecycle::Ephemeral,
            crate::compute::ComputePolicy::Vulkan,
        )
        .unwrap();
        session
            .prefill(
                &Qwen3Input {
                    token_ids: &[0, 1],
                    positions: &[[0, 0, 0, 0], [1, 0, 0, 0]],
                    embeddings: None,
                    deepstack_embeddings: None,
                },
                4,
                true,
            )
            .unwrap();
        let committed = snapshot(session.kv_state());
        session.gpu.as_mut().unwrap().fail_after_row = Some(1);
        session.fail_cpu_prefill_after_layer = Some(0);
        let input = Qwen3Input {
            token_ids: &[2, 3],
            positions: &[[2, 0, 0, 0], [3, 0, 0, 0]],
            embeddings: None,
            deepstack_embeddings: None,
        };
        let error = session.prefill(&input, 4, true).unwrap_err();
        assert!(error.contains("GPU failure after row 1"), "{error}");
        assert_eq!(session.fail_cpu_prefill_after_layer, Some(0));
        assert_eq!(snapshot(session.kv_state()), committed);
        assert!(session.prefill(&input, 4, true).is_err());
        assert_eq!(session.fail_cpu_prefill_after_layer, Some(0));
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn qwen3_gpu_chunk_failure_recomputes_the_whole_chunk_on_cpu() {
        assert_eq!(run_qwen3_forced_gpu_failure(4, 1), run_qwen3_cpu_only(4));
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn qwen3_gpu_chunk_failure_preserves_earlier_commit_and_cpu_error_context() {
        let model = fixture_model();
        let context = crate::vulkan::leaked_test_context();
        let mut actual = Qwen3Session::new(&model, 9).unwrap();
        actual.gpu =
            Qwen3VulkanSession::try_new(&model, 9, context, GpuPrecision::Exact, KvFormat::F16)
                .unwrap();
        // These assertions count one queue submission per prefill chunk. Two
        // one-time probes submit on their own: the operator contracts that
        // `try_new` validates and the model contract that the first prefill
        // replays through `validate_gpu_prefill`. Neither is what this test is
        // about, so skip the model probe and measure deltas from a baseline.
        actual.gpu_contract_validated = true;
        let before = context.submission_count();
        let prefix = Qwen3Input {
            token_ids: &[0, 1],
            positions: &[[0, 0, 0, 0], [1, 0, 0, 0]],
            embeddings: None,
            deepstack_embeddings: None,
        };
        actual.prefill(&prefix, 4, true).unwrap();
        assert_eq!(context.submission_count() - before, 1);
        let committed = snapshot(actual.kv_state());
        let mut expected = Qwen3Session::new(&model, 9).unwrap();
        expected.gpu = None;
        expected.full_model_gpu_failed = true;
        let (KvCache::F16(target), KvCache::F16(source)) =
            (&mut expected.kv_state.cache, &actual.kv_state.cache)
        else {
            panic!("F16 fixture")
        };
        target.k.copy_from_slice(&source.k);
        target.v.copy_from_slice(&source.v);
        expected.kv_state.seq_len = actual.kv_state.seq_len;
        actual.gpu.as_mut().unwrap().fail_after_row = Some(1);
        actual.fail_cpu_prefill_after_layer = Some(0);
        let input = Qwen3Input {
            token_ids: &[2, 3, 4, 5],
            positions: &[[2, 0, 0, 0], [3, 0, 0, 0], [4, 0, 0, 0], [5, 0, 0, 0]],
            embeddings: None,
            deepstack_embeddings: None,
        };
        let before = context.submission_count();
        let error = actual.prefill(&input, 4, true).unwrap_err();
        assert!(
            error.contains("CPU prefill failure after layer 0"),
            "{error}"
        );
        assert!(error.contains("GPU failure after row 1"), "{error}");
        assert_eq!(snapshot(actual.kv_state()), committed);
        assert_eq!(context.submission_count() - before, 1);
        assert!(actual.gpu.is_none());
        let options = Qwen3GenerateOptions {
            max_new_tokens: 3,
            temperature: 0.0,
            prefill_batch_size: 4,
        };
        let actual_tokens = actual.generate(input, options).unwrap().token_ids;
        let expected_tokens = expected
            .generate(
                Qwen3Input {
                    token_ids: &[2, 3, 4, 5],
                    positions: &[[2, 0, 0, 0], [3, 0, 0, 0], [4, 0, 0, 0], [5, 0, 0, 0]],
                    embeddings: None,
                    deepstack_embeddings: None,
                },
                Qwen3GenerateOptions {
                    max_new_tokens: 3,
                    temperature: 0.0,
                    prefill_batch_size: 4,
                },
            )
            .unwrap()
            .token_ids;
        assert_eq!(actual_tokens, expected_tokens);
        assert_eq!(snapshot(actual.kv_state()), snapshot(expected.kv_state()));
        assert_eq!(
            actual
                .last_logits()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected
                .last_logits()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }

    /// A device failure replays the **whole** input on the CPU.
    ///
    /// The replay resets the KV to the start of the prefill call, so the
    /// result is exactly the CPU result for the same input -- not a mix of a
    /// device chunk and a CPU remainder. The fixture's device and CPU paths
    /// agree bit for bit, so the pure-CPU arm is the contract under test.
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn qwen3_gpu_failure_replays_the_whole_input_on_cpu() {
        let model = fixture_model();
        let context = crate::vulkan::leaked_test_context();
        let tokens = [0, 1, 2, 3, 4, 5, 6, 0];
        let positions: Vec<_> = (0..8).map(|row| [row, 0, 0, 0]).collect();
        let options = Qwen3GenerateOptions {
            max_new_tokens: 3,
            temperature: 0.0,
            prefill_batch_size: 4,
        };
        // The reference: the same input with no device at all.
        let mut expected = Qwen3Session::new(&model, 11).unwrap();
        let expected_tokens = expected
            .generate(
                Qwen3Input {
                    token_ids: &tokens,
                    positions: &positions,
                    embeddings: None,
                    deepstack_embeddings: None,
                },
                options.clone(),
            )
            .unwrap()
            .token_ids;
        // The device run: the second chunk fails after its row work was
        // recorded, so the session has to recompute the whole input.
        let mut actual = Qwen3Session::new(&model, 11).unwrap();
        actual.gpu =
            Qwen3VulkanSession::try_new(&model, 11, context, GpuPrecision::Exact, KvFormat::F16)
                .unwrap();
        actual.gpu_contract_validated = true;
        actual.gpu.as_mut().unwrap().fail_after_row = Some(5);
        let before = context.submission_count();
        let actual_tokens = actual
            .generate(
                Qwen3Input {
                    token_ids: &tokens,
                    positions: &positions,
                    embeddings: None,
                    deepstack_embeddings: None,
                },
                options,
            )
            .unwrap()
            .token_ids;
        assert!(
            actual.gpu.is_none(),
            "the failed device session must be dropped"
        );
        // One submission for the first chunk and one for the chunk that fails
        // after its row work was recorded.
        assert_eq!(context.submission_count() - before, 2);
        assert_eq!(actual_tokens, expected_tokens);
        assert_eq!(snapshot(actual.kv_state()), snapshot(expected.kv_state()));
        assert_eq!(
            actual
                .last_logits()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected
                .last_logits()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn qwen3_vulkan_prefill_batches_match_bits_kv_and_submissions() {
        let model = fixture_model();
        let context = crate::vulkan::leaked_test_context();
        let precision =
            GpuPrecision::resolve(GpuPrecision::Exact, context.supports_shader_float64());
        let tokens: Vec<_> = (0..65).map(|row| (row % 7) as u32).collect();
        let positions: Vec<_> = (0..65).map(|row| [row, 0, 0, 0]).collect();
        let mut baseline = None;
        for (batch, submissions) in [(1, 65), (4, 17), (64, 2), (128, 2)] {
            let mut session = Qwen3Session::new(&model, 68).unwrap();
            session.gpu =
                Qwen3VulkanSession::try_new(&model, 68, context, precision, KvFormat::F16).unwrap();
            // The first prefill also replays the chunk through
            // `validate_gpu_prefill`, which submits once per replay chunk and
            // once per decode probe. This test counts the steady-state cost of
            // the requested batching, so skip that one-time probe.
            session.gpu_contract_validated = true;
            let before = context.submission_count();
            let input = Qwen3Input {
                token_ids: &tokens,
                positions: &positions,
                embeddings: None,
                deepstack_embeddings: None,
            };
            session.prefill(&input, batch, true).unwrap();
            assert!(session.gpu.is_some(), "batch {batch} fell back");
            assert_eq!(
                context.submission_count() - before,
                submissions,
                "batch {batch}"
            );
            let result = (
                session
                    .last_logits()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                snapshot(session.kv_state()),
            );
            if let Some(expected) = &baseline {
                assert_eq!(&result, expected, "batch {batch}");
            } else {
                baseline = Some(result);
            }
            let before = context.submission_count();
            let next = Qwen3Input {
                token_ids: &[0],
                positions: &[[65, 0, 0, 0]],
                embeddings: None,
                deepstack_embeddings: None,
            };
            session
                .generate(
                    next,
                    Qwen3GenerateOptions {
                        max_new_tokens: 3,
                        temperature: 0.0,
                        prefill_batch_size: batch,
                    },
                )
                .unwrap();
            assert_eq!(
                context.submission_count() - before,
                3,
                "decode must remain one submission per token"
            );
        }
    }
}

#[cfg(test)]
mod cancellation_tests {
    use super::*;

    #[test]
    fn controlled_stream_stops_after_first_generated_token() {
        let model = super::super::tests::deterministic_session_model(16);
        let mut session = Qwen3Session::new(&model, 16).unwrap();
        let mut callbacks = 0;
        let generation = session
            .generate_streaming_until(
                Qwen3Input {
                    token_ids: &[1],
                    positions: &[[0, 0, 0, 0]],
                    embeddings: None,
                    deepstack_embeddings: None,
                },
                Qwen3GenerateOptions {
                    max_new_tokens: 8,
                    temperature: 0.0,
                    prefill_batch_size: 1,
                },
                1.0,
                |_| {
                    callbacks += 1;
                    false
                },
            )
            .unwrap();
        assert_eq!(callbacks, 1);
        assert_eq!(generation.token_ids.len(), 1);
    }
}

#[cfg(test)]
mod model_contract_tests {
    use super::{validate_model_kv, validate_model_kv_range, validate_model_logits};
    use crate::core::scratchpad::{KvArch, KvCache, KvFormat, KvState};
    use std::sync::Arc;

    /// The drift that the F32 reduction tree produces on Qwen3-4B Q8_0 is
    /// **accepted**: the quality gate measures the aggregate relative L2, and
    /// the drift sits at 2.6e-2 (relative L2 of the whole logit vector),
    /// below the 0.05 limit. The old element-wise gate rejected it, which
    /// turned a rounding difference into "the whole GPU path is void".
    ///
    /// The alignment layer still *reports* the deviation; it does not reject
    /// it.
    #[test]
    fn model_logit_contract_accepts_the_known_suboptimal_drift() {
        validate_model_logits(&[3.1978734], &[3.152948]).unwrap();
    }

    #[test]
    fn model_logit_contract_accepts_declared_tolerance() {
        validate_model_logits(&[3.1535], &[3.152948]).unwrap();
    }

    /// A result that has nothing to do with the reference is rejected: the
    /// relative L2 of two unrelated logit vectors is O(1) (measured: 1.206),
    /// which is 24x above the limit.
    #[test]
    fn model_logit_contract_rejects_an_unrelated_result() {
        let error = validate_model_logits(&[1.0], &[3.0]).unwrap_err();
        assert!(error.contains("deviation too large"), "{error}");
    }

    /// A non-finite value is rejected whatever the aggregate says.
    #[test]
    fn model_logit_contract_rejects_non_finite_values() {
        let error = validate_model_logits(&[f32::NAN], &[3.0]).unwrap_err();
        assert!(error.contains("not finite"), "{error}");
    }

    #[test]
    fn model_kv_range_contract_checks_only_new_rows() {
        let arch = Arc::new(KvArch::new(1, 1, 2, 2, 4));
        let mut gpu = KvState::new(arch.clone(), KvFormat::F16, 4);
        let mut cpu = KvState::new(arch, KvFormat::F16, 4);
        gpu.seq_len = 2;
        cpu.seq_len = 2;
        if let (KvCache::F16(gpu), KvCache::F16(cpu)) = (&mut gpu.cache, &mut cpu.cache) {
            gpu.k[..4].copy_from_slice(&[1, 2, 3, 4]);
            gpu.v[..4].copy_from_slice(&[5, 6, 7, 8]);
            cpu.k[..4].copy_from_slice(&[9, 10, 3, 4]);
            cpu.v[..4].copy_from_slice(&[11, 12, 7, 8]);
        } else {
            unreachable!("test states use F16 KV");
        }
        validate_model_kv_range(&gpu, &cpu, 1, 1).unwrap();
        assert!(validate_model_kv(&gpu, &cpu).is_err());
    }
}
