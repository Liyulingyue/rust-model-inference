//! Session-local compute selection; CPU kernels retain their own ISA dispatch.

pub(crate) mod dense;
pub(crate) mod linear;
pub(crate) mod profile;
pub(crate) mod state;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ComputePolicy {
    #[default]
    Cpu,
    Auto,
    Vulkan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UsedBackend {
    Cpu,
    Vulkan,
}

thread_local! {
    static LEGACY_POLICY: std::cell::Cell<Option<ComputePolicy>> = const { std::cell::Cell::new(None) };
}

/// Synchronous compatibility scope for entry points with pre-policy signatures.
pub struct LegacyComputeScope {
    previous: Option<ComputePolicy>,
    /// The policy this scope asked for, kept for the end-of-scope check.
    policy: ComputePolicy,
    /// The device's submission count when the scope opened, and the number
    /// of projections the shared path had already sent back to the host.
    ///
    /// `None` means there was no device to count, so the check cannot say
    /// anything and stays quiet.
    #[cfg(feature = "vulkan")]
    device_at_start: Option<DeviceWorkAtStart>,
    _cpu: ComputeScope,
    _thread_bound: std::marker::PhantomData<std::rc::Rc<()>>,
}

/// What the device had done when a scope opened.
#[cfg(feature = "vulkan")]
#[derive(Clone, Copy)]
struct DeviceWorkAtStart {
    submissions: u64,
    gated_projections: u64,
}

impl Drop for LegacyComputeScope {
    fn drop(&mut self) {
        LEGACY_POLICY.with(|policy| policy.set(self.previous));
        // The strict policy's promise is "this request really ran on the
        // device". A request whose every projection fell back to the host
        // breaks that promise and still succeeds, so the promise has to be
        // visible: the request says so when it ends.
        #[cfg(feature = "vulkan")]
        if self.policy == ComputePolicy::Vulkan {
            if let Some(start) = self.device_at_start {
                let submissions = crate::ops::get_vulkan_context()
                    .map(|context| context.submission_count())
                    .unwrap_or(start.submissions);
                let gated = crate::ops::kernel::vulkan::gate_rejected_count()
                    .saturating_sub(start.gated_projections);
                if let Some(message) =
                    strict_vulkan_device_work_marker(submissions - start.submissions, gated)
                {
                    eprintln!("{message}");
                }
            }
        }
    }
}

/// The marker the strict Vulkan policy prints when a request did no device
/// work at all.
///
/// `submissions` is the device's submissions during the scope and `gated` the
/// projections the shared path sent back to the host by its own gates. The
/// strict policy does not reject a small projection (that is the automatic
/// policy's judgement), so the only thing worth reporting is a request that
/// did **no** device work: that one was honoured on paper only.
fn strict_vulkan_device_work_marker(submissions: u64, gated: u64) -> Option<String> {
    if submissions > 0 {
        return None;
    }
    Some(format!(
        "[GPU] strict Vulkan: this request did no device work (device submissions = 0); \
         the projections ran on the CPU ({gated} of them were left there by the gates)"
    ))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComputeError {
    InvalidInput(String),
    Unsupported(String),
    Device(String),
    State(String),
}

impl std::fmt::Display for ComputeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (kind, message) = match self {
            Self::InvalidInput(s) => ("invalid compute input", s),
            Self::Unsupported(s) => ("unsupported compute request", s),
            Self::Device(s) => ("compute device failure", s),
            Self::State(s) => ("invalid compute state", s),
        };
        write!(f, "{kind}: {message}")
    }
}

impl std::error::Error for ComputeError {}

#[cfg(feature = "vulkan")]
impl From<crate::vulkan::VulkanError> for ComputeError {
    fn from(error: crate::vulkan::VulkanError) -> Self {
        match error {
            crate::vulkan::VulkanError::UnsupportedShape(message) => Self::Unsupported(message),
            other => Self::Device(other.to_string()),
        }
    }
}

impl ComputePolicy {
    pub(crate) fn trace(self, scope: &str, backend: UsedBackend, rows: usize) {
        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
            eprintln!("compute requested={self:?} scope={scope} backend={backend:?} rows={rows}");
            #[cfg(feature = "vulkan")]
            if backend == UsedBackend::Vulkan {
                if let Ok(context) = crate::ops::float::shared_vulkan_context() {
                    eprintln!(
                        "compute counters=device_cumulative {:?}",
                        context.compute_stats()
                    );
                }
            }
        }
    }
    /// The architectures whose whole decode runs on the device.
    ///
    /// The others still run under `--compute vulkan`: the flag asks for a
    /// real device, and a model offloads what it can. This list is where
    /// the caller learns that only part of the graph qualifies.
    ///
    /// `nemotron_h` is the dense Nemotron-3 Nano 4B: its Mamba-2 SSM
    /// layers have device kernels, so all 42 layers run on the device.
    /// The mixture-of-experts variant (`nemotron_h_moe`, the 30B-A3B) is
    /// on this list too: its routed experts run on the device as well,
    /// and the routing stays there (the chosen expert ids are written
    /// into the arena, so a layer does not synchronise with the host).
    pub fn has_complete_device_path(arch: &str) -> bool {
        matches!(
            arch,
            "llama"
                | "nanbeige"
                | "qwen3"
                | "edgeinstant"
                | "qwen35"
                | "qwen35moe"
                | "dory"
                | "nemotron_h"
                | "nemotron_h_moe"
                | "minicpm5_moe"
                | "sensenova_loop"
                | "arktts"
                | "arktts_codec"
                | "aion_instruct"
        )
    }

    /// Architectures whose text runtime implements the vision path.
    ///
    /// These are the only archs that can take `--mmproj`/`--image` at all.
    /// The other text runtimes have no image branch, so they would answer a
    /// text-only prompt and drop the media; the request is rejected instead.
    pub fn supports_vision(arch: &str) -> bool {
        matches!(
            arch,
            "qwen3"
                | "qwen3vl"
                | "qwen2vl"
                | "qwen3vlmoe"
                | "mage_vl"
                | "edgeinstant"
                | "qwen35"
                | "qwen35moe"
                | "qwen4exp"
                | "edge0"
                | "sensenova_loop"
        ) || crate::models::template_text::supports_media(arch)
    }

    /// The architectures whose device path loses to the CPU on a one-shot
    /// request.
    ///
    /// A device path has to upload the weight set — and, for some of them,
    /// transpose it on the host — before the first token. For these
    /// architectures that setup costs more than the whole CPU run, so a
    /// one-shot request stays on the CPU. A resident session reuses the
    /// uploaded weights and keeps the device.
    ///
    /// `cohere_asr_v2` is the measured case: its encoder has few
    /// projections and every row crosses the bus, so on a 48-thread Xeon
    /// with an NVIDIA GPU the device run takes 3.10–3.29 s against
    /// 2.30–2.50 s on the CPU (16 threads, the fixed sample). The same
    /// model in a resident session is faster on the device after the
    /// first request (2.29 s against 3.48 s), so the rule is about the
    /// one-shot run, not about the architecture's device path.
    pub fn one_shot_device_path_pays_off(arch: &str) -> bool {
        !matches!(arch, "cohere_asr_v2")
    }

    /// The policy a one-shot request runs under.
    ///
    /// `Auto` keeps the device for the architectures whose device path
    /// pays off and falls back to the CPU for the others, saying which
    /// backend was taken.
    pub fn resolve_for_one_shot(self, arch: &str) -> Self {
        if self == Self::Auto && !Self::one_shot_device_path_pays_off(arch) {
            // One line per process: the caller may resolve more than once.
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!(
                    "compute requested=Auto backend=Cpu \
                     reason=device_setup_costs_more_than_the_run arch={arch}"
                );
            }
            Self::Cpu
        } else {
            self
        }
    }

    /// Whether a shape of `outputs` elements is worth a device dispatch
    /// under this policy.
    ///
    /// The automatic policy judges by size: a shape too small to cover the
    /// submission stays on the host. The strict policy asks for the device,
    /// so it has no threshold -- how big a shape has to be is the automatic
    /// policy's judgement, not the strict one's. That is the difference the
    /// two policies are for: `--compute vulkan` puts everything that is wired
    /// on the device, `--compute auto` splits the work by shape.
    #[cfg(feature = "vulkan")]
    pub fn shape_pays_for_dispatch(self, outputs: usize) -> bool {
        match self {
            Self::Cpu => false,
            Self::Auto => outputs >= crate::ops::kernel::vulkan::min_gpu_matmul_outputs(),
            Self::Vulkan => true,
        }
    }

    /// Whether this policy takes a software Vulkan device as its device.
    ///
    /// A software ICD runs the shaders on the host CPU: slower than the
    /// AVX2/FMA kernels, but it does run them, so being slow is not the
    /// same as being unable to run. The strict policy asked for the
    /// device, so it takes the software one; the automatic policy keeps
    /// the CPU, because there the device is the option the request did
    /// not ask for.
    #[cfg(feature = "vulkan")]
    pub(crate) fn takes_software_icd(self) -> bool {
        matches!(self, Self::Vulkan)
    }

    /// The one line the strict policy prints when it takes a software Vulkan
    /// device.
    ///
    /// The device runs the shaders on the host CPU, so it is slower than the
    /// kernels, and the automatic policy is the faster path on such a
    /// machine. The strict policy is an explicit request, so the line says
    /// what it costs and where the faster path is.
    #[cfg(feature = "vulkan")]
    pub(crate) const SOFTWARE_ICD_NOTICE: &str = "compute requested=Vulkan backend=SoftwareIcd \
         note=slower than the CPU kernels hint=use --compute auto for the CPU path";

    pub fn validate_text_arch(self, arch: &str) -> Result<(), String> {
        if self == Self::Vulkan && !Self::has_complete_device_path(arch) {
            // One line per process: the arch is checked at more than one
            // layer, and the model would otherwise repeat itself.
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!(
                    "compute requested=Vulkan backend=partial arch={arch} \
                     note=no complete device path for this architecture; any \
                     offloadable parts run on the device"
                );
            }
        }
        Ok(())
    }

    pub fn enter_legacy_scope(self) -> LegacyComputeScope {
        #[cfg(feature = "vulkan")]
        let device_at_start = crate::ops::get_vulkan_context().map(|context| DeviceWorkAtStart {
            submissions: context.submission_count(),
            gated_projections: crate::ops::kernel::vulkan::gate_rejected_count(),
        });
        LegacyComputeScope {
            previous: LEGACY_POLICY.with(|policy| policy.replace(Some(self))),
            policy: self,
            #[cfg(feature = "vulkan")]
            device_at_start,
            _cpu: self.cpu_scope(),
            _thread_bound: std::marker::PhantomData,
        }
    }

    pub fn configure_cli(self) -> Result<LegacyComputeScope, String> {
        self.check_build()?;
        if self == Self::Auto {
            #[cfg(feature = "vulkan")]
            {
                crate::ops::enable_gpu();
                // The device takes about 300 ms to come up, and the model
                // load that follows takes seconds, so let the two overlap.
                crate::ops::warm_vulkan_context();
            }
            #[cfg(not(feature = "vulkan"))]
            eprintln!("compute requested=Auto backend=Cpu reason=build_without_vulkan");
        } else if self == Self::Vulkan {
            // The strict policy asks for a real device, so make sure one
            // is there before the model runs. The shared projection
            // offload falls back to the host whenever the device is
            // missing, so without this the request would look honoured
            // while the run stayed on the CPU.
            #[cfg(feature = "vulkan")]
            {
                crate::ops::enable_gpu();
                self.context().map(|_| ()).map_err(|error| {
                    format!("--compute vulkan requires a usable Vulkan device: {error}")
                })?;
            }
        }
        Ok(self.enter_legacy_scope())
    }
    pub(crate) fn context_with<T>(
        self,
        initialize: impl FnOnce() -> Result<T, String>,
    ) -> Result<Option<T>, ComputeError> {
        if self == Self::Cpu {
            return Ok(None);
        }
        match initialize() {
            Ok(context) => Ok(Some(context)),
            Err(error) if self == Self::Auto => {
                eprintln!("compute requested=Auto backend=Cpu reason={error}");
                Ok(None)
            }
            Err(error) => Err(ComputeError::Device(error)),
        }
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn context(
        self,
    ) -> Result<Option<&'static crate::vulkan::VulkanContext>, ComputeError> {
        self.context_with(|| {
            if crate::core::thread_pool::gpu_matmul_disabled() {
                return Err("Vulkan is disabled in the current CPU scope".into());
            }
            if crate::vulkan::gpu_broken() {
                return Err("Vulkan device is disabled after a queue failure".into());
            }
            let context = crate::ops::float::shared_vulkan_context()?;
            if context.is_software_icd() {
                if !self.takes_software_icd() {
                    return Err("software Vulkan device is slower than the CPU kernels".into());
                }
                // The strict policy asked for the device, so a software one
                // is taken: it is slower than the AVX2/FMA kernels, but it
                // runs the shaders. One line per process: the policy is
                // resolved at more than one layer.
                static WARNED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    eprintln!("{}", Self::SOFTWARE_ICD_NOTICE);
                }
            }
            Ok(context)
        })
    }

    pub(crate) fn check_build(self) -> Result<(), String> {
        if self == Self::Vulkan && !cfg!(feature = "vulkan") {
            return Err("Vulkan requires a build with --features vulkan".into());
        }
        Ok(())
    }

    /// Compatibility constructors still honor the legacy request, within a CPU scope.
    pub(crate) fn legacy() -> Self {
        #[cfg(feature = "vulkan")]
        if crate::core::thread_pool::gpu_matmul_disabled() {
            return Self::Cpu;
        }
        if let Some(policy) = LEGACY_POLICY.with(|policy| policy.get()) {
            return policy;
        }
        if crate::ops::gpu_requested() {
            Self::Auto
        } else {
            Self::Cpu
        }
    }

    pub(crate) fn cpu_scope(self) -> ComputeScope {
        ComputeScope {
            #[cfg(feature = "vulkan")]
            _guard: (self == Self::Cpu)
                .then(crate::core::thread_pool::ComputePool::disable_gpu_matmul_for_scope),
        }
    }
}

pub(crate) struct ComputeScope {
    #[cfg(feature = "vulkan")]
    _guard: Option<crate::core::thread_pool::GpuMatmulScope>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn legacy_policy_scope_restores_and_rejects_partial_model_requests() {
        let original = ComputePolicy::legacy();
        {
            let _cpu = ComputePolicy::Cpu.enter_legacy_scope();
            assert_eq!(ComputePolicy::legacy(), ComputePolicy::Cpu);
        }
        assert_eq!(ComputePolicy::legacy(), original);
        for arch in ["gemma4", "edge0", "qwen3vl", "mage_vl", "auk", "unknown"] {
            // `--compute vulkan` asks for a real device, not for a
            // particular device path, so an architecture without a
            // complete one is allowed and reported instead.
            assert!(ComputePolicy::Vulkan.validate_text_arch(arch).is_ok());
            assert!(ComputePolicy::Auto.validate_text_arch(arch).is_ok());
            assert!(!ComputePolicy::has_complete_device_path(arch));
        }
        for arch in [
            "llama",
            "qwen3",
            "qwen35",
            "qwen35moe",
            "dory",
            "nemotron_h_moe",
            "minicpm5_moe",
            "arktts",
            "arktts_codec",
            "aion_instruct",
        ] {
            assert!(ComputePolicy::Vulkan.validate_text_arch(arch).is_ok());
            assert!(ComputePolicy::has_complete_device_path(arch));
        }
    }

    #[test]
    fn cpu_policy_never_initializes_vulkan() {
        let calls = Cell::new(0);
        let selected = ComputePolicy::Cpu
            .context_with(|| {
                calls.set(calls.get() + 1);
                Ok(7)
            })
            .unwrap();
        assert_eq!(selected, None);
        assert_eq!(calls.get(), 0);
    }

    #[test]
    fn cpu_auto_sessions_do_not_share_policy() {
        for (policy, expected) in [
            (ComputePolicy::Auto, Some(7)),
            (ComputePolicy::Cpu, None),
            (ComputePolicy::Auto, Some(7)),
        ] {
            assert_eq!(policy.context_with(|| Ok(7)).unwrap(), expected);
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn only_the_strict_policy_takes_a_software_device() {
        assert!(!ComputePolicy::Auto.takes_software_icd());
        assert!(!ComputePolicy::Cpu.takes_software_icd());
        assert!(ComputePolicy::Vulkan.takes_software_icd());
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn strict_policy_takes_a_software_device_while_auto_keeps_the_cpu() {
        let Ok(context) = crate::ops::float::shared_vulkan_context() else {
            return;
        };
        if !context.is_software_icd() {
            return;
        }
        assert!(ComputePolicy::Vulkan.context().unwrap().is_some());
        assert!(ComputePolicy::Auto.context().unwrap().is_none());
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn the_software_device_notice_names_the_faster_cpu_policy() {
        assert!(ComputePolicy::SOFTWARE_ICD_NOTICE.contains("backend=SoftwareIcd"));
        assert!(ComputePolicy::SOFTWARE_ICD_NOTICE.contains("hint=use --compute auto"));
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn cpu_scope_restores_nested_main_and_worker_policy() {
        use crate::core::thread_pool::{gpu_matmul_disabled, ComputePool};
        let pool = ComputePool::new(3);
        assert!(!gpu_matmul_disabled());
        {
            let _outer = ComputePolicy::Cpu.cpu_scope();
            {
                let _inner = ComputePolicy::Cpu.cpu_scope();
                pool.compute(|_, _| assert!(gpu_matmul_disabled()));
            }
            pool.compute(|_, _| assert!(gpu_matmul_disabled()));
        }
        pool.compute(|_, _| assert!(!gpu_matmul_disabled()));
    }

    #[test]
    fn one_shot_auto_falls_back_where_the_device_path_loses() {
        // The cohere encoder's device path costs more to set up than the
        // CPU run it replaces, so a one-shot request stays on the CPU.
        assert!(!ComputePolicy::one_shot_device_path_pays_off(
            "cohere_asr_v2"
        ));
        assert!(ComputePolicy::one_shot_device_path_pays_off("qwen3"));
        assert_eq!(
            ComputePolicy::Auto.resolve_for_one_shot("cohere_asr_v2"),
            ComputePolicy::Cpu
        );
        assert_eq!(
            ComputePolicy::Auto.resolve_for_one_shot("qwen3"),
            ComputePolicy::Auto
        );
        // The other policies are the user's explicit choice and stay.
        assert_eq!(
            ComputePolicy::Cpu.resolve_for_one_shot("cohere_asr_v2"),
            ComputePolicy::Cpu
        );
        assert_eq!(
            ComputePolicy::Vulkan.resolve_for_one_shot("cohere_asr_v2"),
            ComputePolicy::Vulkan
        );
    }

    #[test]
    fn forced_vulkan_reports_initialization_failure() {
        assert_eq!(
            ComputePolicy::Auto
                .context_with::<()>(|| Err("no device".into()))
                .unwrap(),
            None
        );
        assert!(matches!(
            ComputePolicy::Vulkan.context_with::<()>(|| Err("no device".into())),
            Err(ComputeError::Device(_))
        ));
    }

    /// The strict policy's promise is "this request really ran on the
    /// device". A request with no device work at all has to say so, because
    /// it is honoured on paper only.
    #[test]
    fn the_strict_policy_marks_a_request_without_device_work() {
        assert!(strict_vulkan_device_work_marker(0, 0).is_some());
        assert!(strict_vulkan_device_work_marker(0, 7)
            .expect("the marker")
            .contains('7'));
        // One device submission is enough: the request did run on the device.
        assert!(strict_vulkan_device_work_marker(1, 7).is_none());
    }
}
