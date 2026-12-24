//! VoxCPM2's causal language stacks, local patch encoder and flow sampler.
mod config;
mod transformer;

use self::config::Config;
#[cfg(feature = "vulkan")]
use self::transformer::device;
use self::transformer::{AttentionMode, Kv, Rope, Stack};
use crate::compute::linear::LinearExecutor;
use crate::compute::ComputePolicy;
use crate::core::{tensor::TensorSource, thread_pool::ComputePool};
use crate::ops::math::torch28_exp;
use crate::ops::nn::{load_float_values, Linear};
use crate::ops::{silu_inplace, vec_add_into};
use std::collections::HashMap;
use std::sync::Arc;

// These bound the linear executor's staging buffers independently of the
// context length. CPU KV grows with the request. Device KV reuses storage.
const PREFILL_ROWS: usize = 32;
const MAX_FLOW_STEPS: usize = 100;

pub(super) enum Input<'a> {
    Token(u32),
    /// One `[patch_size, feat_dim]` latent patch in time-major order.
    Patch(&'a [f32]),
}

#[derive(yoke::Yokeable)]
pub(super) struct Network<'a> {
    #[cfg(feature = "vulkan")]
    device: std::sync::Mutex<device::Cache>,
    config: Config,
    rope: Rope,
    embedding: Linear<'a>,
    base: Stack<'a>,
    residual: Stack<'a>,
    local: PatchEncoder<'a>,
    dit: Dit<'a>,
    fsq_in: Linear<'a>,
    fsq_out: Linear<'a>,
    fuse: Linear<'a>,
    lm_to_dit: Linear<'a>,
    res_to_dit: Linear<'a>,
    stop_proj: Linear<'a>,
    stop_head: Linear<'a>,
}

impl<'a> Network<'a> {
    pub(super) fn load(source: &'a dyn TensorSource, config_json: &str) -> Result<Self, String> {
        let config = Config::parse(config_json)?;
        let width = config.base().width;
        let dit_width = config.dit().width;
        let dense = |name, k, n| linear(source, name, k, n, true);
        let rope = config.rope();
        Ok(Self {
            embedding: linear(
                source,
                "base_lm.embed_tokens",
                width,
                config.vocab_size(),
                false,
            )?,
            base: Stack::load(source, "base_lm", config.base(), AttentionMode::Causal)?,
            residual: Stack::load(
                source,
                "residual_lm",
                config.residual(),
                AttentionMode::Causal,
            )?,
            local: PatchEncoder::load(source, &config)?,
            dit: Dit::load(source, &config)?,
            fsq_in: dense("fsq_layer.in_proj", width, config.fsq_dim())?,
            fsq_out: dense("fsq_layer.out_proj", config.fsq_dim(), width)?,
            fuse: dense("fusion_concat_proj", 2 * width, width)?,
            lm_to_dit: dense("lm_to_dit_proj", width, dit_width)?,
            res_to_dit: dense("res_to_dit_proj", width, dit_width)?,
            stop_proj: dense("stop_proj", width, width)?,
            stop_head: linear(source, "stop_head", width, 2, false)?,
            #[cfg(feature = "vulkan")]
            device: std::sync::Mutex::new(device::Cache::Cold),
            config,
            rope,
        })
    }

    pub(super) fn context_len(&self) -> usize {
        self.config.context_len()
    }

    pub(super) fn patch_size(&self) -> usize {
        self.config.patch_size()
    }

    pub(super) fn feat_dim(&self) -> usize {
        self.config.feat_dim()
    }

    pub(super) fn vocab_size(&self) -> usize {
        self.config.vocab_size()
    }

    fn patch_width(&self) -> usize {
        self.patch_size() * self.feat_dim()
    }

    fn stacks(&self) -> [&Stack<'a>; 4] {
        [
            &self.base,
            &self.residual,
            &self.local.stack,
            &self.dit.stack,
        ]
    }

    fn heads(&self) -> Vec<&Linear<'a>> {
        let mut linears = vec![
            &self.fsq_in,
            &self.fsq_out,
            &self.fuse,
            &self.lm_to_dit,
            &self.res_to_dit,
            &self.stop_proj,
            &self.stop_head,
        ];
        self.local.linears(&mut linears);
        self.dit.linears(&mut linears);
        linears
    }

    fn executor(
        &self,
        policy: ComputePolicy,
        pool: Arc<ComputePool>,
    ) -> Result<Executor<'_, 'a>, String> {
        #[cfg(feature = "vulkan")]
        if policy != ComputePolicy::Cpu && !crate::ops::scalar_mode() {
            if let Some(run) = device::Run::acquire(self, policy)? {
                return Ok(Executor::Resident(run));
            }
        }
        let mut linears = self.heads();
        for stack in self.stacks() {
            stack.linears(&mut linears);
        }
        // Prepared F16 batches round the activations to half. The shared
        // weight-only binding keeps F32 inputs for both one and many rows,
        // including the classifier-free guidance pair.
        let bindings = linears
            .iter()
            .map(|linear| linear.weight_only_binding())
            .collect();
        let exec = LinearExecutor::new(policy, bindings, PREFILL_ROWS, pool)
            .map_err(|error| format!("VoxCPM2 linear executor: {error}"))?;
        if policy == ComputePolicy::Vulkan && !exec.uses_vulkan() {
            return Err("VoxCPM2 requires device linear execution in strict Vulkan mode".into());
        }
        Ok(Executor::Linear(exec))
    }

    pub(super) fn session(
        &self,
        policy: ComputePolicy,
        pool: Arc<ComputePool>,
    ) -> Result<Session<'_, 'a>, String> {
        let exec = self.executor(policy, pool)?;
        Ok(Session {
            network: self,
            exec,
            base_kv: self.base.cache(),
            residual_kv: self.residual.cache(),
            base_hidden: Vec::new(),
            residual_hidden: Vec::new(),
            position: 0,
            delta_time: None,
            times: HashMap::new(),
        })
    }

    fn fsq(
        &self,
        exec: &mut Executor<'_, 'a>,
        hidden: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        let mut values = project(&self.fsq_in, exec, hidden, rows)?;
        for value in &mut values {
            *value = value.tanh();
        }
        round_fsq_inplace(&mut values, self.config.fsq_scale());
        project(&self.fsq_out, exec, &values, rows)
    }
}

enum Executor<'s, 'a> {
    Linear(LinearExecutor<'s, 'a>),
    #[cfg(feature = "vulkan")]
    Resident(device::Run<'s, 'a>),
}

pub(super) struct Session<'s, 'a> {
    network: &'s Network<'a>,
    exec: Executor<'s, 'a>,
    base_kv: Vec<Kv>,
    residual_kv: Vec<Kv>,
    base_hidden: Vec<f32>,
    residual_hidden: Vec<f32>,
    position: usize,
    // The inference checkpoint always conditions the delta-time MLP on zero.
    delta_time: Option<Vec<f32>>,
    // Independent of the latent, LM output and conditioning. Reuse the
    // time and delta-time MLP sum at each Euler time across patches.
    times: HashMap<u32, Vec<f32>>,
}

impl<'a> Session<'_, 'a> {
    pub(super) fn uses_vulkan(&self) -> bool {
        match &self.exec {
            Executor::Linear(exec) => exec.uses_vulkan(),
            #[cfg(feature = "vulkan")]
            Executor::Resident(_) => true,
        }
    }

    pub(super) fn hidden(&self) -> (&[f32], &[f32]) {
        (&self.base_hidden, &self.residual_hidden)
    }

    pub(super) fn prefill(&mut self, inputs: &[Input<'_>]) -> Result<(), String> {
        let net = self.network;
        if self.position != 0 || inputs.is_empty() || inputs.len() > net.context_len() {
            return Err("Invalid VoxCPM2 prefill length or session already initialized".into());
        }
        for input in inputs {
            match input {
                Input::Token(token) if *token as usize >= net.vocab_size() => {
                    return Err(format!("VoxCPM2 text token {token} has no embedding"));
                }
                Input::Patch(patch) => self.check_patch(patch)?,
                Input::Token(_) => {}
            }
        }
        let width = net.config.base().width;
        let mut base_kv = net.base.cache();
        let mut residual_kv = net.residual.cache();
        for inputs in inputs.chunks(PREFILL_ROWS) {
            let rows = inputs.len();
            let patches: Vec<_> = inputs
                .iter()
                .filter_map(|input| match input {
                    Input::Patch(patch) => Some(*patch),
                    Input::Token(_) => None,
                })
                .collect();
            let patches = net.local.encode(&mut self.exec, &net.rope, &patches)?;
            let mut encoded = patches.chunks_exact(width);
            let mut features = vec![0.0; rows * width];
            for (row, input) in features.chunks_exact_mut(width).zip(inputs) {
                match input {
                    Input::Token(token) => net.embedding.embedding_lookup(*token, row)?,
                    Input::Patch(_) => {
                        row.copy_from_slice(encoded.next().expect("one encoding per patch"))
                    }
                }
            }
            let mut lm = net.base.forward(
                &mut self.exec,
                features,
                rows,
                1,
                Some(&net.rope),
                Some(&mut base_kv),
            )?;
            self.apply_audio_fsq(&mut lm, inputs, width)?;

            // The acoustic LM fuses the semantic output with the original
            // patch embedding; text positions receive a zero audio vector.
            let mut encoded = patches.chunks_exact(width);
            let zeros = vec![0.0; width];
            let mut fused = Vec::with_capacity(rows * width * 2);
            for (row, item) in lm.chunks_exact(width).zip(inputs) {
                fused.extend_from_slice(row);
                fused.extend_from_slice(match item {
                    Input::Token(_) => &zeros,
                    Input::Patch(_) => encoded.next().expect("one encoding per patch"),
                });
            }
            let fused = project(&net.fuse, &mut self.exec, &fused, rows)?;
            let residual = net.residual.forward(
                &mut self.exec,
                fused,
                rows,
                1,
                None,
                Some(&mut residual_kv),
            )?;
            self.base_hidden = lm[(rows - 1) * width..].to_vec();
            self.residual_hidden = residual[(rows - 1) * width..].to_vec();
        }
        self.position = inputs.len();
        self.base_kv = base_kv;
        self.residual_kv = residual_kv;
        Ok(())
    }

    fn apply_audio_fsq(
        &mut self,
        lm: &mut [f32],
        inputs: &[Input<'_>],
        width: usize,
    ) -> Result<(), String> {
        let mut selected = Vec::new();
        for (row, input) in lm.chunks_exact(width).zip(inputs) {
            if matches!(input, Input::Patch(_)) {
                selected.extend_from_slice(row);
            }
        }
        if !selected.is_empty() {
            let quantized = self
                .network
                .fsq(&mut self.exec, &selected, selected.len() / width)?;
            let mut quantized = quantized.chunks_exact(width);
            for (row, input) in lm.chunks_exact_mut(width).zip(inputs) {
                if matches!(input, Input::Patch(_)) {
                    row.copy_from_slice(quantized.next().expect("an FSQ output per selected row"));
                }
            }
        }
        Ok(())
    }

    pub(super) fn diffuse(
        &mut self,
        noise: &[f32],
        cond: &[f32],
        steps: usize,
        cfg: f32,
    ) -> Result<Vec<f32>, String> {
        self.ensure_initialized()?;
        self.check_patch(noise)?;
        self.check_patch(cond)?;
        let net = self.network;
        let mut mu = project(&net.lm_to_dit, &mut self.exec, &self.base_hidden, 1)?;
        mu.extend(project(
            &net.res_to_dit,
            &mut self.exec,
            &self.residual_hidden,
            1,
        )?);
        let dit = &net.dit;
        let cond = project(&dit.condition, &mut self.exec, cond, net.patch_size())?;
        if self.delta_time.is_none() {
            self.delta_time = Some(
                dit.delta_time
                    .forward(&mut self.exec, &dit.time_values(0.0))?,
            );
        }
        let delta_time = self.delta_time.as_deref().expect("delta-time initialized");
        euler(noise, steps, cfg, |x, time| {
            let embedding = match self.times.entry(time.to_bits()) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    let mut embedding = dit.time.forward(&mut self.exec, &dit.time_values(time))?;
                    vec_add_into(delta_time, &mut embedding);
                    entry.insert(embedding)
                }
            };
            dit.predict(
                &mut self.exec,
                &net.rope,
                x,
                &mu,
                embedding,
                &cond,
                net.patch_size(),
            )
        })
    }

    pub(super) fn stop_logits(&mut self) -> Result<[f32; 2], String> {
        self.ensure_initialized()?;
        let net = self.network;
        let mut hidden = project(&net.stop_proj, &mut self.exec, &self.base_hidden, 1)?;
        silu_inplace(&mut hidden);
        let logits = project(&net.stop_head, &mut self.exec, &hidden, 1)?;
        Ok([logits[0], logits[1]])
    }

    pub(super) fn advance(&mut self, patch: &[f32]) -> Result<(), String> {
        self.ensure_initialized()?;
        self.check_patch(patch)?;
        let net = self.network;
        if self.position >= net.context_len() {
            return Err("VoxCPM2 context exhausted".into());
        }
        let encoded = net.local.encode(&mut self.exec, &net.rope, &[patch])?;
        let base = net.base.forward(
            &mut self.exec,
            encoded.clone(),
            1,
            1,
            Some(&net.rope),
            Some(&mut self.base_kv),
        )?;
        let base = net.fsq(&mut self.exec, &base, 1)?;
        let mut fused = Vec::with_capacity(2 * base.len());
        fused.extend_from_slice(&base);
        fused.extend_from_slice(&encoded);
        let fused = project(&net.fuse, &mut self.exec, &fused, 1)?;
        let residual = net.residual.forward(
            &mut self.exec,
            fused,
            1,
            1,
            None,
            Some(&mut self.residual_kv),
        )?;
        self.base_hidden = base;
        self.residual_hidden = residual;
        self.position += 1;
        Ok(())
    }

    fn ensure_initialized(&self) -> Result<(), String> {
        if self.position == 0 {
            return Err("VoxCPM2 session requires prefill".into());
        }
        Ok(())
    }

    fn check_patch(&self, patch: &[f32]) -> Result<(), String> {
        if patch.len() != self.network.patch_width() || patch.iter().any(|x| !x.is_finite()) {
            return Err("Invalid VoxCPM2 latent patch shape or values".into());
        }
        Ok(())
    }
}

struct PatchEncoder<'a> {
    input: Linear<'a>,
    output: Linear<'a>,
    special: Vec<f32>,
    stack: Stack<'a>,
    patch_size: usize,
}

impl<'a> PatchEncoder<'a> {
    fn load(source: &'a dyn TensorSource, config: &Config) -> Result<Self, String> {
        let width = config.encoder().width;
        Ok(Self {
            input: linear(
                source,
                "feat_encoder.in_proj",
                config.feat_dim(),
                width,
                true,
            )?,
            output: linear(source, "enc_to_lm_proj", width, config.base().width, true)?,
            special: load_values(
                source,
                "feat_encoder.special_token",
                &[width as u64, 1, 1, 1],
            )?,
            stack: Stack::load(
                source,
                "feat_encoder.encoder",
                config.encoder(),
                AttentionMode::Bidirectional,
            )?,
            patch_size: config.patch_size(),
        })
    }

    fn linears<'s>(&'s self, linears: &mut Vec<&'s Linear<'a>>) {
        linears.extend([&self.input, &self.output]);
    }

    fn encode(
        &self,
        exec: &mut Executor<'_, 'a>,
        rope: &Rope,
        patches: &[&[f32]],
    ) -> Result<Vec<f32>, String> {
        let tokens = self.patch_size + 1;
        let width = self.special.len();
        let mut output = Vec::with_capacity(patches.len() * self.output.n_out());
        for batch in patches.chunks(PREFILL_ROWS / tokens) {
            let mut input = Vec::with_capacity(batch.len() * self.patch_size * self.input.n_in());
            for patch in batch {
                input.extend_from_slice(patch);
            }
            let projected = project(&self.input, exec, &input, batch.len() * self.patch_size)?;
            let mut hidden = Vec::with_capacity(batch.len() * tokens * width);
            for patch in projected.chunks_exact(self.patch_size * width) {
                hidden.extend_from_slice(&self.special);
                hidden.extend_from_slice(patch);
            }
            let hidden = self
                .stack
                .forward(exec, hidden, tokens, batch.len(), Some(rope), None)?;
            let mut cls = Vec::with_capacity(batch.len() * width);
            for item in hidden.chunks_exact(tokens * width) {
                cls.extend_from_slice(&item[..width]);
            }
            output.extend(project(&self.output, exec, &cls, batch.len())?);
        }
        Ok(output)
    }
}

struct TimeMlp<'a> {
    up: Linear<'a>,
    down: Linear<'a>,
}

impl<'a> TimeMlp<'a> {
    fn load(source: &'a dyn TensorSource, name: &str, width: usize) -> Result<Self, String> {
        Ok(Self {
            up: linear(source, &format!("{name}.linear_1"), width, width, true)?,
            down: linear(source, &format!("{name}.linear_2"), width, width, true)?,
        })
    }

    fn forward(&self, exec: &mut Executor<'_, 'a>, input: &[f32]) -> Result<Vec<f32>, String> {
        let mut hidden = project(&self.up, exec, input, 1)?;
        silu_inplace(&mut hidden);
        project(&self.down, exec, &hidden, 1)
    }
}

struct Dit<'a> {
    input: Linear<'a>,
    condition: Linear<'a>,
    output: Linear<'a>,
    time: TimeMlp<'a>,
    delta_time: TimeMlp<'a>,
    stack: Stack<'a>,
    time_freqs: Vec<f32>,
}

impl<'a> Dit<'a> {
    fn load(source: &'a dyn TensorSource, config: &Config) -> Result<Self, String> {
        let width = config.dit().width;
        let feat = config.feat_dim();
        let prefix = "feat_decoder.estimator";
        let half = width / 2;
        let multiplier = -(10000.0_f64.ln() / (half - 1) as f64) as f32;
        let time_freqs = (0..half)
            .map(|i| torch28_exp(multiplier * i as f32))
            .collect();
        Ok(Self {
            input: linear(source, &format!("{prefix}.in_proj"), feat, width, true)?,
            condition: linear(source, &format!("{prefix}.cond_proj"), feat, width, true)?,
            output: linear(source, &format!("{prefix}.out_proj"), width, feat, true)?,
            time: TimeMlp::load(source, &format!("{prefix}.time_mlp"), width)?,
            delta_time: TimeMlp::load(source, &format!("{prefix}.delta_time_mlp"), width)?,
            stack: Stack::load(
                source,
                &format!("{prefix}.decoder"),
                config.dit(),
                AttentionMode::Bidirectional,
            )?,
            time_freqs,
        })
    }

    fn linears<'s>(&'s self, linears: &mut Vec<&'s Linear<'a>>) {
        linears.extend([
            &self.input,
            &self.condition,
            &self.output,
            &self.time.up,
            &self.time.down,
            &self.delta_time.up,
            &self.delta_time.down,
        ]);
    }

    fn time_values(&self, time: f32) -> Vec<f32> {
        let half = self.time_freqs.len();
        let mut embedding = vec![0.0; 2 * half];
        let (sin, cos) = embedding.split_at_mut(half);
        let time = 1000.0 * time;
        for ((sin, cos), &frequency) in sin.iter_mut().zip(cos).zip(&self.time_freqs) {
            (*sin, *cos) = sin_cos(time * frequency);
        }
        embedding
    }

    #[allow(clippy::too_many_arguments)]
    fn predict(
        &self,
        exec: &mut Executor<'_, 'a>,
        rope: &Rope,
        x: &[f32],
        mu: &[f32],
        time: &[f32],
        condition: &[f32],
        patch: usize,
    ) -> Result<[Vec<f32>; 2], String> {
        let width = self.input.n_out();
        let x = project(&self.input, exec, x, patch)?;
        // Both CFG branches get [two LM tokens, time, cond, x]. The
        // unconditional branch zeroes the two projected LM tokens only.
        let tokens = 2 * patch + 3;
        let mut hidden = Vec::with_capacity(2 * tokens * width);
        hidden.extend_from_slice(mu);
        hidden.extend_from_slice(time);
        hidden.extend_from_slice(condition);
        hidden.extend_from_slice(&x);
        hidden.resize(hidden.len() + 2 * width, 0.0);
        hidden.extend_from_slice(time);
        hidden.extend_from_slice(condition);
        hidden.extend_from_slice(&x);
        let hidden = self
            .stack
            .forward(exec, hidden, tokens, 2, Some(rope), None)?;
        let mut tail = Vec::with_capacity(2 * patch * width);
        for branch in hidden.chunks_exact(tokens * width) {
            tail.extend_from_slice(&branch[(tokens - patch) * width..]);
        }
        let mut projected = project(&self.output, exec, &tail, 2 * patch)?;
        let unconditioned = projected.split_off(patch * self.output.n_out());
        Ok([projected, unconditioned])
    }
}

// The versioned converter changes only transformer projection storage.
// Validate that contract independently of the kernels' dispatch decisions.
fn check_storage(source: &dyn TensorSource, name: &str, dims: &[u64]) -> Result<(), String> {
    use crate::core::tensor::{require_tensor_meta, GGMLType, MetaValue};
    let format = super::required_metadata(source, "voxcpm2.format")?;
    let (file_type, projection) = match format {
        "f32" => (0, GGMLType::F32),
        "f16" => (1, GGMLType::F16),
        "bf16" => (32, GGMLType::BF16),
        "q8_0" => (7, GGMLType::Q8_0),
        "q4_0" => (2, GGMLType::Q4_0),
        "q4_1" => (3, GGMLType::Q4_1),
        "q4_k" => (14, GGMLType::Q4K),
        "q5_k" => (16, GGMLType::Q5K),
        "q6_k" => (18, GGMLType::Q6K),
        _ => return Err(format!("Unsupported voxcpm2.format: {format}")),
    };
    if !matches!(source.metadata("general.file_type"), Some(MetaValue::Uint32(t)) if *t == file_type)
    {
        return Err(format!(
            "VoxCPM2 {format} requires general.file_type={file_type}"
        ));
    }
    let expected = projection_storage(name, dims, projection);
    require_tensor_meta(source, name, dims, &[expected]).map(|_| ())
}

fn projection_storage(
    name: &str,
    dims: &[u64],
    projection: crate::core::tensor::GGMLType,
) -> crate::core::tensor::GGMLType {
    use crate::core::tensor::GGMLType;
    // GGUF stores the input dimension first. The converter keeps BF16 when
    // the input row cannot hold an integral number of quantization blocks.
    match dims {
        [input, _]
            if (name.contains(".self_attn.") || name.contains(".mlp."))
                && input.is_multiple_of(projection.type_traits().0 as u64) =>
        {
            projection
        }
        _ if projection == GGMLType::F32 => GGMLType::F32,
        _ => GGMLType::BF16,
    }
}

fn linear<'a>(
    source: &'a dyn TensorSource,
    name: &str,
    input: usize,
    output: usize,
    bias: bool,
) -> Result<Linear<'a>, String> {
    let weight = format!("{name}.weight");
    let bias = bias.then(|| format!("{name}.bias"));
    check_storage(source, &weight, &[input as u64, output as u64])?;
    if let Some(name) = &bias {
        check_storage(source, name, &[output as u64])?;
    }
    let linear = Linear::from_source(source, &weight, bias.as_deref(), input, output)
        .map_err(|error| format!("VoxCPM2 {name}: {error}"))?;
    if linear
        .bias()
        .is_some_and(|bias| bias.iter().any(|value| !value.is_finite()))
    {
        return Err(format!("Non-finite bias in VoxCPM2 {name}"));
    }
    Ok(linear.with_ordered_batches())
}

fn load_values(source: &dyn TensorSource, name: &str, dims: &[u64]) -> Result<Vec<f32>, String> {
    check_storage(source, name, dims)?;
    let values = load_float_values(source, name, dims)?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(format!("Non-finite VoxCPM2 tensor {name}"));
    }
    Ok(values)
}

fn project<'a>(
    layer: &Linear<'a>,
    exec: &mut Executor<'_, 'a>,
    input: &[f32],
    rows: usize,
) -> Result<Vec<f32>, String> {
    let exec = match exec {
        Executor::Linear(exec) => exec,
        #[cfg(feature = "vulkan")]
        Executor::Resident(run) => return run.project(layer, input, rows),
    };
    let [output] = Linear::forward_group([layer], exec, input, rows)?;
    Ok(output)
}

fn round_fsq_inplace(values: &mut [f32], scale: f32) {
    for value in values {
        *value = (*value * scale).round_ties_even() / scale;
    }
}

/// F32 phase reduction for flow embeddings, LongRoPE and the sway grid.
/// Use the split pi and sine polynomial from ops::rope::sleef_math with a
/// single-precision intermediate, like the upstream tensor sine and cosine.
/// Beyond the flow embedding range, let libm reduce large rotary angles.
fn sin_cos(angle: f32) -> (f32, f32) {
    if angle.abs() > 1000.0 {
        return angle.sin_cos();
    }
    let reduced_sin = |q: f32| {
        let x = q.mul_add(-3.141_479_5, angle);
        let x = q.mul_add(-0.000_113_159_42, x);
        let x = q.mul_add(-1.984_187_3e-9, x);
        let s = x * x;
        let u = 2.608_316e-6_f32.mul_add(s, -0.000_198_106_91);
        let u = u.mul_add(s, 0.008_333_079);
        let u = u.mul_add(s, -0.166_666_6);
        x + s * (x * u)
    };
    let phase = angle * std::f32::consts::FRAC_1_PI;
    let i = phase.round_ties_even();
    let j = (phase - 0.5).round_ties_even();
    let sin = reduced_sin(i);
    let cos = reduced_sin(j + 0.5);
    (
        if i as i32 & 1 == 0 { sin } else { -sin },
        if j as i32 & 1 == 0 { -cos } else { cos },
    )
}

/// The upstream F32 linspace computes each half from the nearer endpoint.
/// The time embedding later magnifies the phase error by a factor of 1000.
fn sway(index: usize, steps: usize) -> f32 {
    let step = 1.0 / steps as f32;
    let t = if index < steps.div_ceil(2) {
        (-step).mul_add(index as f32, 1.0)
    } else {
        step * (steps - index) as f32
    };
    let angle = std::f32::consts::FRAC_PI_2 * t;
    let (_, cos) = sin_cos(angle);
    t + (cos - 1.0 + t)
}

/// CFG-Zero* flattens [channel, frame]. Keep four partial sums per
/// frame, in that order, while the rest of the network stays time-major.
/// This avoids transposing the two predictions for every Euler step.
fn flow_dot(a: &[f32], b: &[f32]) -> f32 {
    use super::{CHANNELS, PATCH_SIZE};
    debug_assert_eq!(a.len(), b.len());
    let mut sums = [[0.0; PATCH_SIZE]; 4];
    for (frame, (a, b)) in a.chunks(CHANNELS).zip(b.chunks(CHANNELS)).enumerate() {
        for (channel, (&x, &y)) in a.iter().zip(b).enumerate() {
            sums[channel % 4][frame] += x * y;
        }
    }
    let mut dot = 0.;
    for frame in 0..PATCH_SIZE {
        dot += sums[0][frame] + sums[1][frame] + sums[2][frame] + sums[3][frame];
    }
    dot
}

/// Integrate the official sway-shifted Euler grid with CFG-Zero* on F32
/// latents. All patches use the same positions and previous-patch condition.
fn euler(
    noise: &[f32],
    steps: usize,
    cfg: f32,
    mut evaluate: impl FnMut(&[f32], f32) -> Result<[Vec<f32>; 2], String>,
) -> Result<Vec<f32>, String> {
    if !(1..=MAX_FLOW_STEPS).contains(&steps) || !cfg.is_finite() || cfg < 0.0 {
        return Err("Invalid VoxCPM2 flow steps or CFG scale".into());
    }
    let skip = ((steps + 1) / 25).max(1);
    let mut x = noise.to_vec();
    let mut time = sway(0, steps);
    for n in 0..steps {
        let dt = time - sway(n + 1, steps);
        if n >= skip {
            let [positive, negative] = evaluate(&x, time)?;
            debug_assert_eq!(positive.len(), x.len());
            debug_assert_eq!(negative.len(), x.len());
            let st = flow_dot(&positive, &negative) / (flow_dot(&negative, &negative) + 1.0e-8);
            for ((x, positive), negative) in x.iter_mut().zip(positive).zip(negative) {
                let scaled = negative * st;
                *x -= dt * (scaled + cfg * (positive - scaled));
            }
        }
        time -= dt;
    }
    if x.iter().any(|value| !value.is_finite()) {
        return Err("VoxCPM2 neural flow produced non-finite latents".into());
    }
    Ok(x)
}

#[cfg(test)]
mod tests;
