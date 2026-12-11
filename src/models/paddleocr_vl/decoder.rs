use super::compute::{add_residual, executor, linear, project, projection, vector, Attention};
use super::{trace, HIDDEN};
use crate::compute::{linear::LinearExecutor, ComputePolicy};
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::ops::nn::{rms_norm_rows, AttentionSpec, Linear};
use crate::ops::rope::neox::rope_neox_apply_coefficients;
use crate::ops::silu_mul_inplace;
use std::sync::Arc;

#[cfg(feature = "vulkan")]
mod gpu;

pub(super) const VOCAB: usize = 103424;
const LOGITS_CHECKPOINT: &str = "paddleocr_vl.logits";
const WIDTH: usize = HIDDEN;
const DIM: usize = 128;
const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const Q_WIDTH: usize = HEADS * DIM;
const KV_WIDTH: usize = KV_HEADS * DIM;
const MLP: usize = 3072;
const LAYERS: usize = 18;
const EPS: f32 = 1e-5;
const ROPE_THETA: f32 = 500000.0;

struct Layer<'a> {
    attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    qkv: [Linear<'a>; 3],
    out: Linear<'a>,
    gate_up: [Linear<'a>; 2],
    down: Linear<'a>,
}

pub(super) struct Decoder<'a> {
    embedding: Linear<'a>,
    layers: Vec<Layer<'a>>,
    final_norm: Vec<f32>,
    head: Linear<'a>,
}

/// Owned by the model's request lock. GPU sessions borrow the slot so a
/// failed arena can be released before allocating a CPU cache for replay.
#[derive(Default)]
pub(super) struct DeviceCache {
    #[cfg(feature = "vulkan")]
    decoder: Option<Box<gpu::Decoder>>,
}

impl<'a> Decoder<'a> {
    pub fn load(source: &'a dyn TensorSource) -> Result<Self, String> {
        let mut layers = Vec::with_capacity(LAYERS);
        for index in 0..LAYERS {
            let name = format!("model.layers.{index}");
            let weight = |suffix, n_in, n_out| {
                linear(source, &format!("{name}.{suffix}"), n_in, n_out, false)
            };
            layers.push(Layer {
                attention_norm: vector(source, &format!("{name}.input_layernorm.weight"), WIDTH)?,
                ffn_norm: vector(
                    source,
                    &format!("{name}.post_attention_layernorm.weight"),
                    WIDTH,
                )?,
                qkv: [
                    weight("self_attn.q_proj", WIDTH, Q_WIDTH)?,
                    weight("self_attn.k_proj", WIDTH, KV_WIDTH)?,
                    weight("self_attn.v_proj", WIDTH, KV_WIDTH)?,
                ],
                out: weight("self_attn.o_proj", Q_WIDTH, WIDTH)?,
                gate_up: [
                    weight("mlp.gate_proj", WIDTH, MLP)?,
                    weight("mlp.up_proj", WIDTH, MLP)?,
                ],
                down: weight("mlp.down_proj", MLP, WIDTH)?,
            });
        }
        Ok(Self {
            embedding: linear(source, "model.embed_tokens", WIDTH, VOCAB, false)?,
            layers,
            final_norm: vector(source, "model.norm.weight", WIDTH)?,
            head: linear(source, "lm_head", WIDTH, VOCAB, false)?,
        })
    }

    pub fn embed(&self, ids: &[u32]) -> Result<Vec<f32>, String> {
        let mut hidden = vec![0.0; ids.len() * WIDTH];
        for (row, &id) in hidden.chunks_exact_mut(WIDTH).zip(ids) {
            self.embedding.embedding_lookup(id, row)?;
        }
        Ok(hidden)
    }

    pub fn session<'m>(
        &'m self,
        pool: &Arc<ComputePool>,
        attention_pool: &'m rayon::ThreadPool,
        policy: ComputePolicy,
        prefill: usize,
        total: usize,
        device_cache: &'m mut DeviceCache,
    ) -> Result<Session<'m, 'a>, String> {
        #[cfg(feature = "vulkan")]
        if let Some(context) = policy.context().map_err(|err| err.to_string())? {
            let started = std::env::var_os("RMI_COMPUTE_TRACE")
                .is_some()
                .then(std::time::Instant::now);
            let reused = device_cache
                .decoder
                .as_mut()
                .is_some_and(|decoder| decoder.reset_if_fits(total));
            if !reused {
                device_cache.decoder = None;
                match gpu::Decoder::new(self, context, policy, total.max(256)) {
                    Ok(decoder) => device_cache.decoder = Some(Box::new(decoder)),
                    Err(err) if policy == ComputePolicy::Auto => report_fallback(&err),
                    Err(err) => return Err(err),
                }
            }
            if device_cache.decoder.is_some() {
                if let Some(started) = started {
                    let decoder = device_cache.decoder.as_ref().unwrap();
                    let (capacity, layout) = decoder.cache_geometry();
                    eprintln!(
                        "paddleocr_vl.decoder setup reused={reused} capacity={capacity} kv_layout={layout} elapsed_us={}",
                        started.elapsed().as_micros()
                    );
                }
                return Ok(Session {
                    model: self,
                    backend: SessionBackend::Vulkan(&mut device_cache.decoder),
                    fallback: (policy == ComputePolicy::Auto).then(|| Replay {
                        pool: Arc::clone(pool),
                        attention_pool,
                        prefill,
                        total,
                        hidden: Vec::new(),
                        positions: Vec::new(),
                    }),
                });
            }
        }
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = device_cache;
            policy.check_build()?;
        }
        Ok(Session {
            model: self,
            backend: SessionBackend::Cpu(Box::new(self.cpu_session(
                pool,
                attention_pool,
                prefill,
                total,
            )?)),
            #[cfg(feature = "vulkan")]
            fallback: None,
        })
    }

    #[cfg(feature = "vulkan")]
    pub(super) fn validate_device(
        &self,
        context: &crate::vulkan::VulkanContext,
    ) -> Result<(), String> {
        gpu::Decoder::validate(self, context)
    }

    fn cpu_session<'m>(
        &'m self,
        pool: &Arc<ComputePool>,
        attention_pool: &'m rayon::ThreadPool,
        prefill: usize,
        total: usize,
    ) -> Result<CpuSession<'m, 'a>, String> {
        let mut bindings = Vec::with_capacity(LAYERS * 7);
        for layer in &self.layers {
            bindings.extend([
                &layer.qkv[0],
                &layer.qkv[1],
                &layer.qkv[2],
                &layer.out,
                &layer.gate_up[0],
                &layer.gate_up[1],
                &layer.down,
            ]);
        }
        let policy = ComputePolicy::Cpu;
        Ok(CpuSession {
            model: self,
            attention_pool,
            ctx: executor(&bindings, prefill, pool, policy)?,
            // The vocabulary projection runs only on the final row.
            head: executor(&[&self.head], 1, pool, policy)?,
            attention: Attention::new(policy, (prefill * Q_WIDTH, total * KV_WIDTH))?,
            cache: std::array::from_fn(|_| Cache::default()),
            freqs: rope_frequencies(),
        })
    }
}

#[cfg(feature = "vulkan")]
fn report_fallback(reason: &str) {
    eprintln!("compute requested=Auto scope=paddleocr_vl.decoder backend=Cpu reason={reason}");
}

enum SessionBackend<'m, 'w> {
    Cpu(Box<CpuSession<'m, 'w>>),
    #[cfg(feature = "vulkan")]
    Vulkan(&'m mut Option<Box<gpu::Decoder>>),
}

#[cfg(feature = "vulkan")]
struct Replay<'a> {
    pool: Arc<ComputePool>,
    attention_pool: &'a rayon::ThreadPool,
    prefill: usize,
    total: usize,
    hidden: Vec<f32>,
    positions: Vec<[usize; 3]>,
}

#[cfg(feature = "vulkan")]
impl Replay<'_> {
    fn append(&mut self, hidden: Vec<f32>, positions: &[[usize; 3]]) {
        if self.hidden.is_empty() {
            self.hidden = hidden;
        } else {
            self.hidden.extend(hidden);
        }
        self.positions.extend_from_slice(positions);
    }
}

pub(super) struct Session<'m, 'w> {
    model: &'m Decoder<'w>,
    backend: SessionBackend<'m, 'w>,
    #[cfg(feature = "vulkan")]
    fallback: Option<Replay<'m>>,
}

enum HeadReadback {
    Logits(Vec<f32>),
    #[cfg(feature = "vulkan")]
    Top1(u32),
}

impl Session<'_, '_> {
    pub fn forward(
        &mut self,
        hidden: Vec<f32>,
        positions: &[[usize; 3]],
    ) -> Result<Vec<f32>, String> {
        match self.forward_with_readback(hidden, positions, false)? {
            HeadReadback::Logits(logits) => Ok(logits),
            #[cfg(feature = "vulkan")]
            HeadReadback::Top1(_) => Err("PaddleOCR-VL decoder did not return logits".into()),
        }
    }

    pub fn step_top1(&mut self, id: u32, position: usize) -> Result<u32, String> {
        self.forward_top1(self.model.embed(&[id])?, &[[position; 3]])
    }

    pub fn forward_top1(
        &mut self,
        hidden: Vec<f32>,
        positions: &[[usize; 3]],
    ) -> Result<u32, String> {
        #[cfg(feature = "parity-trace")]
        let compact_top1 = !crate::parity_trace::enabled(LOGITS_CHECKPOINT);
        #[cfg(not(feature = "parity-trace"))]
        let compact_top1 = true;
        match self.forward_with_readback(hidden, positions, compact_top1)? {
            HeadReadback::Logits(logits) => Ok(crate::ops::argmax_f32(&logits) as u32),
            #[cfg(feature = "vulkan")]
            HeadReadback::Top1(id) => Ok(id),
        }
    }

    fn forward_with_readback(
        &mut self,
        hidden: Vec<f32>,
        positions: &[[usize; 3]],
        compact_top1: bool,
    ) -> Result<HeadReadback, String> {
        if positions.is_empty() || hidden.len() != positions.len() * WIDTH {
            return Err("PaddleOCR-VL decoder input shape mismatch".into());
        }
        let output = match &mut self.backend {
            SessionBackend::Cpu(cpu) => cpu.forward(hidden, positions).map(HeadReadback::Logits),
            #[cfg(feature = "vulkan")]
            SessionBackend::Vulkan(device) => match device
                .as_mut()
                .ok_or_else(|| "PaddleOCR-VL Vulkan decoder session failed".to_owned())?
                .forward(&hidden, positions, compact_top1)
            {
                Ok(output) => {
                    if let Some(replay) = &mut self.fallback {
                        replay.append(hidden, positions);
                    }
                    Ok(output)
                }
                Err(error) => {
                    **device = None;
                    let Some(mut replay) = self.fallback.take() else {
                        return Err(error);
                    };
                    // Rebuild from the accepted inputs. This also recovers from
                    // partial device writes without consuming any uncommitted KV.
                    report_fallback(&error);
                    replay.append(hidden, positions);
                    let mut cpu = self.model.cpu_session(
                        &replay.pool,
                        replay.attention_pool,
                        replay.prefill,
                        replay.total,
                    )?;
                    let logits = cpu.replay(&mut replay.hidden, &replay.positions)?;
                    self.backend = SessionBackend::Cpu(Box::new(cpu));
                    Ok(HeadReadback::Logits(logits))
                }
            },
        }?;
        match &output {
            HeadReadback::Logits(logits) if !compact_top1 => {
                trace(LOGITS_CHECKPOINT, None, &[VOCAB], logits);
            }
            _ => (),
        }
        Ok(output)
    }
}

#[derive(Default)]
struct Cache {
    k: Vec<f32>,
    v: Vec<f32>,
}

struct CpuSession<'m, 'w> {
    model: &'m Decoder<'w>,
    attention_pool: &'m rayon::ThreadPool,
    ctx: LinearExecutor<'m, 'w>,
    head: LinearExecutor<'m, 'w>,
    attention: Attention,
    cache: [Cache; LAYERS],
    freqs: [f32; DIM / 2],
}

impl CpuSession<'_, '_> {
    fn forward(
        &mut self,
        mut hidden: Vec<f32>,
        positions: &[[usize; 3]],
    ) -> Result<Vec<f32>, String> {
        self.forward_layers(&mut hidden, positions)?;
        self.logits(&hidden)
    }

    #[cfg(feature = "vulkan")]
    fn replay(&mut self, hidden: &mut [f32], positions: &[[usize; 3]]) -> Result<Vec<f32>, String> {
        for (block, pos) in hidden
            .chunks_mut(gpu::PREFILL_ROWS * WIDTH)
            .zip(positions.chunks(gpu::PREFILL_ROWS))
        {
            self.forward_layers(block, pos)?;
        }
        self.logits(hidden)
    }

    fn forward_layers(
        &mut self,
        hidden: &mut [f32],
        positions: &[[usize; 3]],
    ) -> Result<(), String> {
        let rows = positions.len();
        let rope: Vec<_> = positions
            .iter()
            .map(|pos| text_rope(*pos, &self.freqs))
            .collect();
        for (index, (layer, cache)) in self.model.layers.iter().zip(&mut self.cache).enumerate() {
            let input = rms_norm_rows(hidden, rows, &layer.attention_norm, EPS)?;
            let [mut q, mut k, v] = project(layer.qkv.each_ref(), &mut self.ctx, &input)?;
            for ((q, k), (cos, sin)) in q
                .chunks_exact_mut(Q_WIDTH)
                .zip(k.chunks_exact_mut(KV_WIDTH))
                .zip(&rope)
            {
                rope_neox_apply_coefficients(q, DIM, cos, sin);
                rope_neox_apply_coefficients(k, DIM, cos, sin);
            }
            cache.k.extend_from_slice(&k);
            cache.v.extend_from_slice(&v);
            let spec = AttentionSpec {
                query_tokens: rows,
                key_tokens: cache.k.len() / KV_WIDTH,
                query_heads: HEADS,
                key_value_heads: KV_HEADS,
                head_dim: DIM,
                causal: true,
                scale: (DIM as f32).sqrt().recip(),
            };
            let mixed =
                self.attention
                    .forward(self.attention_pool, &q, &cache.k, &cache.v, spec)?;
            let output = projection(&layer.out, &mut self.ctx, &mixed)?;
            add_residual(hidden, &output);
            let input = rms_norm_rows(hidden, rows, &layer.ffn_norm, EPS)?;
            let [gate, mut up] = project(layer.gate_up.each_ref(), &mut self.ctx, &input)?;
            silu_mul_inplace(&gate, &mut up);
            let output = projection(&layer.down, &mut self.ctx, &up)?;
            add_residual(hidden, &output);
            trace(
                "paddleocr_vl.decoder_layer",
                Some(index),
                &[rows, WIDTH],
                hidden,
            );
        }
        Ok(())
    }

    fn logits(&mut self, hidden: &[f32]) -> Result<Vec<f32>, String> {
        let last = rms_norm_rows(
            &hidden[hidden.len() - WIDTH..],
            1,
            &self.model.final_norm,
            EPS,
        )?;
        let logits = projection(&self.model.head, &mut self.head, &last)?;
        if logits.iter().any(|v| !v.is_finite()) {
            return Err("Non-finite PaddleOCR-VL logits".into());
        }
        Ok(logits)
    }
}

fn rope_frequencies() -> [f32; DIM / 2] {
    std::array::from_fn(|i| ROPE_THETA.powf(-((2 * i) as f32) / DIM as f32))
}

fn text_rope(pos: [usize; 3], freqs: &[f32; DIM / 2]) -> ([f32; DIM / 2], [f32; DIM / 2]) {
    let mut sin = [0.0; DIM / 2];
    let mut cos = [0.0; DIM / 2];
    // Contiguous [16, 24, 24] across each half of the non-interleaved head.
    for (i, &freq) in freqs.iter().enumerate() {
        let axis = if i < 16 {
            0
        } else if i < 40 {
            1
        } else {
            2
        };
        (sin[i], cos[i]) = (pos[axis] as f32 * freq).sin_cos();
    }
    (cos, sin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoder_rope_sections_are_contiguous() {
        let (_, sin) = text_rope([0, 1, 2], &[1.0; DIM / 2]);
        assert_eq!(sin[..16], [0.0; 16]);
        assert!(sin[16..40].iter().all(|x| (x - 1.0_f32.sin()).abs() < 1e-7));
        assert!(sin[40..].iter().all(|x| (x - 2.0_f32.sin()).abs() < 1e-7));
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires Vulkan and RMI_PADDLEOCR_VL_MODEL pointing at the original directory"]
    fn resident_decoder_replays_after_partial_prefill_and_decode_failures() {
        const ROWS: usize = gpu::PREFILL_ROWS + 2;
        let root = std::path::PathBuf::from(std::env::var_os("RMI_PADDLEOCR_VL_MODEL").unwrap());
        let source =
            crate::format::safetensors::SafetensorSource::open(&[root.join("model.safetensors")])
                .unwrap();
        let model = Decoder::load(&source).unwrap();
        let pool = Arc::new(ComputePool::new(4));
        let attention = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let ids: Vec<_> = (0..ROWS).map(|i| 23 + i as u32 % 7).collect();
        let hidden = model.embed(&ids).unwrap();
        let positions: Vec<_> = (0..ROWS).map(|i| [i / 2, i % 9, i % 16]).collect();
        let ctx = ComputePolicy::Vulkan.context().unwrap().unwrap();
        let inject = |session: &mut Session<'_, '_>, row| {
            let SessionBackend::Vulkan(slot) = &mut session.backend else {
                panic!("expected a resident device session");
            };
            slot.as_mut().unwrap().fail_after_row(row);
        };
        let compare = |actual: &[f32], expected: &[f32]| {
            assert_eq!(
                crate::ops::argmax_f32(actual),
                crate::ops::argmax_f32(expected)
            );
            let error: f64 = actual
                .iter()
                .zip(expected)
                .map(|(&a, &b)| f64::from(a - b).powi(2))
                .sum();
            let norm: f64 = expected.iter().map(|&b| f64::from(b).powi(2)).sum();
            assert!((error / norm).sqrt() <= 0.003);
        };
        let step_logits = |session: &mut Session<'_, '_>, id, position| {
            session
                .forward(model.embed(&[id]).unwrap(), &[[position; 3]])
                .unwrap()
        };

        let mut cache = DeviceCache::default();
        let mut cpu = model
            .session(
                &pool,
                &attention,
                ComputePolicy::Cpu,
                ROWS,
                ROWS + 2,
                &mut cache,
            )
            .unwrap();
        let first = cpu.forward(hidden.clone(), &positions).unwrap();
        let second = step_logits(&mut cpu, 23, ROWS);
        let third = step_logits(&mut cpu, 24, ROWS + 1);
        let first_id = crate::ops::argmax_f32(&first) as u32;
        let second_id = crate::ops::argmax_f32(&second) as u32;
        let mut cache = DeviceCache::default();
        for policy in [ComputePolicy::Vulkan, ComputePolicy::Auto] {
            let mut tested = model
                .session(&pool, &attention, policy, ROWS, ROWS + 2, &mut cache)
                .unwrap();
            inject(&mut tested, gpu::PREFILL_ROWS);
            let before = ctx.submission_count();
            let result = tested.forward_top1(hidden.clone(), &positions);
            assert!(
                ctx.submission_count() >= before + 2,
                "failure must follow partial GPU work"
            );
            if policy == ComputePolicy::Vulkan {
                assert!(result.unwrap_err().contains("injected dense GPU failure"));
            } else {
                assert_eq!(result.unwrap(), first_id);
                compare(&step_logits(&mut tested, 23, ROWS), &second);
            }
        }
        let mut tested = model
            .session(
                &pool,
                &attention,
                ComputePolicy::Auto,
                ROWS,
                ROWS + 2,
                &mut cache,
            )
            .unwrap();
        compare(&tested.forward(hidden, &positions).unwrap(), &first);
        inject(&mut tested, 0);
        assert_eq!(tested.step_top1(23, ROWS).unwrap(), second_id);
        assert!(matches!(tested.backend, SessionBackend::Cpu(_)));
        compare(&step_logits(&mut tested, 24, ROWS + 1), &third);
    }
}
