//! Resident streaming operators. Immutable tensors and causal state grow
//! down from the end of the arena. Scratch grows up and is reused after
//! each residual block. All uploads precede command recording so a discrete
//! device can stage them without recursively locking the submission queue.
use super::net::Result;
use crate::{
    compute::{ComputePolicy, UsedBackend},
    core::tensor::{load_f32_tensor, GGMLType, TensorSource},
    vulkan::{
        ops::{ArenaRegion, GpuWeightFormat, OperatorBindings, Qwen3Ops, TokenCommands},
        qwen3::UploadedBuffers,
        VulkanError,
    },
};
use std::{collections::HashMap, sync::Mutex};

mod encoder;
mod speech;

type Source<'a> = &'a dyn TensorSource;

#[derive(Clone, Copy)]
struct Buf {
    at: usize,
    len: usize,
}
impl Buf {
    fn region(self) -> ArenaRegion {
        ArenaRegion {
            offset: self.at * 4,
            size: self.len * 4,
        }
    }
    fn slice(self, start: usize, len: usize) -> Self {
        assert!(start <= self.len && len <= self.len - start);
        Self {
            at: self.at + start,
            len,
        }
    }
}

struct Launch {
    shader: usize,
    weights: Option<OperatorBindings>,
    push: [u32; 12],
    grid: [u32; 3],
}

pub(super) struct Graph {
    ops: Qwen3Ops<'static>,
    uploads: UploadedBuffers,
    policy: ComputePolicy,
    matrices: HashMap<String, (usize, usize, OperatorBindings, bool)>,
    fixed: HashMap<String, Buf>,
    launches: Vec<Launch>,
    convolution_cache: std::collections::VecDeque<(Vec<f32>, Buf)>,
    cursor: usize,
    high_water: usize,
    top: usize,
    kernels: [usize; 7],
}

// A short-lived exclusive lease per invocation. Keep at most one idle graph
// of each kind. Never hold a mutex over sampling, playback or user callbacks.
#[derive(Default)]
pub(super) struct Cache(Mutex<Option<Graph>>);

pub(super) struct Lease<'a> {
    owner: &'a Cache,
    // Serialize the stateless tower to avoid re-uploading its 1.5 GiB
    // while the reply and microphone access the same projector.
    slot: Option<std::sync::MutexGuard<'a, Option<Graph>>>,
    pub graph: Option<std::cell::RefCell<Graph>>,
}
impl Drop for Lease<'_> {
    fn drop(&mut self) {
        if let Some(g) = self.graph.take() {
            if let Some(slot) = &mut self.slot {
                **slot = Some(g.into_inner());
            } else if let Ok(mut slot) = self.owner.0.lock() {
                *slot = Some(g.into_inner());
            }
        }
    }
}

impl Cache {
    pub fn acquire(&self, policy: ComputePolicy, speech: bool) -> Result<Lease<'_>> {
        let mut slot = None;
        let graph = if policy == ComputePolicy::Cpu {
            None
        } else {
            let mut guard = self.0.lock().map_err(|_| "Poisoned streaming cache")?;
            let idle = guard.take();
            if !speech {
                slot = Some(guard);
            } else {
                drop(guard);
            }
            match idle.map(Ok).unwrap_or_else(|| Graph::new(policy, speech)) {
                Ok(g) => Some(std::cell::RefCell::new(g)),
                Err(e) if policy == ComputePolicy::Auto => {
                    eprintln!("[GPU] Streaming operators unavailable: {e}. Using CPU.");
                    None
                }
                Err(e) => return Err(e),
            }
        };
        Ok(Lease {
            owner: self,
            graph,
            slot,
        })
    }
}
fn vk<T>(result: std::result::Result<T, VulkanError>) -> Result<T> {
    result.map_err(|e| format!("Vulkan streaming operator: {e}"))
}

impl Graph {
    pub(super) fn new(policy: ComputePolicy, speech: bool) -> Result<Self> {
        let context = policy
            .context()
            .map_err(|e| e.to_string())?
            .ok_or("No Vulkan device")?;
        // 12 x 1600 x 2 x 1024 talker KV + codec KV and dilated tails.
        let words = if speech { 56 << 20 } else { 12 << 20 };
        let mut ops = vk(Qwen3Ops::new_with_size(context, words * 4, 512))?;
        let mut kernels = [0; 7];
        for (index, code) in [
            &include_bytes!("../../../../shaders/bin/stream_map.spv")[..],
            include_bytes!("../../../../shaders/bin/stream_linear.spv"),
            include_bytes!("../../../../shaders/bin/stream_vector.spv"),
            include_bytes!("../../../../shaders/bin/stream_norm.spv"),
            include_bytes!("../../../../shaders/bin/stream_attention.spv"),
            include_bytes!("../../../../shaders/bin/bias_gelu.spv"),
            include_bytes!("../../../../shaders/bin/stream_filter.spv"),
        ]
        .into_iter()
        .enumerate()
        {
            kernels[index] = vk(ops.add_shader(code))?;
        }
        Ok(Self {
            ops,
            uploads: UploadedBuffers::new(context),
            policy,
            kernels,
            top: words,
            cursor: 4,
            high_water: 4,
            matrices: HashMap::new(),
            fixed: HashMap::new(),
            launches: Vec::new(),
            convolution_cache: Default::default(),
        })
    }

    fn begin(&mut self) {
        self.launches.clear();
        self.cursor = 4; // offset 0 denotes an absent scale/bias
        self.high_water = self.cursor;
    }
    fn alloc(&mut self, len: usize) -> Result<Buf> {
        if len == 0 || len > self.top - self.cursor {
            return Err("Streaming scratch space exhausted".into());
        }
        let at = self.cursor;
        self.cursor += len;
        self.high_water = self.high_water.max(self.cursor);
        Ok(Buf { at, len })
    }
    fn input(&mut self, values: &[f32]) -> Result<Buf> {
        let buf = self.alloc(values.len())?;
        vk(self.ops.write_f32(buf.region(), values))?;
        Ok(buf)
    }
    fn persistent(
        &mut self,
        key: &str,
        len: usize,
        init: impl FnOnce() -> Result<Option<Vec<f32>>>,
    ) -> Result<Buf> {
        if let Some(&b) = self.fixed.get(key) {
            if b.len != len {
                return Err(format!("Mismatched streaming shape for {key}"));
            }
            return Ok(b);
        }
        // An earlier launch can still write to rewound scratch. Its command
        // has not run when we upload this new parameter.
        if len == 0 || len > self.top - self.high_water {
            return Err(format!("Insufficient streaming state for {key}"));
        }
        let b = Buf {
            at: self.top - len,
            len,
        };
        if let Some(v) = init()? {
            if v.len() != len {
                return Err(format!("Invalid length for {key}"));
            }
            vk(self.ops.write_f32(b.region(), &v))?;
        }
        self.top = b.at;
        self.fixed.insert(key.into(), b);
        Ok(b)
    }
    fn param(&mut self, s: Source, key: &str, n: usize) -> Result<usize> {
        Ok(self
            .persistent(key, n, || load_f32_tensor(s, key, &[n as u64]).map(Some))?
            .at)
    }
    fn record(
        &mut self,
        kernel: usize,
        weights: Option<OperatorBindings>,
        words: &[usize],
        grid: [usize; 3],
    ) {
        // All shader offsets are in elements of the fixed-size arena.
        let mut push = [0; 12];
        for (d, &v) in push.iter_mut().zip(words) {
            *d = v as u32;
        }
        self.launches.push(Launch {
            shader: self.kernels[kernel],
            weights,
            push,
            grid: grid.map(|x| x as u32),
        });
    }
    fn map(&mut self, op: usize, n: usize, dst: usize, src: usize, args: &[usize]) {
        let mut words = [0; 10];
        words[..4].copy_from_slice(&[op, n, dst, src]);
        words[4..4 + args.len()].copy_from_slice(args);
        let groups = n.div_ceil(64);
        let y = groups.div_ceil(65535);
        self.record(0, None, &words, [groups.div_ceil(y), y, 1]);
    }
    fn copy(&mut self, to: Buf, from: Buf) {
        assert_eq!(to.len, from.len);
        self.map(0, to.len, to.at, from.at, &[]);
    }
    fn residual(&mut self, x: Buf, delta: Buf, gain: usize, width: usize) {
        assert_eq!(x.len, delta.len);
        self.map(1, x.len, x.at, delta.at, &[gain, width]);
    }
    fn gelu(&mut self, x: Buf, width: usize) -> Result<()> {
        let zero = self.persistent(&format!("zero.{width}"), width, || {
            Ok(Some(vec![0.; width]))
        })?;
        self.record(
            5,
            None,
            &[x.at, zero.at, width],
            [width.div_ceil(64), 1, x.len / width],
        );
        Ok(())
    }
    fn norm(
        &mut self,
        s: Source,
        name: &str,
        x: Buf,
        width: usize,
        bias: bool,
        eps: f32,
    ) -> Result<Buf> {
        let y = self.alloc(x.len)?;
        let scale = self.param(s, &format!("{name}.weight"), width)?;
        let b = if bias {
            self.param(s, &format!("{name}.bias"), width)?
        } else {
            0
        };
        self.record(
            3,
            None,
            &[x.at, y.at, width, scale, b, eps.to_bits() as usize],
            [x.len / width, 1, 1],
        );
        Ok(y)
    }
    fn matrix(
        &mut self,
        s: Source,
        key: &str,
        shape: &[u64],
        k: usize,
        n: usize,
        short: bool,
    ) -> Result<(OperatorBindings, bool)> {
        if let Some(&(input, output, binding, packed)) = self.matrices.get(key) {
            if (input, output) != (k, n) {
                return Err(format!("Inconsistent matrix {key}"));
            }
            return Ok((binding, packed));
        }
        super::tensor(s, key, shape, &[GGMLType::F32])?;
        let bytes = s
            .tensor_slice(key)
            .ok_or_else(|| format!("Missing {key}"))?;
        if bytes.len() != 4 * k * n {
            return Err(format!("Invalid device matrix {key}"));
        }
        // Voice matrices were expanded from BF16 in the F32 sidecar.
        // Repack only when *all* low bits are zero. Arbitrary F32 tensors
        // retain their storage and arithmetic, including future sidecars.
        let packed = short && k % 2 == 0 && bytes.chunks_exact(4).all(|v| v[0] == 0 && v[1] == 0);
        let (buffer, format) = if packed {
            let halves: Vec<[u8; 2]> = bytes.chunks_exact(4).map(|v| [v[2], v[3]]).collect();
            (
                vk(self.uploads.upload(bytemuck::cast_slice(&halves)))?,
                GpuWeightFormat::BF16,
            )
        } else {
            (vk(self.uploads.upload(bytes))?, GpuWeightFormat::F32)
        };
        let binding = vk(self.ops.bind_weight_buffers(&[buffer], &[format]))?;
        self.matrices.insert(key.into(), (k, n, binding, packed));
        Ok((binding, packed))
    }
    #[allow(clippy::too_many_arguments)]
    fn project(
        &mut self,
        s: Source,
        key: &str,
        shape: &[u64],
        x: Buf,
        k: usize,
        n: usize,
        bias: usize,
        period: usize,
    ) -> Result<Buf> {
        if x.len % k != 0 {
            return Err(format!("Invalid projection input {key}"));
        }
        let rows = x.len / k;
        let (binding, packed) = self.matrix(s, key, shape, k, n, rows <= 10 && k >= 256)?;
        let out = self.alloc(rows * n)?;
        let (kernel, grid) = if k == 9 && n == 480 {
            (6, [n.div_ceil(64), rows, 1])
        } else if !packed && rows >= 8 && k % 4 == 0 && n >= 4 {
            (1, [n.div_ceil(32), rows.div_ceil(32), 1])
        } else {
            (2, [n, rows, 1])
        };
        self.record(
            kernel,
            Some(binding),
            &[x.at, out.at, rows, k, n, bias, period, packed as usize],
            grid,
        );
        Ok(out)
    }
    fn linear(
        &mut self,
        s: Source,
        key: &str,
        x: Buf,
        k: usize,
        n: usize,
        bias: bool,
    ) -> Result<Buf> {
        let b = if bias {
            self.param(s, &format!("{key}.bias"), n)?
        } else {
            0
        };
        self.project(
            s,
            &format!("{key}.weight"),
            &[k as u64, n as u64],
            x,
            k,
            n,
            b,
            n,
        )
    }
    fn finish(&mut self, scope: &str, rows: usize, y: Buf) -> Result<Vec<f32>> {
        let commands = vk(TokenCommands::begin(self.uploads.context()))?;
        for call in &self.launches {
            vk(self.ops.record_custom(
                &commands,
                call.shader,
                call.weights,
                &call.push,
                call.grid,
            ))?;
        }
        let mut out = vec![0.; y.len];
        vk(self.ops.submit_read_f32(commands, y.region(), &mut out))?;
        self.policy.trace(scope, UsedBackend::Vulkan, rows);
        if out.iter().any(|v| !v.is_finite()) {
            return Err(format!("Non-finite {scope} result"));
        }
        Ok(out)
    }
}

// A single microphone submission can outlast a PCM frame. Give a whole
// frame (including the five dependent samples) one turn between microphone
// stages. Order waiters explicitly so neither stream can repeatedly barge in.
// This queue belongs to one Voice and never holds Vulkan's submission lock.
#[derive(Default)]
pub(super) struct Schedule {
    next: std::sync::atomic::AtomicUsize,
    serving: Mutex<usize>,
    ready: std::sync::Condvar,
}
pub(super) struct Permit<'a>(&'a Schedule);
impl Schedule {
    pub fn enter(&self) -> Permit<'_> {
        let ticket = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let turn = self.serving.lock().unwrap_or_else(|e| e.into_inner());
        drop(
            self.ready
                .wait_while(turn, |t| *t != ticket)
                .unwrap_or_else(|e| e.into_inner()),
        );
        Permit(self)
    }
}
impl Drop for Permit<'_> {
    fn drop(&mut self) {
        let mut turn = self.0.serving.lock().unwrap_or_else(|e| e.into_inner());
        *turn = turn.wrapping_add(1);
        self.0.ready.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;

    #[test]
    fn queued_listener_runs_before_the_next_pcm_frame() {
        let queue = Schedule::default();
        let pcm = queue.enter();
        std::thread::scope(|scope| {
            let listener = scope.spawn(|| {
                let _turn = queue.enter();
                assert_eq!(*queue.serving.lock().unwrap(), 1);
            });
            while queue.next.load(Ordering::Relaxed) != 2 {
                std::thread::yield_now();
            }
            drop(pcm);
            let _next_frame = queue.enter();
            assert_eq!(*queue.serving.lock().unwrap(), 2);
            listener.join().unwrap();
        });
    }
}
