//! Step-Audio2 upsampling conformer and streaming classifier-free flow matching.
//! Activations are time-major. One state is kept per time step, block and CFG branch.
use super::*;
use crate::models::sophon_realtime::flow::cosine_euler;
use crate::ops::nn::layer_norm_rows;
use crate::ops::{
    dot_f32, gelu_inplace, silu_inplace, softmax_inplace, vec_add_into, vec_scaled_add_inplace,
};

#[cfg(feature = "vulkan")]
mod conformer;
#[cfg(feature = "vulkan")]
mod device;

// At most ten seconds of reference (50 Hz), retained history and a final chunk.
#[cfg(feature = "vulkan")]
const MAX_PROMPT_FRAMES: usize = 10 * 50;
#[cfg(feature = "vulkan")]
const MAX_FRAMES: usize = MAX_PROMPT_FRAMES + HISTORY + 2 * (CHUNK + LOOKAHEAD - 1);

const D: usize = 512;
const HEAD: usize = 64;
const DEPTH: usize = 16;
const CACHE_FRAMES: usize = 302;

pub(super) fn check_prompt(s: &dyn TensorSource, version: Version) -> Result<()> {
    match version {
        Version::V45 => {
            for (name, n) in [
                ("version", 2),
                ("n_timesteps", STEPS),
                ("pre_lookahead", LOOKAHEAD),
                ("chunk_main", CHUNK),
                ("chunk_total", CHUNK + LOOKAHEAD),
                ("up_rate", 2),
            ] {
                if s.metadata(&format!("mtmd.prompt_cache.{name}"))
                    .and_then(|v| v.to_u64())
                    != Some(n as u64)
                {
                    return Err(format!("Unsupported MiniCPM-o prompt cache {name}"));
                }
            }
            for (key, shape) in [
                ("spk_cb", &[192][..]),
                ("conformer_cnn_cache", &[512, 6]),
                ("conformer_att_cache", &[128, 302, 8, 10]),
                ("estimator_cnn_cache", &[1024, 2, 80, 2]),
                ("estimator_att_cache", &[128, 302, 640, 2]),
            ] {
                check_shape(s, &format!("prompt_cache.{key}"), shape, GGMLType::F32)?;
            }
        }
        Version::V55 => {
            check_arch(s, "t2w_prompt_cache")?;
            if s.metadata("mtmd.prompt_cache.version").is_some() {
                return Err("MiniCPM-o 5.5 requires its t2w_prompt_cache".into());
            }
            for (key, shape) in [
                ("spk_cb", &[192, 1][..]),
                ("conformer_cnn_cache", &[512, 6, 1]),
                ("conformer_att_cache", &[128, 302, 8, 10]),
                ("estimator_cnn_cache", &[1024, 2, 80, 2]),
                ("estimator_att_cache", &[128, 302, 640, 2]),
            ] {
                check_shape(s, &format!("prompt_cache.{key}"), shape, GGMLType::F32)?;
            }
        }
    }
    Ok(())
}

#[derive(Clone, Default)]
struct Kv {
    k: Vec<f32>,
    v: Vec<f32>,
}

impl Kv {
    fn load(data: &[f32], rows: usize) -> Self {
        let mut k = Vec::with_capacity(rows * D);
        let mut v = Vec::with_capacity(rows * D);
        for t in 0..rows {
            for h in 0..8 {
                let at = (h * CACHE_FRAMES + t) * 128;
                k.extend_from_slice(&data[at..at + HEAD]);
                v.extend_from_slice(&data[at + HEAD..at + 128]);
            }
        }
        Self { k, v }
    }
    fn append(&mut self, k: &[f32], v: &[f32]) {
        self.k.extend_from_slice(k);
        self.v.extend_from_slice(v);
    }
    // The DiT prepends the current chunk. Order matters when the middle is evicted.
    fn prepend(&mut self, k: &[f32], v: &[f32]) {
        self.append(k, v);
        self.k.rotate_right(k.len());
        self.v.rotate_right(v.len());
    }

    fn trim(&mut self, keep: usize, limit: usize) {
        let rows = self.k.len() / D;
        if rows > limit {
            let drop = rows - limit;
            self.k.drain(keep * D..(keep + drop) * D);
            self.v.drain(keep * D..(keep + drop) * D);
        }
    }
}

#[derive(Clone)]
struct Block {
    kv: Kv,
    left: [Vec<f32>; 2],
}

#[derive(Clone)]
pub(super) struct Cache {
    speaker: Vec<f32>,
    lookback: Vec<f32>,
    upsample: Vec<f32>,
    conformer: Vec<Kv>,
    blocks: Vec<Block>,
    modulation: [Vec<Vec<f32>>; STEPS],
    prompt_rows: usize,
    version: Version,
    // Only immutable weights and scratch are shared between utterances.
    #[cfg(feature = "vulkan")]
    estimator: Arc<std::sync::Mutex<Option<device::Estimator>>>,
}

impl Cache {
    pub(super) fn empty(speaker: Vec<f32>, version: Version) -> Self {
        Self {
            speaker,
            lookback: vec![0.; 2 * D],
            upsample: vec![0.; 4 * D],
            conformer: vec![Kv::default(); 10],
            blocks: vec![
                Block {
                    kv: Kv::default(),
                    left: [vec![0.; 2 * D], vec![0.; 2 * D]]
                };
                STEPS * DEPTH * 2
            ],
            modulation: Default::default(),
            prompt_rows: 0,
            version,
            #[cfg(feature = "vulkan")]
            estimator: Default::default(),
        }
    }
    pub(super) fn freeze_prompt(&mut self) {
        self.prompt_rows = self.conformer[6].k.len() / D;
    }

    pub(super) fn prompt_rows(&self) -> usize {
        self.prompt_rows
    }

    pub(super) fn from_source(s: &dyn TensorSource, version: Version) -> Result<Self, String> {
        check_prompt(s, version)?;
        let values = |name: &str| -> Result<&[f32]> {
            let raw = s
                .tensor_slice(&format!("prompt_cache.{name}"))
                .ok_or("Missing prompt cache data")?;
            bytemuck::try_cast_slice(raw)
                .map_err(|_| "Unaligned MiniCPM-o prompt cache".to_string())
        };
        let mut state = Self::empty(values("spk_cb")?.to_vec(), version);
        let (look, up) = values("conformer_cnn_cache")?.split_at(2 * D);
        state.lookback.copy_from_slice(look);
        state.upsample.copy_from_slice(up);
        let stride = 8 * CACHE_FRAMES * 128;
        for (i, data) in values("conformer_att_cache")?
            .chunks_exact(stride)
            .enumerate()
        {
            state.conformer[i] = Kv::load(
                data,
                if i < 6 {
                    CACHE_FRAMES / 2
                } else {
                    CACHE_FRAMES
                },
            );
        }
        let att = values("estimator_att_cache")?;
        let cnn = values("estimator_cnn_cache")?;
        for branch in 0..2 {
            for i in 0..STEPS * DEPTH {
                let offset = branch * STEPS * DEPTH + i;
                let b = &mut state.blocks[2 * i + branch];
                b.kv = Kv::load(&att[offset * stride..], CACHE_FRAMES);
                for row in 0..2 {
                    let at = (2 * offset + row) * 2 * D;
                    b.left[0][row * D..(row + 1) * D].copy_from_slice(&cnn[at..at + D]);
                    b.left[1][row * D..(row + 1) * D].copy_from_slice(&cnn[at + D..at + 2 * D]);
                }
            }
        }
        state.freeze_prompt();
        Ok(state)
    }

    fn bound(&mut self) {
        let limit = self.prompt_rows + HISTORY;
        match self.version {
            Version::V45 => {
                let half = limit / 2 * D;
                // Step-Audio packs two copies of the low-rate cache, crops the
                // packed timeline, then reads only its first half next chunk.
                for kv in &mut self.conformer[..6] {
                    if kv.k.len() > half {
                        if self.prompt_rows < HISTORY {
                            kv.k.extend_from_within(..);
                            kv.v.extend_from_within(..);
                            kv.trim(self.prompt_rows, limit);
                        }
                        kv.k.truncate(half);
                        kv.v.truncate(half);
                    }
                }
            }
            Version::V55 => {
                // O5 keeps the prompt and the last 50 token frames (100 mel frames).
                let keep = self.prompt_rows / 2;
                let token_limit = limit / 2;
                for kv in &mut self.conformer[..6] {
                    kv.trim(keep, token_limit);
                }
            }
        }
        for kv in &mut self.conformer[6..] {
            kv.trim(self.prompt_rows, limit);
        }
        for block in &mut self.blocks {
            block.kv.trim(self.prompt_rows, limit);
        }
    }
}

// Batch both guidance branches in one projection, keeping separate histories.
fn causal<const N: usize>(
    net: &Encoder<'_>,
    name: &str,
    x: &[f32],
    mut history: [&mut Vec<f32>; N],
) -> Result<Vec<f32>> {
    let kernel = history[0].len() / D + 1;
    let stride = x.len() / N;
    for (h, rows) in history.iter_mut().zip(x.chunks_exact(stride)) {
        h.extend_from_slice(rows);
    }
    let y = net.conv(
        name,
        &history.each_ref().map(|h| h.as_slice()),
        D,
        D,
        kernel,
    )?;
    for h in history {
        h.drain(..stride);
    }
    Ok(y)
}

fn positions(rows: usize) -> Vec<f32> {
    let mut out = vec![0.; (2 * rows - 1) * D];
    for j in 0..D / 2 {
        let f = (-(10000f32.ln() / D as f32) * (2 * j) as f32).exp();
        for (i, row) in out.chunks_exact_mut(D).enumerate() {
            let (s, c) = ((rows as f32 - 1. - i as f32) * f).sin_cos();
            row[j * 2] = s;
            row[j * 2 + 1] = c;
        }
    }
    out
}

fn relative_attention(q: &[f32], kv: &Kv, p: &[f32], u: &[f32], v: &[f32]) -> Vec<f32> {
    let rows = q.len() / D;
    let keys = kv.k.len() / D;
    let mut scores = vec![0.; keys];
    let mut out = vec![0.; q.len()];
    for (i, row) in out.chunks_exact_mut(D).enumerate() {
        for h in (0..D).step_by(HEAD) {
            let content: [f32; HEAD] = std::array::from_fn(|j| q[i * D + h + j] + u[h + j]);
            let location: [f32; HEAD] = std::array::from_fn(|j| q[i * D + h + j] + v[h + j]);
            for (j, score) in scores.iter_mut().enumerate() {
                let k = &kv.k[j * D + h..][..HEAD];
                let pos = &p[(rows - 1 - i + j) * D + h..][..HEAD];
                *score = (dot_f32(&content, k, HEAD) + dot_f32(&location, pos, HEAD)) * 0.125;
            }
            softmax_inplace(&mut scores);
            for (j, &scale) in scores.iter().enumerate() {
                vec_scaled_add_inplace(scale, &kv.v[j * D + h..][..HEAD], &mut row[h..h + HEAD]);
            }
        }
    }
    out
}

impl Encoder<'_> {
    fn flow_embed(&self, prefix: &str, x: &[f32]) -> Result<Vec<f32>> {
        let h = self.linear(&format!("{prefix}embed.out.0"), x, D, D)?;
        let mut y = self.norm(&format!("{prefix}embed.out.1"), &h, D, 1e-5)?;
        for v in &mut y {
            *v *= (D as f32).sqrt()
        }
        Ok(y)
    }

    fn conformer(
        &self,
        prefix: &str,
        x: &mut [f32],
        cache: &mut [Kv],
        cancel: &dyn Fn() -> bool,
    ) -> Result<()> {
        let position = positions((cache[0].k.len() + x.len()) / D);
        for (i, kv) in cache.iter_mut().enumerate() {
            check_cancel(cancel)?;
            let name = format!("{prefix}encoders.{i}");
            let a = self.norm(&format!("{name}.norm_mha"), x, D, 1e-12)?;
            let att = format!("{name}.self_attn");
            let [q, k, v] = self.qkv(&format!("{att}.linear_"), &a, D)?;
            kv.append(&k, &v);
            let p = self.project(&format!("{att}.linear_pos"), &position, D, D, false)?;
            let u = self.param(&format!("{att}.pos_bias_u"), &[64, 8])?;
            let v = self.param(&format!("{att}.pos_bias_v"), &[64, 8])?;
            let mixed = relative_attention(&q, kv, &p, &u, &v);
            vec_add_into(&self.linear(&format!("{att}.linear_out"), &mixed, D, D)?, x);
            let b = self.norm(&format!("{name}.norm_ff"), x, D, 1e-12)?;
            let mut y = self.linear(&format!("{name}.feed_forward.w_1"), &b, D, 2048)?;
            silu_inplace(&mut y);
            vec_add_into(
                &self.linear(&format!("{name}.feed_forward.w_2"), &y, 2048, D)?,
                x,
            );
        }
        Ok(())
    }
}

fn modulate(x: &[f32], params: &[f32]) -> Result<Vec<f32>> {
    let mut out = layer_norm_rows(x, x.len() / D, Some(&[1.; D]), None, 1e-6)?;
    for row in out.chunks_exact_mut(D) {
        for (i, y) in row.iter_mut().enumerate() {
            *y = *y * (1. + params[D + i]) + params[i];
        }
    }
    Ok(out)
}

fn residual(x: &mut [f32], update: &[f32], params: &[f32]) {
    for (row, y) in x.chunks_exact_mut(D).zip(update.chunks_exact(D)) {
        for i in 0..D {
            row[i] += params[2 * D + i] * y[i];
        }
    }
}

fn guidance(mut out: Vec<f32>) -> Vec<f32> {
    let n = out.len() / 2;
    let (guided, unconditional) = out.split_at_mut(n);
    for (a, b) in guided.iter_mut().zip(unconditional) {
        *a = 1.7 * *a - 0.7 * *b;
    }
    out.truncate(n);
    out
}

fn time_features(t: f32) -> [f32; 256] {
    let mut features = [0.; 256];
    for i in 0..128 {
        let freq = (-10000f32.ln() * i as f32 / 128.).exp();
        let (s, c) = (t * 1000. * freq).sin_cos();
        features[i] = c;
        features[i + 128] = s;
    }
    features
}

impl Encoder<'_> {
    fn timestep(&self, t: f32) -> Result<Vec<f32>> {
        let mut h = self.linear("estimator.t_embedder.mlp.0", &time_features(t), 256, D)?;
        silu_inplace(&mut h);
        let mut out = self.linear("estimator.t_embedder.mlp.2", &h, D, D)?;
        silu_inplace(&mut out);
        Ok(out)
    }

    fn dit(
        &self,
        input: &[f32],
        blocks: &mut [Block],
        time: f32,
        modulation: &mut Vec<Vec<f32>>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        // The same five Euler times recur in every chunk. AdaLN depends only on time.
        if modulation.is_empty() {
            let t = self.timestep(time)?;
            for i in 0..DEPTH {
                check_cancel(cancel)?;
                let name = format!("estimator.blocks.{i}.adaLN_modulation.1");
                modulation.push(self.linear(&name, &t, D, D * 9)?);
            }
            modulation.push(self.linear(
                "estimator.final_layer.adaLN_modulation.1",
                &t,
                D,
                2 * D,
            )?);
        }
        let mut x = self.linear("estimator.in_proj", input, 320, D)?;
        let branch_len = x.len() / 2;
        for (i, pair) in blocks.chunks_exact_mut(2).enumerate() {
            check_cancel(cancel)?;
            let name = format!("estimator.blocks.{i}");
            let params = &modulation[i];
            let a = modulate(&x, params)?;
            let [q, k, v] = self.qkv(&format!("{name}.attn.to_"), &a, D)?;
            let q = self.norm(&format!("{name}.attn.q_norm"), &q, HEAD, 1e-5)?;
            let k = self.norm(&format!("{name}.attn.k_norm"), &k, HEAD, 1e-5)?;
            let mut attention = Vec::with_capacity(x.len());
            for (branch, b) in pair.iter_mut().enumerate() {
                let span = branch * branch_len..(branch + 1) * branch_len;
                b.kv.prepend(&k[span.clone()], &v[span.clone()]);
                attention.extend(super::super::vision::attend(
                    self.pool, &q[span], &b.kv.k, &b.kv.v, D, 8,
                )?);
            }
            residual(
                &mut x,
                &self.linear(&format!("{name}.attn.proj"), &attention, D, D)?,
                params,
            );
            let conv = &params[6 * D..];
            let mut y = modulate(&x, conv)?;
            for (index, layer) in [1, 6].into_iter().enumerate() {
                let (guided, uncond) = pair.split_at_mut(1);
                y = causal(
                    self,
                    &format!("{name}.conv.block.{layer}"),
                    &y,
                    [&mut guided[0].left[index], &mut uncond[0].left[index]],
                )?;
                if index == 0 {
                    y = self.norm(&format!("{name}.conv.block.3"), &y, D, 1e-5)?;
                    for v in &mut y {
                        *v *= v.exp().ln_1p().tanh()
                    }
                }
            }
            residual(&mut x, &y, conv);
            let ff = &params[3 * D..];
            let mut h = self.linear(&format!("{name}.mlp.fc1"), &modulate(&x, ff)?, D, 2048)?;
            gelu_inplace(&mut h);
            residual(
                &mut x,
                &self.linear(&format!("{name}.mlp.fc2"), &h, 2048, D)?,
                ff,
            );
        }
        self.linear(
            "estimator.final_layer.linear",
            &modulate(&x, &modulation[DEPTH])?,
            D,
            MEL,
        )
    }
}

impl Speech {
    // Build the reusable workspace while the listener consumes the first units.
    #[cfg(feature = "vulkan")]
    pub(crate) fn prepare_voice(
        &self,
        reference: Option<&[f32]>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Option<Voice>> {
        if crate::compute::ComputePolicy::legacy()
            .context()
            .map_err(|e| e.to_string())?
            .is_none()
        {
            return Ok(None);
        }
        let voice = self.voice(reference, cancel)?;
        drop(device::acquire(&voice.cache.estimator, self)?);
        Ok(Some(voice))
    }

    fn encode_codes(
        &self,
        cache: &mut Cache,
        codes: &[u32],
        last: bool,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        let net = self.net(&self.encoder);
        let input =
            Linear::from_source(self.extra.as_ref(), "input_embedding.weight", None, D, 6561)?;
        let mut emb = vec![0.; codes.len() * D];
        for (&id, row) in codes.iter().zip(emb.chunks_exact_mut(D)) {
            input.embedding_lookup(id, row)?;
        }
        #[cfg(feature = "vulkan")]
        {
            let shared = cache.estimator.clone();
            let guard = device::acquire(&shared, self)?;
            if let Some(mut slot) = guard {
                if let Some(gpu) = slot.as_ref() {
                    match gpu.encoder.run(cache, &emb, last, cancel) {
                        Ok(mu) => return Ok(mu),
                        Err(e)
                            if crate::compute::ComputePolicy::legacy()
                                == crate::compute::ComputePolicy::Auto
                                && !cancel() =>
                        {
                            *slot = None;
                            eprintln!("[GPU] MiniCPM-o encoder retrying with host KV: {e}");
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
        }
        let mut x = net.flow_embed("", &emb)?;
        if last {
            x.resize(x.len() + LOOKAHEAD * D, 0.);
        }
        let mut y = net.conv("pre_lookahead_layer.conv1", &[&x], D, D, 4)?;
        x.truncate(y.len());
        for v in &mut y {
            *v = v.max(0.01 * *v)
        }
        let update = causal(&net, "pre_lookahead_layer.conv2", &y, [&mut cache.lookback])?;
        vec_add_into(&update, &mut x);
        net.conformer("", &mut x, &mut cache.conformer[..6], cancel)?;
        let mut up = Vec::with_capacity(x.len() * 2);
        for row in x.chunks_exact(D) {
            up.extend_from_slice(row);
            up.extend_from_slice(row);
        }
        let up = causal(&net, "up_layer.conv", &up, [&mut cache.upsample])?;
        let mut h = net.flow_embed("up_", &up)?;
        net.conformer("up_", &mut h, &mut cache.conformer[6..], cancel)?;
        let output = net.norm("after_norm", &h, D, 1e-5)?;
        self.net(&self.extra)
            .linear("encoder_proj", &output, D, MEL)
    }

    pub(super) fn flow_chunk(
        &self,
        cache: &mut Cache,
        codes: &[u32],
        last: bool,
        condition: Option<&[f32]>,
        noise: &[f32],
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        let mu = self.encode_codes(cache, codes, last, cancel)?;
        self.integrate(cache, &mu, condition, noise, cancel)
    }

    fn integrate(
        &self,
        cache: &mut Cache,
        mu: &[f32],
        condition: Option<&[f32]>,
        noise: &[f32],
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        // Step-Audio indexes its noise by retained DiT time, including after eviction.
        let offset = (cache.blocks[0].kv.k.len() / D - cache.prompt_rows) * MEL;
        let initial = noise
            .get(offset..offset + mu.len())
            .ok_or("Insufficient flow noise")?;
        let mut speaker = cache.speaker.clone();
        let norm = dot_f32(&speaker, &speaker, speaker.len()).sqrt().max(1e-12);
        for v in &mut speaker {
            *v /= norm
        }
        let speaker = self
            .net(&self.extra)
            .linear("spk_embed_affine_layer", &speaker, 192, MEL)?;
        let net = self.net(&self.flow);
        let silence = vec![0.; mu.len()];
        let condition = condition.unwrap_or(&silence);
        if mu.len() != condition.len() {
            return Err("Mismatched flow condition length".into());
        }
        #[cfg(feature = "vulkan")]
        let mut estimator = device::acquire(&cache.estimator, self)?;
        let mut steps = cache
            .blocks
            .chunks_exact_mut(DEPTH * 2)
            .zip(&mut cache.modulation)
            .enumerate();
        let mel = cosine_euler(initial, STEPS, |x, time| {
            let mut input = Vec::with_capacity(8 * x.len());
            for ((row, feat), cond) in x
                .chunks_exact(MEL)
                .zip(mu.chunks_exact(MEL))
                .zip(condition.chunks_exact(MEL))
            {
                input.extend_from_slice(row);
                input.extend_from_slice(feat);
                input.extend_from_slice(&speaker);
                input.extend_from_slice(cond);
            }
            for row in x.chunks_exact(MEL) {
                input.extend_from_slice(row);
                input.resize(input.len() + 3 * MEL, 0.);
            }
            let (_step, (blocks, modulation)) = steps.next().ok_or("Missing flow step")?;
            #[cfg(feature = "vulkan")]
            if let Some(gpu) = estimator
                .as_deref_mut()
                .and_then(Option::as_mut)
                .filter(|gpu| gpu.accepts(&input, blocks))
            {
                match gpu.run(&input, blocks, _step, time, cancel) {
                    Ok(out) => return Ok(guidance(out)),
                    Err(e)
                        if crate::compute::ComputePolicy::legacy()
                            == crate::compute::ComputePolicy::Auto
                            && !cancel() =>
                    {
                        if let Some(slot) = estimator.as_deref_mut() {
                            *slot = None;
                        }
                        eprintln!("[GPU] MiniCPM-o flow retrying with host KV: {e}");
                    }
                    Err(e) => return Err(e),
                }
            }
            Ok(guidance(net.dit(&input, blocks, time, modulation, cancel)?))
        })?;
        #[cfg(feature = "vulkan")]
        drop(estimator);
        if cache.prompt_rows > 0 {
            cache.bound();
        }
        Ok(mel)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::*;
    use super::*;
    #[test]
    fn streaming_cache_crops_after_packing_both_conformer_rates() {
        let mut state = Cache::empty(vec![0.; 192], Version::V45);
        state.prompt_rows = 6;
        for (kv, rows) in state
            .conformer
            .iter_mut()
            .zip([68; 6].into_iter().chain([136; 4]))
        {
            kv.k = (0..rows)
                .flat_map(|i| std::iter::repeat_n(i as f32, D))
                .collect();
            kv.v = kv.k.clone();
        }
        let dit = &mut state.blocks[0].kv;
        dit.append(&vec![1.; 100 * D], &vec![2.; 100 * D]);
        dit.prepend(&vec![3.; 36 * D], &vec![4.; 36 * D]);
        state.bound();
        let packed = &state.conformer[0];
        assert_eq!(packed.k.len(), D * 53);
        assert_eq!(packed.k, packed.v);
        assert_eq!(packed.k[D * 5], 5.);
        assert_eq!(packed.k[D * 6], 36.);
        assert_eq!(packed.k[D * 52], 14.);
        let dit = &state.blocks[0].kv;
        assert_eq!(dit.k.len(), D * 106);
        assert_eq!((dit.k[0], dit.v[0]), (3., 4.));
        assert_eq!((dit.k[D * 6], dit.v[D * 6]), (1., 2.));
        let kv = &state.conformer[6];
        assert_eq!(kv.k.len(), D * 106);
        assert_eq!(kv.v, kv.k);
        assert_eq!(kv.k[D * 5], 5.);
        assert_eq!(kv.k[D * 6], 36.);
    }

    #[test]
    fn o5_cache_bound_keeps_the_prompt_and_recent_token_frames() {
        let mut cache = Cache::empty(vec![0.; 192], Version::V55);
        cache.prompt_rows = 302;
        let fill = |rows: usize, tag: f32| Kv {
            k: (0..rows * D).map(|i| tag + i as f32).collect(),
            v: vec![0.; rows * D],
        };
        cache.conformer[0] = fill(226, 1.0);
        cache.conformer[6] = fill(450, 2.0);
        cache.blocks[0].kv = fill(450, 3.0);
        cache.bound();
        assert_eq!(cache.conformer[0].k.len() / D, 201);
        assert_eq!(cache.conformer[0].k[0], 1.0);
        assert_eq!(
            cache.conformer[0].k[151 * D],
            1.0 + (226.0 - 50.0) * D as f32
        );
        assert_eq!(cache.conformer[6].k.len() / D, 402);
        assert_eq!(cache.conformer[6].k[0], 2.0);
        assert_eq!(cache.conformer[6].k[302 * D], 2.0 + 350.0 * D as f32);
        assert_eq!(cache.blocks[0].kv.k.len() / D, 402);
    }

    #[test]
    #[ignore = "requires MiniCPM-o speech GGUF and original Step-Audio2 fixtures"]
    fn flow_oracle() {
        let _scope = compute();
        let model = model();
        let mut cache =
            Cache::from_source(model.prompt.as_ref(), model.version().unwrap()).unwrap();
        let codes: Vec<_> = (0..28).map(|i| (i * 137 + 942) % 6561).collect();
        let mu = model
            .encode_codes(&mut cache, &codes, false, &|| false)
            .unwrap();
        compare("mu", &mu, 0.05);
        let initial = fixture("flow_noise");
        let start = std::time::Instant::now();
        let mel = model
            .integrate(&mut cache, &mu, None, &initial, &|| false)
            .unwrap();
        eprintln!("flow seconds {}", start.elapsed().as_secs_f64());
        compare("mel", &mel, 0.05);
        let mut vocoder = vocoder::Vocoder::new(17);
        let mut pcm = vocoder
            .chunk(&model, &mel, false, &fixture("excitation_noise"), &|| false)
            .unwrap();
        for (index, start, n) in [(1, 25, 28), (2, 50, 28), (3, 75, 8)] {
            let codes: Vec<_> = (start..start + n).map(|i| (i * 137 + 942) % 6561).collect();
            let mu = model
                .encode_codes(&mut cache, &codes, index == 3, &|| false)
                .unwrap();
            if index == 3 {
                compare("mu3", &mu, 0.05);
            }
            let mel = model
                .integrate(&mut cache, &mu, None, &initial, &|| false)
                .unwrap();
            compare(&format!("mel{index}"), &mel, 0.05);
            if index == 2 {
                compare("trimmed_k", &cache.conformer[0].k, 0.05);
                compare("trimmed_dit_k", &cache.blocks[0].kv.k, 0.05);
            }
            pcm.extend(
                vocoder
                    .chunk(
                        &model,
                        &mel,
                        index == 3,
                        &fixture(&format!("excitation_noise{index}")),
                        &|| false,
                    )
                    .unwrap(),
            );
        }
        eprintln!("Joined flow and HiFT");
        compare("stream_pcm", &pcm, 0.1);
        assert_eq!(cache.conformer[0].k.len() / D, 201);
        assert_eq!(cache.blocks[0].kv.k.len() / D, 402);
    }

    #[test]
    #[ignore = "requires the reference frontend and Step-Audio2 clone fixtures"]
    fn cloned_prompt_oracle() {
        let _scope = compute();
        let model = model();
        let net = model.net(model.reference.as_ref().unwrap());
        let pcm = crate::ops::audio::frontend::decode_pcm16_wav(
            &std::fs::read(std::env::var_os("MINICPMO_WAV").unwrap()).unwrap(),
        )
        .unwrap();
        let (speaker, codes, mel) = net.reference_features(&pcm, &|| false).unwrap();
        let mut cache = Cache::empty(speaker, Version::V45);
        let mu = model
            .encode_codes(&mut cache, &codes, false, &|| false)
            .unwrap();
        model
            .integrate(
                &mut cache,
                &mu,
                Some(&mel),
                &fixture("clone_initial"),
                &|| false,
            )
            .unwrap();
        cache.freeze_prompt();
        let test: Vec<_> = (0..28).map(|i| (i * 137 + 942) % 6561).collect();
        let mu = model
            .encode_codes(&mut cache, &test, false, &|| false)
            .unwrap();
        let mel = model
            .integrate(&mut cache, &mu, None, &fixture("clone_next_noise"), &|| {
                false
            })
            .unwrap();
        compare("clone_mel", &mel, 0.05);
    }
}
