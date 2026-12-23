use super::{Buf, Graph, Result, Source};
use crate::core::tensor::load_f32_tensor;

impl Graph {
    /// Both audio and the turn classifier use pre-norm bidirectional blocks.
    fn encoder_block(
        &mut self,
        s: Source,
        name: &str,
        x: Buf,
        width: usize,
        fused: bool,
    ) -> Result<()> {
        let mark = self.cursor;
        let rows = x.len / width;
        let norm = if fused {
            "norm1"
        } else {
            "self_attn_layer_norm"
        };
        let h = self.norm(s, &format!("{name}.{norm}"), x, width, true, 1e-5)?;
        let attn = format!("{name}.self_attn");
        let (q, k, v, stride) = if fused {
            let b = self.param(s, &format!("{attn}.in_proj_bias"), width * 3)?;
            let qkv = self.project(
                s,
                &format!("{attn}.in_proj_weight"),
                &[width as u64, (width * 3) as u64],
                h,
                width,
                width * 3,
                b,
                width * 3,
            )?;
            (qkv.at, qkv.at + width, qkv.at + width * 2, width * 3)
        } else {
            let mut proj =
                |key: &str| self.linear(s, &format!("{attn}.{key}_proj"), h, width, width, true);
            (proj("q")?.at, proj("k")?.at, proj("v")?.at, width)
        };
        let y = self.alloc(x.len)?;
        let heads = width / 64;
        self.record(
            4,
            None,
            &[q, k, v, y.at, 64, heads, heads, stride, 0, 0],
            [rows, heads, 1],
        );
        let delta = self.linear(s, &format!("{attn}.out_proj"), y, width, width, true)?;
        self.residual(x, delta, 0, width);
        self.cursor = mark;
        let (norm, up, down) = if fused {
            ("norm2", "linear1", "linear2")
        } else {
            ("final_layer_norm", "fc1", "fc2")
        };
        let h = self.norm(s, &format!("{name}.{norm}"), x, width, true, 1e-5)?;
        let y = self.linear(s, &format!("{name}.{up}"), h, width, width * 4, true)?;
        self.gelu(y, width * 4)?;
        let delta = self.linear(s, &format!("{name}.{down}"), y, width * 4, width, true)?;
        self.residual(x, delta, 0, width);
        self.cursor = mark;
        Ok(())
    }

    fn cnn(&mut self, s: Source, mel: Buf, mut w: usize, packed: Buf) -> Result<()> {
        let mark = self.cursor;
        let (mut h, mut c, mut x) = (128usize, 1usize, mel);
        for i in 1..=3 {
            let name = format!("audio_tower.conv2d{i}");
            let rows = w.div_ceil(2) * h.div_ceil(2);
            let b = self.param(s, &format!("{name}.bias"), 480)?;
            let cols = self.alloc(rows * c * 9)?;
            self.map(3, cols.len, cols.at, x.at, &[w, h, c]);
            x = self.project(
                s,
                &format!("{name}.weight"),
                &[3, 3, c as u64, 480],
                cols,
                c * 9,
                480,
                b,
                480,
            )?;
            self.gelu(x, 480)?;
            (w, h, c) = (w.div_ceil(2), h.div_ceil(2), 480);
        }
        self.map(4, packed.len, packed.at, x.at, &[h, w, c]);
        self.cursor = mark;
        Ok(())
    }

    pub(in crate::models::edgeinstant) fn audio(
        &mut self,
        s: Source,
        mel: &[f32],
        frames: usize,
        chunk: usize,
    ) -> Result<Vec<f32>> {
        let w = frames.min(chunk);
        let step = w.div_ceil(8);
        let mut result = Vec::new();
        // Convolutions have a 48 or 100 frame boundary. Attention spans
        // eight such chunks, including the short final chunk.
        for start in (0..frames).step_by(8 * w) {
            let len = (frames - start).min(8 * w);
            let rows = (len / w) * step + (len % w).div_ceil(8);
            self.begin();
            let packed = self.alloc(rows * 7680)?;
            let mut chunks = Vec::new();
            for offset in (0..len).step_by(w) {
                let count = (len - offset).min(w);
                let mut input = vec![0.; 128 * w];
                for (row, data) in input.chunks_mut(w).zip(mel.chunks_exact(frames)) {
                    row[..count].copy_from_slice(&data[start + offset..start + offset + count]);
                }
                let m = self.input(&input)?;
                chunks.push((
                    m,
                    input,
                    packed.slice(offset / w * step * 7680, count.div_ceil(8) * 7680),
                ));
            }
            // After three 160 ms ticks the CNN boundaries coincide. The
            // running peak and STFT edges can still differ, so compare the
            // entire post-normalization input. Never reuse attention rows.
            // Discard metadata on any failure before submission completes.
            let mut cache = std::mem::take(&mut self.convolution_cache);
            let mut hits = 0;
            for (m, input, out) in chunks {
                if chunk != 48 || w != 48 || out.len != 6 * 7680 {
                    self.cnn(s, m, w, out)?;
                    continue;
                }
                if let Some((_, cached)) = cache.iter().find(|(v, _)| *v == input) {
                    self.copy(out, *cached);
                    hits += 1;
                    continue;
                }
                self.cnn(s, m, w, out)?;
                let cached = if cache.len() == 32 {
                    cache.pop_front().unwrap().1
                } else {
                    self.persistent(&format!("cnn.{}", cache.len()), out.len, || Ok(None))?
                };
                self.copy(cached, out);
                cache.push_back((input, cached));
            }
            let x = self.linear(s, "audio_tower.conv_out", packed, 7680, 1024, false)?;
            let pos = self.persistent(&format!("position.{step}"), step * 1024, || {
                let mut v = vec![0.; step * 1024];
                for (t, row) in v.chunks_mut(1024).enumerate() {
                    for i in 0..512 {
                        let phase = t as f32 * (-10000f32.ln() * i as f32 / 511.).exp();
                        (row[i], row[512 + i]) = phase.sin_cos();
                    }
                }
                Ok(Some(v))
            })?;
            self.map(5, x.len, x.at, pos.at, &[pos.len]);
            for i in 0..24 {
                self.encoder_block(s, &format!("audio_tower.layers.{i}"), x, 1024, false)?;
            }
            let h = self.norm(s, "audio_tower.ln_post", x, 1024, true, 1e-5)?;
            let h = self.linear(s, "audio_tower.proj1", h, 1024, 1024, true)?;
            self.gelu(h, 1024)?;
            let h = self.linear(s, "audio_tower.proj2", h, 1024, 2048, true)?;
            let h = self.norm(s, "align.norm", h, 2048, true, 1e-5)?;
            let h = self.linear(s, "align.proj", h, 2048, 16384, true)?;
            self.gelu(h, 16384)?;
            let y = self.linear(s, "align.proj2", h, 16384, 2048, true)?;
            let scale = self.param(s, "align.out_scale", 1)?;
            self.map(6, y.len, y.at, scale, &[]);
            result.extend(self.finish("audio_tower", rows, y)?);
            self.convolution_cache = cache;
            if chunk == 48 && std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
                eprintln!("compute audio_convolution_hits={hits}");
            }
        }
        Ok(result)
    }

    pub(in crate::models::edgeinstant) fn acoustic(
        &mut self,
        s: Source,
        hidden: &[f32],
        context: &[f32],
    ) -> Result<Vec<f32>> {
        self.begin();
        let h = self.input(hidden)?;
        let ctx = self.input(context)?;
        let x = self.alloc(49 * 256)?;
        let cls = self.param(s, "state_head.cls", 256)?;
        self.map(0, 256, x.at, cls, &[]);
        let h = self.norm(s, "state_head.inp.0", h, 2048, true, 1e-5)?;
        let h = self.linear(s, "state_head.inp.1", h, 2048, 256, true)?;
        self.copy(x.slice(256, h.len), h);
        let pos = self.persistent("state_head.pos", x.len, || {
            load_f32_tensor(s, "state_head.pos", &[256, 49]).map(Some)
        })?;
        self.residual(x, pos, 0, 256);
        for i in 0..3 {
            self.map(5, x.len, x.at, ctx.at + i * 256, &[256]);
        }
        for i in 0..2 {
            self.encoder_block(s, &format!("state_head.enc.layers.{i}"), x, 256, true)?;
        }
        let h = self.norm(s, "state_head.out.0", x.slice(0, 256), 256, true, 1e-5)?;
        let y = self.linear(s, "state_head.out.1", h, 256, 8, true)?;
        self.finish("state_head", 49, y)
    }
}
