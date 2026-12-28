use super::super::net::Stack;
use super::{Buf, Graph, Result, Source};

impl Graph {
    pub(in crate::models::edgeinstant) fn projection(
        &mut self,
        s: Source,
        key: &str,
        bias: Option<&str>,
        x: &[f32],
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>> {
        self.begin();
        let input = self.input(x)?;
        let b = if let Some(key) = bias {
            self.param(s, key, n)?
        } else {
            0
        };
        let y = self.project(s, key, &[k as u64, n as u64], input, k, n, b, n)?;
        self.finish("speech_projection", x.len() / k, y)
    }

    pub(in crate::models::edgeinstant) fn decoder(
        &mut self,
        s: Source,
        stack: Stack,
        position: usize,
        input: &[f32],
        phases: &[Vec<(f32, f32)>],
        heads: &[super::super::net::Head],
    ) -> Result<Vec<f32>> {
        let (root, width, dim, ff, eps, window) = stack.shape();
        let layers = stack.layers();
        self.begin();
        let rows = input.len() / width;
        let codec = stack == Stack::Codec;
        let x = self.input(input)?;
        let x = if codec {
            self.pre_conv(s, x, position == 0)?
        } else {
            x
        };
        let phase: Vec<_> = phases.iter().flatten().flat_map(|&(s, c)| [s, c]).collect();
        let angles = self.input(&phase)?;
        let qdim = 16 * dim;
        let kvdim = 1024;
        let slot = position % window;
        if slot + rows > window
            || (rows > 1 && position + rows > window)
            || phase.len() != rows * dim
        {
            return Err("Invalid causal group".into());
        }
        for i in 0..layers {
            let mark = self.cursor;
            let layer = format!("{root}.layers.{i}");
            let h = self.norm(s, &format!("{layer}.input_layernorm"), x, width, false, eps)?;
            let attn = format!("{layer}.self_attn");
            let mut proj =
                |key: &str, n| self.linear(s, &format!("{attn}.{key}_proj"), h, width, n, false);
            let mut q = proj("q", qdim)?;
            let mut k = proj("k", kvdim)?;
            let v = proj("v", kvdim)?;
            if !codec {
                q = self.norm(s, &format!("{attn}.q_norm"), q, dim, false, eps)?;
                k = self.norm(s, &format!("{attn}.k_norm"), k, dim, false, eps)?;
            }
            for (a, heads) in [(q, 16), (k, kvdim / dim)] {
                self.map(7, a.len / 2, a.at, angles.at, &[dim, heads]);
            }
            let mut append = |name: &str, y: Buf| -> Result<usize> {
                let cache =
                    self.persistent(&format!("{layer}.{name}"), window * kvdim, || Ok(None))?;
                self.copy(cache.slice(slot * kvdim, y.len), y);
                Ok(cache.at)
            };
            let keys = append("keys", k)?;
            let values = append("values", v)?;
            let a = self.alloc(q.len)?;
            self.record(
                4,
                None,
                &[
                    q.at,
                    keys,
                    values,
                    a.at,
                    dim,
                    16,
                    kvdim / dim,
                    qdim,
                    position,
                    window,
                ],
                [rows, 16, 1],
            );
            let out = self.linear(s, &format!("{attn}.o_proj"), a, qdim, width, false)?;
            let scale = if codec {
                self.param(s, &format!("{layer}.self_attn_layer_scale.scale"), width)?
            } else {
                0
            };
            self.residual(x, out, scale, width);
            self.cursor = mark;
            let h = self.norm(
                s,
                &format!("{layer}.post_attention_layernorm"),
                x,
                width,
                false,
                eps,
            )?;
            let gate = self.linear(s, &format!("{layer}.mlp.gate_proj"), h, width, ff, false)?;
            let up = self.linear(s, &format!("{layer}.mlp.up_proj"), h, width, ff, false)?;
            self.map(2, up.len, up.at, gate.at, &[]);
            let delta = self.linear(s, &format!("{layer}.mlp.down_proj"), up, ff, width, false)?;
            let scale = if codec {
                self.param(s, &format!("{layer}.mlp_layer_scale.scale"), width)?
            } else {
                0
            };
            self.residual(x, delta, scale, width);
            self.cursor = mark;
        }
        let out = self.norm(
            s,
            &format!("{root}.norm"),
            x.slice(x.len - width, width),
            width,
            false,
            eps,
        )?;
        if codec {
            let pcm = self.waveform(s, out, position == 0)?;
            return self.finish("codec_waveform", 1, pcm);
        }
        // Each group shares the same hidden row. One submission returns
        // all independent codebook logits before sampling on the host.
        let mut joined = out;
        for (key, n, bias) in heads {
            let logits = self.linear(s, key, out, width, *n, *bias)?;
            debug_assert_eq!(joined.at + joined.len, logits.at);
            joined.len += logits.len;
        }
        self.finish(root, rows, joined)
    }

    fn snake(
        &mut self,
        s: Source,
        name: &str,
        x: Buf,
        width: usize,
        in_place: bool,
    ) -> Result<Buf> {
        let a = self.param(s, &format!("{name}.alpha"), width)?;
        let b = self.param(s, &format!("{name}.beta"), width)?;
        let y = if in_place { x } else { self.alloc(x.len)? };
        self.map(8, y.len, y.at, x.at, &[a, b, width]);
        Ok(y)
    }

    // A newly leased utterance cannot inherit taps from a previous stream.
    fn history(&mut self, key: &str, x: Buf, n: usize, first: bool) -> Result<Buf> {
        let saved = self.persistent(&format!("tail.{key}"), n, || Ok(None))?;
        let data = self.alloc(n + x.len)?;
        if first {
            self.map(11, n, data.at, 0, &[])
        } else {
            self.copy(data.slice(0, n), saved)
        }
        self.copy(data.slice(n, x.len), x);
        self.copy(saved, data.slice(x.len, n));
        Ok(data)
    }

    fn conv(
        &mut self,
        s: Source,
        key: &str,
        x: Buf,
        shape: [usize; 4],
        first: bool,
    ) -> Result<Buf> {
        let [width, n, k, d] = shape;
        let history = self.history(key, x, (k - 1) * d * width, first)?;
        let expanded = if x.len == width && d == 1 {
            history
        } else {
            let v = self.alloc(x.len * k)?;
            self.map(9, v.len, v.at, history.at, &[width, k, d]);
            v
        };
        self.linear(s, &format!("{key}.conv"), expanded, k * width, n, true)
    }

    fn upsample(
        &mut self,
        s: Source,
        key: &str,
        x: Buf,
        width: usize,
        rate: usize,
        first: bool,
    ) -> Result<Buf> {
        let (input, k, n) = if rate == 2 {
            (x, width, width)
        } else {
            let history = self.history(key, x, width, first)?;
            let v = self.alloc(x.len * 2)?;
            self.map(9, v.len, v.at, history.at, &[width, 2, 1]);
            (v, 2 * width, width / 2)
        };
        let b = self.param(s, &format!("{key}.conv.bias"), n)?;
        self.project(
            s,
            &format!("{key}.conv.weight"),
            &[k as u64, (n * rate) as u64],
            input,
            k,
            n * rate,
            b,
            n,
        )
    }

    fn convnext(&mut self, s: Source, p: &str, x: Buf, first: bool) -> Result<()> {
        let mark = self.cursor;
        let name = format!("{p}.dwconv.conv.weight");
        let w = self.persistent(&name, 7 * 1024, || {
            crate::core::tensor::load_f32_tensor(s, &name, &[7, 1024]).map(Some)
        })?;
        let bias = self.param(s, &format!("{p}.dwconv.conv.bias"), 1024)?;
        let data = self.history(p, x, 6 * 1024, first)?;
        let v = self.alloc(x.len)?;
        self.map(10, x.len, v.at, data.at, &[w.at, bias, 1024]);
        let a = self.norm(s, &format!("{p}.norm"), v, 1024, true, 1e-6)?;
        let h = self.linear(s, &format!("{p}.pwconv1"), a, 1024, 4096, true)?;
        self.gelu(h, 4096)?;
        let y = self.linear(s, &format!("{p}.pwconv2"), h, 4096, 1024, true)?;
        let gain = self.param(s, &format!("{p}.gamma"), 1024)?;
        self.residual(x, y, gain, 1024);
        self.cursor = mark;
        Ok(())
    }

    fn pre_conv(&mut self, s: Source, v: Buf, first: bool) -> Result<Buf> {
        let mut proj = |part: &str, offset| {
            self.linear(
                s,
                &format!("codec.quantizer.rvq_{part}.output_proj"),
                v.slice(offset, 256),
                256,
                512,
                false,
            )
        };
        let z = proj("first", 0)?;
        let rest = proj("rest", 256)?;
        self.residual(z, rest, 0, 512);
        let pre = self.conv(s, "codec.pre_conv", z, [512, 1024, 3, 1], first)?;
        self.linear(s, "codec.pre_transformer.input_proj", pre, 1024, 512, true)
    }

    fn waveform(&mut self, s: Source, h: Buf, first: bool) -> Result<Buf> {
        let mut x = self.linear(s, "codec.pre_transformer.output_proj", h, 512, 1024, true)?;
        for i in 0..2 {
            x = self.upsample(s, &format!("codec.upsample.{i}.0"), x, 1024, 2, first)?;
            self.convnext(s, &format!("codec.upsample.{i}.1"), x, first)?;
        }
        x = self.conv(s, "codec.decoder.0", x, [1024, 1536, 7, 1], first)?;
        let mut width = 1536;
        for (i, rate) in [8, 5, 4, 3].into_iter().enumerate() {
            let p = format!("codec.decoder.{}.block", i + 1);
            self.snake(s, &format!("{p}.0"), x, width, true)?;
            x = self.upsample(s, &format!("{p}.1"), x, width, rate, first)?;
            width /= 2;
            let mark = self.cursor;
            for (j, d) in [1, 3, 9].into_iter().enumerate() {
                let b = format!("{p}.{}", j + 2);
                let a = self.snake(s, &format!("{b}.act1"), x, width, false)?;
                let y = self.conv(s, &format!("{b}.conv1"), a, [width, width, 7, d], first)?;
                self.snake(s, &format!("{b}.act2"), y, width, true)?;
                let y = self.linear(s, &format!("{b}.conv2.conv"), y, width, width, true)?;
                self.residual(x, y, 0, width);
                self.cursor = mark;
            }
        }
        self.snake(s, "codec.decoder.5", x, width, true)?;
        let pcm = self.conv(s, "codec.decoder.6", x, [width, 1, 7, 1], first)?;
        Ok(pcm)
    }
}
