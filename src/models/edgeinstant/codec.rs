//! 12.5 Hz split RVQ decoder. The state belongs to one utterance.
use super::net::{Decoder, Net, Result, Stack};
use crate::ops::{audio::transformer::apply_gelu_erf, dot_f32, vec_add_into};
use std::collections::HashMap;

pub(super) struct Codec {
    tails: HashMap<String, Vec<f32>>,
    decoder: Decoder,
}

fn snake(net: Net<'_>, key: &str, x: &mut [f32], width: usize) -> Result<()> {
    let mut a = net.vec(&format!("{key}.alpha"), width)?;
    let mut b = net.vec(&format!("{key}.beta"), width)?;
    for v in &mut a {
        *v = v.exp();
    }
    for v in &mut b {
        *v = 1. / (v.exp() + 1e-9);
    }
    for row in x.chunks_exact_mut(width) {
        for ((z, alpha), beta) in row.iter_mut().zip(&a).zip(&b) {
            let v = (*z * alpha).sin();
            *z += beta * v * v;
        }
    }
    Ok(())
}

impl Codec {
    pub fn new() -> Self {
        Self {
            tails: HashMap::new(),
            decoder: Decoder::new(Stack::Codec),
        }
    }

    fn codebooks(net: Net<'_>, codes: &[usize; 16]) -> Result<Vec<f32>> {
        let mut y = Vec::with_capacity(512);
        for (part, ids) in [("first", &codes[..1]), ("rest", &codes[1..])] {
            let p = format!("codec.quantizer.rvq_{part}");
            let mut x = vec![0.; 256];
            for (i, &id) in ids.iter().enumerate() {
                let key = format!("{p}.vq.layers.{i}._codebook");
                let v = net.row(&format!("{key}.embedding_sum"), id, 2048, 256)?;
                let divisor = net.vec(&format!("{key}.cluster_usage"), 2048)?[id].max(1e-5);
                for (a, b) in x.iter_mut().zip(v) {
                    *a += b / divisor;
                }
            }
            y.extend(x);
        }
        Ok(y)
    }

    fn with_tail(&mut self, name: &str, x: &[f32], count: usize) -> Vec<f32> {
        let tail = self
            .tails
            .entry(name.to_owned())
            .or_insert_with(|| vec![0.; count]);
        let values = [tail.as_slice(), x].concat();
        tail.copy_from_slice(&values[x.len()..]);
        values
    }

    fn conv(&mut self, net: Net<'_>, name: &str, x: &[f32], shape: [usize; 4]) -> Result<Vec<f32>> {
        let [input, output, k, dilation] = shape;
        let history = (k - 1) * dilation * input;
        let data = self.with_tail(name, x, history);
        let n = x.len() / input;
        let expanded = if n == 1 && dilation == 1 {
            data
        } else {
            let mut packed = Vec::with_capacity(n * k * input);
            for t in 0..n {
                for j in 0..k {
                    let start = (t + j * dilation) * input;
                    packed.extend_from_slice(&data[start..start + input]);
                }
            }
            packed
        };
        net.linear(&format!("{name}.conv"), &expanded, input * k, output, true)
    }

    fn up(
        &mut self,
        net: Net<'_>,
        name: &str,
        x: &[f32],
        input: usize,
        rate: usize,
        overlap: bool,
    ) -> Result<Vec<f32>> {
        let (data, width, output) = if overlap {
            let history = self.with_tail(name, x, input);
            let mut pairs = Vec::with_capacity(x.len() * 2);
            for start in (0..x.len()).step_by(input) {
                pairs.extend_from_slice(&history[start..start + 2 * input]);
            }
            (pairs, 2 * input, input / 2)
        } else {
            (x.to_vec(), input, input)
        };
        let mut y = net.linear(&format!("{name}.conv"), &data, width, rate * output, false)?;
        let b = net.vec(&format!("{name}.conv.bias"), output)?;
        for row in y.chunks_exact_mut(output) {
            vec_add_into(&b, row);
        }
        Ok(y)
    }

    fn convnext(&mut self, net: Net<'_>, p: &str, x: &mut [f32]) -> Result<()> {
        const W: usize = 1024;
        let weight = crate::core::tensor::load_f32_tensor(
            net.s,
            &format!("{p}.dwconv.conv.weight"),
            &[7, W as u64],
        )?;
        let bias = net.vec(&format!("{p}.dwconv.conv.bias"), W)?;
        let data = self.with_tail(p, x, 6 * W);
        let mut v = vec![0.; x.len()];
        for (t, row) in v.as_chunks_mut::<W>().0.iter_mut().enumerate() {
            for (c, y) in row.iter_mut().enumerate() {
                let taps: [f32; 7] = std::array::from_fn(|j| data[(t + j) * W + c]);
                *y = bias[c] + dot_f32(&taps, &weight[c * 7..c * 7 + 7], 7);
            }
        }
        let a = net.norm(&format!("{p}.norm"), &v, W, 1e-6)?;
        let mut h = net.linear(&format!("{p}.pwconv1"), &a, W, 4 * W, true)?;
        apply_gelu_erf(&mut h)?;
        let y = net.linear(&format!("{p}.pwconv2"), &h, 4 * W, W, true)?;
        let gamma = net.vec(&format!("{p}.gamma"), W)?;
        for ((a, b), g) in x.iter_mut().zip(y).zip(gamma.iter().cycle()) {
            *a += b * g;
        }
        Ok(())
    }

    pub fn decode(&mut self, net: Net<'_>, codes: &[usize; 16]) -> Result<Vec<f32>> {
        let features = Self::codebooks(net, codes)?;
        #[cfg(feature = "vulkan")]
        if net.device.is_some() {
            // The GPU records both sides of the codec transformer together.
            return Self::finish(self.decoder.forward(net, features, &[])?);
        }
        let mut z = vec![0.; 512];
        for (part, x) in ["first", "rest"]
            .into_iter()
            .zip(features.chunks_exact(256))
        {
            let h = net.linear(
                &format!("codec.quantizer.rvq_{part}.output_proj"),
                x,
                256,
                512,
                false,
            )?;
            vec_add_into(&h, &mut z);
        }
        let pre = self.conv(net, "codec.pre_conv", &z, [512, 1024, 3, 1])?;
        let h = net.linear("codec.pre_transformer.input_proj", &pre, 1024, 512, true)?;
        let h = self.decoder.forward(net, h, &[])?;
        let mut x = net.linear("codec.pre_transformer.output_proj", &h, 512, 1024, true)?;
        for i in 0..2 {
            x = self.up(net, &format!("codec.upsample.{i}.0"), &x, 1024, 2, false)?;
            self.convnext(net, &format!("codec.upsample.{i}.1"), &mut x)?;
        }
        x = self.conv(net, "codec.decoder.0", &x, [1024, 1536, 7, 1])?;
        let mut width = 1536;
        for (i, rate) in [8, 5, 4, 3].into_iter().enumerate() {
            let p = format!("codec.decoder.{}.block", i + 1);
            snake(net, &format!("{p}.0"), &mut x, width)?;
            x = self.up(net, &format!("{p}.1"), &x, width, rate, true)?;
            width /= 2;
            for (j, dilation) in [1, 3, 9].into_iter().enumerate() {
                let b = format!("{p}.{}", j + 2);
                let mut a = x.clone();
                snake(net, &format!("{b}.act1"), &mut a, width)?;
                let mut h =
                    self.conv(net, &format!("{b}.conv1"), &a, [width, width, 7, dilation])?;
                snake(net, &format!("{b}.act2"), &mut h, width)?;
                let h = net.linear(&format!("{b}.conv2.conv"), &h, width, width, true)?;
                vec_add_into(&h, &mut x);
            }
        }
        snake(net, "codec.decoder.5", &mut x, width)?;
        Self::finish(self.conv(net, "codec.decoder.6", &x, [width, 1, 7, 1])?)
    }
    fn finish(mut pcm: Vec<f32>) -> Result<Vec<f32>> {
        if pcm.len() != 1920 || !pcm.iter().all(|v| v.is_finite()) {
            return Err("Invalid EdgeInstant audio frame".into());
        }
        for v in &mut pcm {
            *v = v.clamp(-1., 1.);
        }
        Ok(pcm)
    }
}
