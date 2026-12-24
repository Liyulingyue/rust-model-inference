//! Acoustic window and conversation decision heads from the duplex checkpoint.
use super::net::{Net, Result};
use crate::core::tensor::load_f32_tensor;
use crate::ops::{
    audio::transformer::{apply_gelu_erf, full_attention_into},
    rms_norm_inplace, softmax_inplace, vec_add_into,
};

pub(super) fn acoustic(
    net: Net<'_>,
    hidden: &[f32],
    playing: bool,
    since: usize,
) -> Result<[f32; 8]> {
    if hidden.len() != 48 * 2048 {
        return Err("Expected 48 acoustic features".into());
    }
    let mut context = Vec::with_capacity(3 * 256);
    let since = if playing {
        51
    } else if since <= 50 {
        since
    } else {
        0
    };
    for (name, index, rows) in [
        ("flag", usize::from(playing), 2),
        ("since", since, 52),
        ("since_bc", 0, 51),
    ] {
        context.extend(net.row(&format!("state_head.{name}.weight"), index, rows, 256)?);
    }
    #[cfg(feature = "vulkan")]
    if let Some(g) = net.device {
        return probabilities(g.borrow_mut().acoustic(net.s, hidden, &context)?);
    }
    let mut x = net.vec("state_head.cls", 256)?;
    let h = net.norm("state_head.inp.0", hidden, 2048, 1e-5)?;
    x.extend(net.linear("state_head.inp.1", &h, 2048, 256, true)?);
    vec_add_into(
        &load_f32_tensor(net.s, "state_head.pos", &[256, 49])?,
        &mut x,
    );
    for v in context.chunks_exact(256) {
        for row in x.as_chunks_mut::<256>().0 {
            vec_add_into(v, row);
        }
    }
    for layer in 0..2 {
        let p = format!("state_head.enc.layers.{layer}");
        let h = net.norm(&format!("{p}.norm1"), &x, 256, 1e-5)?;
        let qkv = net.named(
            &format!("{p}.self_attn.in_proj_weight"),
            Some(&format!("{p}.self_attn.in_proj_bias")),
            &h,
            256,
            768,
        )?;
        let [q, k, v] = std::array::from_fn(|i| {
            qkv.as_chunks::<768>()
                .0
                .iter()
                .flat_map(|r| r[i * 256..i * 256 + 256].iter().copied())
                .collect::<Vec<_>>()
        });
        let mut attn = Vec::new();
        full_attention_into(&q, &k, &v, 49, 4, 64, &mut Vec::new(), &mut attn)?;
        vec_add_into(
            &net.linear(&format!("{p}.self_attn.out_proj"), &attn, 256, 256, true)?,
            &mut x,
        );
        let h = net.norm(&format!("{p}.norm2"), &x, 256, 1e-5)?;
        let mut h = net.linear(&format!("{p}.linear1"), &h, 256, 1024, true)?;
        apply_gelu_erf(&mut h)?;
        vec_add_into(
            &net.linear(&format!("{p}.linear2"), &h, 1024, 256, true)?,
            &mut x,
        );
    }
    let h = net.norm("state_head.out.0", &x[..256], 256, 1e-5)?;
    let logits = net.linear("state_head.out.1", &h, 256, 8, true)?;
    probabilities(logits)
}
fn probabilities(mut logits: Vec<f32>) -> Result<[f32; 8]> {
    if logits.iter().any(|v| !v.is_finite()) {
        return Err("Non-finite acoustic scores".into());
    }
    softmax_inplace(&mut logits[..6]);
    for v in &mut logits[6..] {
        *v = 1. / (1. + (-*v).exp());
    }
    logits
        .try_into()
        .map_err(|_| "Invalid acoustic scores".into())
}

pub(super) fn normalize(rows: &mut [f32]) {
    for row in rows.as_chunks_mut::<2048>().0 {
        rms_norm_inplace(row, &[1.; 2048], 1e-6);
    }
}

// Positions are suffix, last audio and first audio, each at depths 8, 10 and 12.
pub(super) fn decision(
    net: Net<'_>,
    hidden: &[f32],
    state: &[f32; 8],
    playing: bool,
    silence: usize,
    since: usize,
) -> Result<[f32; 3]> {
    if hidden.len() != 9 * 2048 {
        return Err("Invalid conversation captures".into());
    }
    let mut inputs = Vec::with_capacity(154);
    for (i, h) in hidden[..6 * 2048].as_chunks::<2048>().0.iter().enumerate() {
        let first = &hidden[(6 + i % 3) * 2048..];
        let mut pair = h.to_vec();
        pair.extend(h.iter().zip(first).map(|(a, b)| a - b));
        normalize(&mut pair);
        inputs.extend(net.linear(&format!("decision.projections.{i}"), &pair, 4096, 24, true)?);
    }
    inputs.extend_from_slice(state);
    inputs.push((silence.min(80) as f32).ln_1p());
    inputs.push(since.min(50) as f32 / 50.);
    let mut h = net.linear("decision.mixer.0", &inputs, 154, 48, true)?;
    apply_gelu_erf(&mut h)?;
    let logits = net.linear("decision.mixer.2", &h, 48, 6, true)?;
    let i = usize::from(playing);
    let t = net.vec("decision.temperature", 2)?[i];
    let mut p = std::array::from_fn(|j| logits[3 * i + j] / t);
    if t <= 0. || !p.iter().all(|v| v.is_finite()) {
        return Err("Invalid duplex decision scores".into());
    }
    softmax_inplace(&mut p);
    Ok(p)
}
