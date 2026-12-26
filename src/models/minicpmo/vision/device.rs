//! The 27 SigLIP blocks and the resampler share a single submission and a tile-sized workspace.
use super::{load_float_values, TensorSource, D, SIDE, WIDTH};
use crate::models::minicpmo::device::{region, vk, Device, Post};
use crate::models::minicpmo::QUERIES;
use crate::vulkan::VulkanContext;

const FF: usize = 4304;
const LAYERS: usize = 27;

pub(super) fn tower(
    s: &dyn TensorSource,
    context: &'static VulkanContext,
    x: &[f32],
    w: usize,
) -> Result<Vec<f32>, String> {
    vk(crate::vulkan::ops::require_online_attention(context))?;
    let rows = x.len() / D;
    let n = x.len();
    // Q, K and V are dead before the wider FFN activation is written.
    let (q, k, v) = (2 * n, 3 * n, 4 * n);
    // The resampler reuses the tile storage after the last SigLIP block.
    let keys = rows * WIDTH;
    let output = QUERIES * WIDTH;
    let (rk, rv, rq, temp) = (keys, 2 * keys, 3 * keys, 3 * keys + output);
    let positions = temp + output;
    let mut g = Device::new(
        s,
        context,
        positions + keys,
        LAYERS * (9 * D + FF) + 2 * D + 10 * WIDTH + output,
        LAYERS * 6 + 6,
    )?;
    let mut layers = Vec::with_capacity(LAYERS);
    for i in 0..LAYERS {
        let p = format!("v.blk.{i}");
        layers.push((
            g.load_norm(s, &format!("{p}.ln1"), D)?,
            g.load(s, &format!("{p}.attn_q"), D, D, true)?,
            g.load(s, &format!("{p}.attn_k"), D, D, true)?,
            g.load(s, &format!("{p}.attn_v"), D, D, true)?,
            g.load(s, &format!("{p}.attn_out"), D, D, true)?,
            g.load_norm(s, &format!("{p}.ln2"), D)?,
            g.load(s, &format!("{p}.ffn_down"), D, FF, true)?,
            g.load(s, &format!("{p}.ffn_up"), FF, D, true)?,
        ));
    }
    let norm = g.load_norm(s, "v.post_ln", D)?;
    let kv = g.load(s, "resampler.kv", D, WIDTH, false)?;
    let query = g.load_param(s, "resampler.query", &[WIDTH as u64, QUERIES as u64])?;
    let ln_q = g.load_norm(s, "resampler.ln_q", WIDTH)?;
    let ln_kv = g.load_norm(s, "resampler.ln_kv", WIDTH)?;
    let ln_post = g.load_norm(s, "resampler.ln_post", WIDTH)?;
    let wq = g.load(s, "resampler.attn.q", WIDTH, WIDTH, true)?;
    let wk = g.load(s, "resampler.attn.k", WIDTH, WIDTH, true)?;
    let wv = g.load(s, "resampler.attn.v", WIDTH, WIDTH, true)?;
    let wo = g.load(s, "resampler.attn.out", WIDTH, WIDTH, true)?;
    let proj = g.load(s, "resampler.proj", WIDTH, WIDTH, false)?;
    let pos = load_float_values(
        s,
        "resampler.pos_embed_k",
        &[WIDTH as u64, (SIDE * SIDE) as u64],
    )?;
    for (row, line) in pos.chunks_exact(SIDE * WIDTH).take(rows / w).enumerate() {
        g.write(positions + row * w * WIDTH, &line[..w * WIDTH])?;
    }
    g.write(0, x)?;
    let cmd = g.begin()?;
    for (ln1, wq, wk, wv, out, ln2, up, down) in &layers {
        g.norm(&cmd, ln1, 0, n, rows, 1e-6)?;
        for (matrix, dst) in [(wq, q), (wk, k), (wv, v)] {
            g.linear(&cmd, matrix, n, dst, rows, Post::Linear)?;
        }
        g.attend(&cmd, [q, k, v, n], [D, D / 16], rows, rows)?;
        g.linear(&cmd, out, n, 0, rows, Post::Residual(0))?;
        g.norm(&cmd, ln2, 0, n, rows, 1e-6)?;
        g.linear(&cmd, up, n, q, rows, Post::Gelu)?;
        g.linear(&cmd, down, q, 0, rows, Post::Residual(0))?;
    }
    g.norm(&cmd, &norm, 0, n, rows, 1e-6)?;
    g.linear(&cmd, &kv, n, rk, rows, Post::Linear)?;
    g.norm(&cmd, &ln_kv, rk, 0, rows, 1e-6)?;
    g.linear(&cmd, &wv, 0, rv, rows, Post::Linear)?;
    // Only keys get two-dimensional position embeddings.
    vk(g.ops
        .record_add_rows(&cmd, region(0, keys), region(positions, keys), WIDTH, rows))?;
    g.linear(&cmd, &wk, 0, rk, rows, Post::Linear)?;
    g.norm(&cmd, &ln_q, query, temp, QUERIES, 1e-6)?;
    g.linear(&cmd, &wq, temp, rq, QUERIES, Post::Linear)?;
    g.attend(&cmd, [rq, rk, rv, temp], [WIDTH, 128], QUERIES, rows)?;
    g.linear(&cmd, &wo, temp, rq, QUERIES, Post::Linear)?;
    g.norm(&cmd, &ln_post, rq, temp, QUERIES, 1e-6)?;
    g.linear(&cmd, &proj, temp, rq, QUERIES, Post::Linear)?;
    g.finish(cmd, "minicpmo_vision", rows, rq, output)
}
