//! UniMerge keeps the Qwen3.5 architecture. Its two merges per size have
//! different vision weights even though the shapes and tokenizer match.
use crate::core::tensor::{require_tensor_meta, GGMLType, MetaValue, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::BPETokenizer;
use crate::models::qwen35::trunk::{weights::load_weight, HybridTrunk, Qwen35Config};
use crate::models::qwen35::vision::{VisionEncoder, VisionGrid, VisionScratchpad};
use crate::ops::generation_runtime::VideoInput;
use crate::ops::kernel::bf16::BF16Kernel;
use std::sync::Arc;

fn name(source: &dyn TensorSource) -> Option<&str> {
    source
        .metadata("general.name")
        .and_then(MetaValue::to_string_val)
}

fn width(source: &dyn TensorSource) -> Option<u64> {
    let (size, variant) = name(source)?
        .strip_prefix("UniMerge-Qwen3.5-")?
        .split_once('-')?;
    if !matches!(variant, "DomainMix-16in1" | "General-10in1") {
        return None;
    }
    match size {
        "2B" => Some(2048),
        "4B" => Some(2560),
        "9B" => Some(4096),
        _ => None,
    }
}

pub fn is_model(source: &dyn TensorSource) -> bool {
    width(source).is_some()
        && source
            .metadata("general.architecture")
            .and_then(MetaValue::to_string_val)
            == Some("qwen35")
}

pub(crate) fn load_trunk(source: &dyn TensorSource) -> Result<HybridTrunk<'_>, String> {
    let width = width(source).ok_or("unknown UniMerge checkpoint")?;
    let layers = if width == 2048 { 24 } else { 32 };
    for (key, value) in [
        ("qwen35.embedding_length", width),
        ("qwen35.block_count", layers + 1),
        ("qwen35.nextn_predict_layers", 1),
    ] {
        if source.metadata(key).and_then(MetaValue::to_u64) != Some(value) {
            return Err(format!("UniMerge decoder requires {key} = {value}"));
        }
    }
    // The shared loader permits a tied head and no MTP. These checkpoints fix both.
    let require = |key: &str, dims: &[u64]| {
        if source.tensor_info(key).is_none_or(|info| info.dims != dims) {
            return Err(format!(
                "UniMerge decoder requires {key} with shape {dims:?}"
            ));
        }
        Ok(())
    };
    if width == 4096 {
        require("output.weight", &[width, 248320])?;
    } else if source.tensor_info("output.weight").is_some() {
        return Err("UniMerge 2B and 4B tie output.weight to token_embd.weight".into());
    }
    let next = format!("blk.{layers}.nextn");
    require(&format!("{next}.eh_proj.weight"), &[2 * width, width])?;
    require(&format!("{next}.shared_head_norm.weight"), &[width])?;
    require("token_embd.weight", &[width, 248320])?;
    let config = Qwen35Config::from_source(source)?;
    HybridTrunk::load_trunk_with(source, config, false, |source, name| {
        let mut weight = load_weight(source, name)?;
        if weight.ggml_type == GGMLType::BF16 {
            // Preserve BF16 activation rounding but let the kernel dispatch the dot to SIMD.
            weight.kernel = Box::new(BF16Kernel::with_rounded_input(source.tensor_slice(name)?));
        }
        Some(weight)
    })
}

/// The default depends on the checkpoint and a custom template can override it.
pub(crate) fn prompt_starts_thinking(
    source: &dyn TensorSource,
    tokenizer: &BPETokenizer,
    ids: &[u32],
) -> bool {
    is_model(source)
        && tokenizer
            .decode(&ids[ids.len().saturating_sub(8)..], true)
            .trim_end()
            .ends_with("<think>")
}

pub fn validate_components(
    decoder: &dyn TensorSource,
    projector: &dyn TensorSource,
) -> Result<(), String> {
    let Some(expected) = width(decoder).or_else(|| width(projector)) else {
        return Ok(());
    };
    if name(decoder) != name(projector)
        || !is_model(decoder)
        || projector
            .metadata("general.architecture")
            .and_then(MetaValue::to_string_val)
            != Some("clip")
        || projector
            .metadata("clip.projector_type")
            .and_then(MetaValue::to_string_val)
            != Some("qwen3vl_merger")
        || decoder
            .metadata("qwen35.embedding_length")
            .and_then(MetaValue::to_u64)
            != Some(expected)
    {
        return Err(format!(
            "UniMerge needs a matching Qwen3.5 decoder and vision projector, got {} and {}",
            name(decoder).unwrap_or("<unnamed>"),
            name(projector).unwrap_or("<unnamed>")
        ));
    }
    let (visual, layers) = if expected == 4096 {
        (1152, 27)
    } else {
        (1024, 24)
    };
    for (key, value) in [
        ("clip.vision.projection_dim", expected),
        ("clip.vision.embedding_length", visual),
        ("clip.vision.block_count", layers),
        ("clip.vision.patch_size", 16),
        ("clip.vision.spatial_merge_size", 2),
    ] {
        if projector.metadata(key).and_then(MetaValue::to_u64) != Some(value) {
            return Err(format!("UniMerge projector requires {key} = {value}"));
        }
    }
    // The shared encoder takes its output width from the tensor itself.
    require_tensor_meta(
        projector,
        "mm.2.weight",
        &[4 * visual, expected],
        &[GGMLType::F32, GGMLType::F16, GGMLType::BF16, GGMLType::Q8_0],
    )?;
    Ok(())
}

pub(crate) fn validate_video(video: &VideoInput, limit: usize) -> Result<(), String> {
    let (w, h) = video
        .frames
        .first()
        .ok_or("empty video input")?
        .dimensions();
    if video.frames.len() < 2
        || video.timestamps.len() != video.frames.len().div_ceil(2)
        || w % 32 != 0
        || h % 32 != 0
        || video
            .frames
            .iter()
            .any(|frame| frame.dimensions() != (w, h))
    {
        return Err("expected equal 32-pixel grids and one timestamp per frame pair".into());
    }
    if video.timestamps.iter().any(|&t| !t.is_finite() || t < 0.0) || !video.timestamps.is_sorted()
    {
        return Err("expected finite, nonnegative video timestamps in order".into());
    }
    let rows = (w as usize / 32) * (h as usize / 32);
    if rows == 0 || rows.saturating_mul(video.timestamps.len()) > limit {
        return Err(format!("video must produce 1..={limit} vision tokens"));
    }
    Ok(())
}

/// Qwen3VLVideoProcessor has already sampled and resized the clip as a whole.
/// Applying the per-image pixel budget here would change the placeholder count.
pub(crate) fn encode_video(
    projector: &dyn TensorSource,
    video: &VideoInput,
    pool: &Arc<ComputePool>,
) -> Result<(Vec<VisionGrid>, Vec<f32>), String> {
    let mut encoder = VisionEncoder::from_source(projector, pool.clone())?;
    encoder.precompute();
    let mut scratch = VisionScratchpad::new(&encoder.config);
    let mut grids = Vec::new();
    let mut projected = Vec::new();
    let normalize = |frame: &image::RgbImage| {
        frame
            .as_raw()
            .iter()
            .map(|&v| (v as f32 / 255.0 - 0.5) / 0.5)
            .collect::<Vec<_>>()
    };
    for pair in video.frames.chunks(2) {
        let first = normalize(&pair[0]);
        let second = pair.get(1).map(normalize);
        grids.push(encoder.encode_pair(
            &first,
            second.as_deref().unwrap_or(&first),
            pair[0].width() as usize,
            pair[0].height() as usize,
            &mut scratch,
            pool,
        )?);
        projected.extend_from_slice(&scratch.projected);
    }
    Ok((grids, projected))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_budget_counts_the_odd_last_frame_once() {
        let mut video = VideoInput {
            frames: vec![image::RgbImage::new(64, 96); 3],
            timestamps: vec![0.125, 0.5],
        };
        validate_video(&video, 12).unwrap();
        assert!(validate_video(&video, 11).is_err());
        for t in [f64::NAN, f64::INFINITY, -0.5, 0.0] {
            video.timestamps[1] = t;
            assert!(validate_video(&video, 12).is_err());
        }
        video.timestamps[1] = 0.5;
        video.frames[1] = image::RgbImage::new(32, 96);
        assert!(validate_video(&video, 12).is_err());
        video.frames.remove(1);
        assert!(validate_video(&video, 12).is_err());
        video.frames.clear();
        assert!(validate_video(&video, 12).is_err());
    }
}
