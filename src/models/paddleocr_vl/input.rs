use crate::models::gemma4::vision::resize_bicubic_pillow;
use image::{imageops, RgbImage};
use tokenizers::Tokenizer;

pub(super) const PATCH: usize = 14;
const RESIZE_FACTOR: usize = 2 * PATCH;
pub(super) const PATCH_VALUES: usize = 3 * PATCH * PATCH;
pub(super) const EOS: u32 = 2;
const BOS: u32 = 100273;
const IMAGE: u32 = 100295;
const START: u32 = 101305;
const END: u32 = 101306;
const VIDEO: u32 = 101307;
const BOS_TEXT: &str = "<|begin_of_sentence|>";
const IMAGE_TEXT: &str = "<|IMAGE_PLACEHOLDER|>";
const START_TEXT: &str = "<|IMAGE_START|>";
const END_TEXT: &str = "<|IMAGE_END|>";
const VIDEO_TEXT: &str = "<|video_pad|>";
const MIN_PIXELS: usize = 144 * RESIZE_FACTOR * RESIZE_FACTOR;
const MAX_SPOTTING_CELLS: usize = 2048;
#[cfg(feature = "vulkan")]
pub(super) const MIN_PATCH_ROWS: usize = MIN_PIXELS / (PATCH * PATCH);
#[cfg(feature = "vulkan")]
pub(super) const MAX_PATCH_ROWS: usize = 4 * MAX_SPOTTING_CELLS;
const MAX_INPUT_PIXELS: u64 = 16 * 1024 * 1024;
pub(crate) const MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;

/// Prompts from PaddleOCR-VL-1.8's element recognition recipe.
#[derive(Clone, Copy, Debug, Default, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Task {
    #[default]
    Ocr,
    Table,
    Formula,
    Chart,
    Seal,
    Spotting,
}

impl Task {
    pub fn prompt(self) -> &'static str {
        match self {
            Self::Ocr => "OCR:",
            Self::Table => "Table Recognition:",
            Self::Formula => "Formula Recognition:",
            Self::Chart => "Chart Recognition:",
            Self::Seal => "Seal Recognition:",
            Self::Spotting => "Spotting:",
        }
    }
}

pub fn decode_image(bytes: &[u8]) -> Result<RgbImage, String> {
    use std::io::Cursor;
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err("PaddleOCR-VL image exceeds 16 MiB".into());
    }
    let reader = || {
        image::ImageReader::new(Cursor::new(bytes))
            .with_guessed_format()
            .map_err(|e| format!("PaddleOCR-VL image format: {e}"))
    };
    let (width, height) = reader()?
        .into_dimensions()
        .map_err(|e| format!("PaddleOCR-VL image header: {e}"))?;
    check_dimensions(width, height)?;
    let mut reader = reader()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(width);
    limits.max_image_height = Some(height);
    limits.max_alloc = Some(MAX_INPUT_PIXELS * 8);
    reader.limits(limits);
    reader
        .decode()
        .map(|image| image.to_rgb8())
        .map_err(|e| format!("PaddleOCR-VL image decode: {e}"))
}

fn check_dimensions(width: u32, height: u32) -> Result<(), String> {
    if width.min(height) == 0 || u64::from(width) * u64::from(height) > MAX_INPUT_PIXELS {
        return Err("PaddleOCR-VL expects a nonempty image with at most 16 Mi pixels".into());
    }
    if u64::from(width.max(height)) > 200 * u64::from(width.min(height)) {
        return Err("PaddleOCR-VL image aspect ratio exceeds 200:1".into());
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Grid {
    pub h: usize,
    pub w: usize,
}

impl Grid {
    pub fn patches(self) -> usize {
        self.h * self.w
    }

    pub fn merged(self) -> usize {
        self.patches() / 4
    }
}

/// Resize in units of two patches. Python round uses ties-to-even.
fn smart_grid(width: u32, height: u32, max_cells: usize) -> Grid {
    let factor = RESIZE_FACTOR as f64;
    let (mut w, mut h) = (f64::from(width), f64::from(height));
    if h < factor {
        w = (w * factor / h).round_ties_even();
        h = factor;
    }
    if w < factor {
        h = (h * factor / w).round_ties_even();
        w = factor;
    }
    let cells = (w / factor).round_ties_even() * (h / factor).round_ties_even();
    let (w, h) = if cells > max_cells as f64 {
        let beta = (h * w / (max_cells * RESIZE_FACTOR * RESIZE_FACTOR) as f64).sqrt();
        (
            (w / beta / factor).floor().max(1.0),
            (h / beta / factor).floor().max(1.0),
        )
    } else if cells < (MIN_PIXELS / (RESIZE_FACTOR * RESIZE_FACTOR)) as f64 {
        let beta = (MIN_PIXELS as f64 / (h * w)).sqrt();
        ((w * beta / factor).ceil(), (h * beta / factor).ceil())
    } else {
        (
            (w / factor).round_ties_even(),
            (h / factor).round_ties_even(),
        )
    };
    Grid {
        h: 2 * h as usize,
        w: 2 * w as usize,
    }
}

pub(super) fn preprocess(image: &RgbImage, spotting: bool) -> Result<(Grid, Vec<f32>), String> {
    let (width, height) = image.dimensions();
    check_dimensions(width, height)?;
    let enlarged;
    let image = if spotting && width < 1500 && height < 1500 {
        // Pillow's uint8 Lanczos pass clips into an intermediate RGB image.
        // A single floating two-axis resize retains negative ringing between
        // passes, which moves the spotting logits on high-contrast text.
        let horizontal = imageops::resize(image, width * 2, height, imageops::FilterType::Lanczos3);
        enlarged = imageops::resize(
            &horizontal,
            width * 2,
            height * 2,
            imageops::FilterType::Lanczos3,
        );
        &enlarged
    } else {
        image
    };
    let grid = smart_grid(
        image.width(),
        image.height(),
        if spotting { MAX_SPOTTING_CELLS } else { 1280 },
    );
    let (target_w, target_h) = (grid.w * PATCH, grid.h * PATCH);
    let rgb = resize_bicubic_pillow(
        image.as_raw(),
        image.width() as usize,
        image.height() as usize,
        target_w,
        target_h,
    )
    .map_err(|e| format!("PaddleOCR-VL resize: {e}"))?;
    let mut patches = Vec::with_capacity(grid.patches() * PATCH_VALUES);
    for y in 0..grid.h {
        for x in 0..grid.w {
            for c in 0..3 {
                for dy in 0..PATCH {
                    let offset = ((y * PATCH + dy) * target_w + x * PATCH) * 3 + c;
                    for dx in 0..PATCH {
                        patches.push((f32::from(rgb[offset + dx * 3]) / 255.0 - 0.5) * 2.0);
                    }
                }
            }
        }
    }
    Ok((grid, patches))
}

pub(super) fn validate_tokenizer(tokenizer: &Tokenizer) -> Result<(), String> {
    let added = tokenizer.get_added_tokens_decoder();
    for (text, id) in [
        (BOS_TEXT, BOS),
        (IMAGE_TEXT, IMAGE),
        (START_TEXT, START),
        (END_TEXT, END),
        (VIDEO_TEXT, VIDEO),
        ("</s>", EOS),
        ("<unk>", 0),
        ("<s>", 1),
    ] {
        if tokenizer.token_to_id(text) != Some(id) || !added.get(&id).is_some_and(|t| t.special) {
            return Err(format!(
                "PaddleOCR-VL tokenizer requires special token {text} = {id}"
            ));
        }
    }
    if tokenizer
        .get_vocab(true)
        .values()
        .any(|&id| id as usize >= super::decoder::VOCAB)
        || tokenizer.get_padding().is_some()
        || tokenizer.get_truncation().is_some()
    {
        return Err(
            "PaddleOCR-VL tokenizer has unexpected vocabulary, padding or truncation".into(),
        );
    }
    Ok(())
}

pub(super) struct Prompt {
    pub ids: Vec<u32>,
    pub positions: Vec<[usize; 3]>,
    pub image_offset: Option<usize>,
    pub next_pos: usize,
}

pub(super) fn prompt(
    tokenizer: &Tokenizer,
    user: &str,
    system: Option<&str>,
    grid: Option<Grid>,
) -> Result<Prompt, String> {
    if user.len().saturating_add(system.map_or(0, str::len)) > 128 * 1024 {
        return Err("PaddleOCR-VL instruction exceeds 128 KiB".into());
    }
    for text in [
        BOS_TEXT,
        IMAGE_TEXT,
        START_TEXT,
        END_TEXT,
        VIDEO_TEXT,
        "</s>",
        "<|placeholder|>",
    ] {
        if user.contains(text) || system.is_some_and(|s| s.contains(text)) {
            return Err(format!(
                "PaddleOCR-VL instruction contains reserved token {text}"
            ));
        }
    }
    // Render the pinned single-user template as one string. Encoding pieces
    // separately changes tokenization at whitespace and special-token boundaries.
    let mut text = String::from(BOS_TEXT);
    if let Some(system) = system {
        text.push_str(system);
        text.push('\n');
    }
    text.push_str("User: ");
    if let Some(grid) = grid {
        text.push_str(START_TEXT);
        text.push_str(&IMAGE_TEXT.repeat(grid.merged()));
        text.push_str(END_TEXT);
    }
    text.push_str(user);
    text.push_str("\nAssistant:\n");
    let ids = tokenizer
        .encode(text, false)
        .map_err(|e| format!("PaddleOCR-VL tokenizer: {e}"))?
        .get_ids()
        .to_vec();
    if let Some(grid) = grid {
        let offset = ids
            .iter()
            .position(|&id| id == IMAGE)
            .ok_or("Missing PaddleOCR-VL image tokens")?;
        let end = offset + grid.merged();
        if offset == 0
            || ids[offset - 1] != START
            || ids.get(end) != Some(&END)
            || ids
                .get(offset..end)
                .is_none_or(|s| s.iter().any(|&id| id != IMAGE))
            || ids[end..].contains(&IMAGE)
        {
            return Err("PaddleOCR-VL tokenizer produced an invalid image token span".into());
        }
        let (positions, next_pos) = positions(ids.len(), Some((offset, grid)));
        Ok(Prompt {
            ids,
            positions,
            image_offset: Some(offset),
            next_pos,
        })
    } else {
        let (positions, next_pos) = positions(ids.len(), None);
        Ok(Prompt {
            ids,
            positions,
            image_offset: None,
            next_pos,
        })
    }
}

fn positions(len: usize, image: Option<(usize, Grid)>) -> (Vec<[usize; 3]>, usize) {
    let Some((offset, grid)) = image else {
        return ((0..len).map(|i| [i; 3]).collect(), len);
    };
    let (h, w) = (grid.h / 2, grid.w / 2);
    let next_text = offset + h.max(w);
    let mut pos = Vec::with_capacity(len);
    pos.extend((0..offset).map(|i| [i; 3]));
    for y in 0..h {
        for x in 0..w {
            pos.push([offset, offset + y, offset + x]);
        }
    }
    let next_pos = next_text + len - offset - grid.merged();
    pos.extend((next_text..next_pos).map(|i| [i; 3]));
    (pos, next_pos)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_and_three_axis_positions_follow_official_conventions() {
        assert_eq!(smart_grid(430, 224, 1280), Grid { h: 18, w: 34 });
        assert_eq!(smart_grid(448, 252, 1280), Grid { h: 18, w: 32 });
        assert_eq!(smart_grid(350, 336, 1280), Grid { h: 24, w: 24 });
        let (pos, next) = positions(9, Some((2, Grid { h: 4, w: 6 })));
        assert_eq!(
            pos,
            [
                [0; 3],
                [1; 3],
                [2, 2, 2],
                [2, 2, 3],
                [2, 2, 4],
                [2, 3, 2],
                [2, 3, 3],
                [2, 3, 4],
                [5; 3]
            ]
        );
        assert_eq!(next, 6);
        assert!(check_dimensions(2001, 10).is_err());
        assert!(check_dimensions(0, 20).is_err());
    }

    #[test]
    fn rgb_is_patch_major_then_channel_major() {
        let image = RgbImage::from_fn(448, 252, |x, y| image::Rgb([x as u8, y as u8, 255]));
        let (grid, pixels) = preprocess(&image, false).unwrap();
        assert_eq!(grid, Grid { h: 18, w: 32 });
        assert_eq!(pixels[0], -1.0);
        assert_eq!(pixels[1], 2.0 / 255.0 - 1.0);
        assert_eq!(pixels[PATCH * PATCH + PATCH], 2.0 / 255.0 - 1.0);
        assert_eq!(pixels[2 * PATCH * PATCH], 1.0);
        assert_eq!(pixels[PATCH_VALUES], 28.0 / 255.0 - 1.0);
    }

    #[test]
    #[ignore = "requires RMI_PADDLEOCR_VL_MODEL pointing at the original directory"]
    fn tokenizer_matches_pinned_processor_for_whitespace_unicode_and_media() {
        #[derive(serde::Deserialize)]
        struct Case {
            instruction: String,
            grid: Option<[usize; 2]>,
            ids_single_placeholder: Vec<u32>,
        }
        let root = std::path::PathBuf::from(std::env::var_os("RMI_PADDLEOCR_VL_MODEL").unwrap());
        let tokenizer = Tokenizer::from_file(root.join("tokenizer.json")).unwrap();
        validate_tokenizer(&tokenizer).unwrap();
        let fixtures: Vec<Case> = serde_json::from_str(include_str!(
            "../../../tools/oracle/paddleocr_vl/tokenizer-fixture.json"
        ))
        .unwrap();
        for case in fixtures {
            let grid = case.grid.map(|[h, w]| Grid { h, w });
            let expected: Vec<_> = case
                .ids_single_placeholder
                .into_iter()
                .flat_map(|id| {
                    std::iter::repeat_n(
                        id,
                        if id == IMAGE {
                            grid.unwrap().merged()
                        } else {
                            1
                        },
                    )
                })
                .collect();
            assert_eq!(
                prompt(&tokenizer, &case.instruction, None, grid)
                    .unwrap()
                    .ids,
                expected
            );
        }
        assert!(prompt(&tokenizer, IMAGE_TEXT, None, None).is_err());
    }
}
