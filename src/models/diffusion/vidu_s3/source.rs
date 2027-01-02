//! Weight sources for the native Vidu-S3 safetensors checkpoint.
//!
//! The released DiT and text encoder store linear weights as raw INT8 codes
//! wrapped by EntroPack (`weight.entropack_quant_state`) plus one FP32 scale
//! per output row.  The codes were produced after the convrot Hadamard
//! rotation.  We expose each logical `.weight` as Q8_0 with the row scale
//! baked into every 32-element block and keep the codes in that rotated
//! basis; callers rotate the activation before the projection.  The tiny
//! `patch_embed` projection has 48 inputs and cannot be represented by Q8_0,
//! so that one tensor is dequantized and inverse-rotated to F32.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::OnceLock;

use memmap2::{Mmap, MmapOptions};
use serde_json::Value;

use crate::core::tensor::{GGMLType, MetaValue, TensorInfo, TensorSource};
use crate::ops::convrot;

struct RawEntry {
    file: usize,
    start: usize,
    end: usize,
    info: TensorInfo,
}

struct RawSafetensors {
    files: Vec<Mmap>,
    entries: HashMap<String, RawEntry>,
}

impl RawSafetensors {
    fn open(paths: &[impl AsRef<Path>]) -> Result<Self, String> {
        if paths.is_empty() {
            return Err("Vidu-S3 requires at least one safetensors file".into());
        }
        let mut files = Vec::with_capacity(paths.len());
        let mut entries = HashMap::new();
        for path in paths {
            let path = path.as_ref();
            let file = File::open(path).map_err(|e| format!("Open {}: {e}", path.display()))?;
            // SAFETY: the mapping is read-only and owned by Self.
            let map = unsafe { MmapOptions::new().map(&file) }
                .map_err(|e| format!("Map {}: {e}", path.display()))?;
            if map.len() < 8 {
                return Err(format!("Invalid safetensors header: {}", path.display()));
            }
            let header_len = usize::try_from(u64::from_le_bytes(map[..8].try_into().unwrap()))
                .map_err(|_| format!("Oversized safetensors header: {}", path.display()))?;
            if header_len > 100 * 1024 * 1024 || header_len > map.len() - 8 {
                return Err(format!(
                    "Invalid safetensors header length: {}",
                    path.display()
                ));
            }
            let header: Value = serde_json::from_slice(&map[8..8 + header_len])
                .map_err(|e| format!("Parse {}: {e}", path.display()))?;
            let table = header
                .as_object()
                .ok_or_else(|| format!("Invalid safetensors table: {}", path.display()))?;
            let data_start = 8 + header_len;
            let file_index = files.len();
            for (name, tensor) in table {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = match tensor.get("dtype").and_then(Value::as_str) {
                    Some("BF16") => GGMLType::BF16,
                    Some("F16") => GGMLType::F16,
                    Some("F32") => GGMLType::F32,
                    Some("I64") => GGMLType::I64,
                    Some("U8") => GGMLType::I8,
                    other => return Err(format!("Unsupported {name} dtype {other:?}")),
                };
                let shape = tensor
                    .get("shape")
                    .and_then(Value::as_array)
                    .ok_or_else(|| format!("Missing {name} shape"))?;
                let mut dims: Vec<u64> = shape
                    .iter()
                    .rev()
                    .map(|value| {
                        value
                            .as_u64()
                            .ok_or_else(|| format!("Invalid {name} shape"))
                    })
                    .collect::<Result<_, _>>()?;
                if dims.is_empty() {
                    dims.push(1);
                }
                let offsets = tensor
                    .get("data_offsets")
                    .and_then(Value::as_array)
                    .filter(|values| values.len() == 2)
                    .ok_or_else(|| format!("Missing {name} offsets"))?;
                let start = usize::try_from(
                    offsets[0]
                        .as_u64()
                        .ok_or_else(|| format!("Invalid {name} offset"))?,
                )
                .map_err(|_| format!("Oversized {name} offset"))?;
                let end = usize::try_from(
                    offsets[1]
                        .as_u64()
                        .ok_or_else(|| format!("Invalid {name} offset"))?,
                )
                .map_err(|_| format!("Oversized {name} offset"))?;
                let absolute_start = data_start
                    .checked_add(start)
                    .ok_or_else(|| format!("Overflowed {name} offset"))?;
                let absolute_end = data_start
                    .checked_add(end)
                    .ok_or_else(|| format!("Overflowed {name} offset"))?;
                let info = TensorInfo {
                    name: name.clone(),
                    dims,
                    ggml_type: dtype,
                    offset: start as u64,
                };
                if start > end
                    || absolute_end > map.len()
                    || (dtype != GGMLType::I8
                        && info.checked_nbytes() != Some((end - start) as u64))
                    || (dtype == GGMLType::I8
                        && info.checked_n_elements() != Some((end - start) as u64))
                {
                    return Err(format!("Invalid {name} tensor range or shape"));
                }
                if entries
                    .insert(
                        name.clone(),
                        RawEntry {
                            file: file_index,
                            start: absolute_start,
                            end: absolute_end,
                            info,
                        },
                    )
                    .is_some()
                {
                    return Err(format!("Duplicate safetensors tensor: {name}"));
                }
            }
            files.push(map);
        }
        Ok(Self { files, entries })
    }

    fn bytes(&self, name: &str) -> Option<&[u8]> {
        let entry = self.entries.get(name)?;
        self.files[entry.file].get(entry.start..entry.end)
    }
}

enum Storage {
    Q8(Vec<u8>),
    F32(Vec<f32>),
}

impl Storage {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Q8(values) => values,
            Self::F32(values) => {
                // SAFETY: the byte view is tied to the owned, immutable Vec.
                unsafe {
                    std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4)
                }
            }
        }
    }
}

struct QuantEntry {
    info: TensorInfo,
    state_file: usize,
    state_start: usize,
    state_end: usize,
    data_offset: usize,
    scale: Vec<f32>,
    group: Option<usize>,
    storage: OnceLock<Storage>,
}

pub struct QuantizedSafetensors {
    raw: RawSafetensors,
    quant: HashMap<String, QuantEntry>,
}

impl QuantizedSafetensors {
    pub fn open(path: &Path) -> Result<Self, String> {
        let raw = RawSafetensors::open(&[path])?;
        let mut quant = HashMap::new();
        for (name, entry) in &raw.entries {
            let Some(weight_name) = name.strip_suffix(".entropack_quant_state") else {
                continue;
            };
            let scale_name = format!("{weight_name}_quant_scale");
            let scale_entry = raw
                .entries
                .get(&scale_name)
                .ok_or_else(|| format!("Missing {scale_name} for {weight_name}"))?;
            if scale_entry.info.ggml_type != GGMLType::F32 || scale_entry.info.dims.len() != 1 {
                return Err(format!(
                    "Invalid {scale_name}: expected a 1-D F32 row scale"
                ));
            }
            let n_out = usize::try_from(scale_entry.info.dims[0])
                .map_err(|_| format!("Oversized {scale_name}"))?;
            let scale_bytes = raw
                .bytes(&scale_name)
                .ok_or_else(|| format!("Missing {scale_name} data"))?;
            if scale_bytes.len() != n_out * 4 {
                return Err(format!("Invalid {scale_name} byte length"));
            }
            let scale = scale_bytes
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                .collect::<Vec<_>>();
            if scale
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
            {
                return Err(format!(
                    "Invalid {scale_name}: scales must be finite and positive"
                ));
            }

            let state = raw.files[entry.file]
                .get(entry.start..entry.end)
                .ok_or_else(|| format!("Invalid {name} range"))?;
            if state.len() < 8 {
                return Err(format!("Invalid {name}: missing header length"));
            }
            let header_len = usize::try_from(u64::from_le_bytes(state[..8].try_into().unwrap()))
                .map_err(|_| format!("Oversized {name} header"))?;
            let header_end = 8usize
                .checked_add(header_len)
                .ok_or_else(|| format!("Overflowed {name} header"))?;
            if header_end > state.len() {
                return Err(format!("Truncated {name} header"));
            }
            let header: Value = serde_json::from_slice(&state[8..header_end])
                .map_err(|e| format!("Parse {name}: {e}"))?;
            if header.get("compress_method").and_then(Value::as_str) != Some("raw")
                || header.get("dtype").and_then(Value::as_str) != Some("int8")
            {
                return Err(format!(
                    "{name} is not an uncompressed INT8 EntroPack state"
                ));
            }
            let buffers = header
                .get("buffer_names")
                .and_then(Value::as_array)
                .ok_or_else(|| format!("Missing {name} buffer_names"))?;
            let dtypes = header
                .get("buffer_dtypes")
                .and_then(Value::as_array)
                .ok_or_else(|| format!("Missing {name} buffer_dtypes"))?;
            let shapes = header
                .get("buffer_shapes")
                .and_then(Value::as_array)
                .ok_or_else(|| format!("Missing {name} buffer_shapes"))?;
            if buffers.len() != 1
                || dtypes.len() != 1
                || shapes.len() != 1
                || buffers[0].as_str() != Some("data")
                || dtypes[0].as_str() != Some("int8")
            {
                return Err(format!("Unsupported {name} buffer layout"));
            }
            let shape = shapes[0]
                .as_array()
                .filter(|shape| shape.len() == 2)
                .ok_or_else(|| format!("Invalid {name} weight shape"))?;
            let rows = usize::try_from(
                shape[0]
                    .as_u64()
                    .ok_or_else(|| format!("Invalid {name} rows"))?,
            )
            .map_err(|_| format!("Oversized {name} rows"))?;
            let columns = usize::try_from(
                shape[1]
                    .as_u64()
                    .ok_or_else(|| format!("Invalid {name} columns"))?,
            )
            .map_err(|_| format!("Oversized {name} columns"))?;
            if rows != n_out {
                return Err(format!(
                    "{name} has {rows} rows but {scale_name} has {n_out} scales"
                ));
            }
            let data_offset = align16(header_end);
            let data_len = rows
                .checked_mul(columns)
                .ok_or_else(|| format!("Overflowed {name} data size"))?;
            if data_offset
                .checked_add(data_len)
                .is_none_or(|end| end > state.len())
            {
                return Err(format!("Truncated {name} INT8 payload"));
            }
            let group = convrot::choose_group(columns, 256);
            if group.is_none() {
                return Err(format!("{name} input width {columns} has no convrot group"));
            }
            let q8 = columns.is_multiple_of(32);
            let ggml_type = if q8 { GGMLType::Q8_0 } else { GGMLType::F32 };
            let info = TensorInfo {
                name: weight_name.to_owned(),
                dims: vec![columns as u64, rows as u64],
                ggml_type,
                offset: 0,
            };
            if q8 && info.checked_nbytes().is_none() {
                return Err(format!("Invalid Q8_0 shape for {weight_name}"));
            }
            if quant
                .insert(
                    weight_name.to_owned(),
                    QuantEntry {
                        info,
                        state_file: entry.file,
                        state_start: entry.start,
                        state_end: entry.end,
                        data_offset,
                        scale,
                        group,
                        storage: OnceLock::new(),
                    },
                )
                .is_some()
            {
                return Err(format!("Duplicate quantized weight: {weight_name}"));
            }
        }
        Ok(Self { raw, quant })
    }

    fn materialize(&self, entry: &QuantEntry) -> Storage {
        let state = &self.raw.files[entry.state_file][entry.state_start..entry.state_end];
        let columns = entry.info.dims[0] as usize;
        let rows = entry.info.dims[1] as usize;
        let codes = &state[entry.data_offset..entry.data_offset + rows * columns];
        let group = entry.group.expect("validated convrot group");
        match entry.info.ggml_type {
            GGMLType::Q8_0 => {
                let blocks = columns / 32;
                let mut output = vec![0u8; rows * blocks * 34];
                for row in 0..rows {
                    let scale = crate::ops::f32_to_f16(entry.scale[row]).to_le_bytes();
                    let source = &codes[row * columns..(row + 1) * columns];
                    for block in 0..blocks {
                        let target = (row * blocks + block) * 34;
                        output[target..target + 2].copy_from_slice(&scale);
                        output[target + 2..target + 34]
                            .copy_from_slice(&source[block * 32..(block + 1) * 32]);
                    }
                }
                Storage::Q8(output)
            }
            GGMLType::F32 => {
                let mut output = vec![0.0f32; rows * columns];
                for row in 0..rows {
                    let target = &mut output[row * columns..(row + 1) * columns];
                    let source = &codes[row * columns..(row + 1) * columns];
                    for (index, byte) in source.iter().enumerate() {
                        target[index] = (*byte as i8) as f32 * entry.scale[row];
                    }
                    for block in target.chunks_exact_mut(group) {
                        convrot::transform_rows(block, 1, group, group)
                            .expect("validated convrot dimensions");
                    }
                }
                Storage::F32(output)
            }
            other => panic!("unexpected Vidu weight type {other:?}"),
        }
    }
}

impl TensorSource for QuantizedSafetensors {
    fn metadata(&self, _key: &str) -> Option<&MetaValue> {
        None
    }

    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        if let Some(entry) = self.quant.get(name) {
            return Some(&entry.info);
        }
        if name.ends_with(".entropack_quant_state") || name.ends_with("_quant_scale") {
            return None;
        }
        self.raw.entries.get(name).map(|entry| &entry.info)
    }

    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        if let Some(entry) = self.quant.get(name) {
            return Some(
                entry
                    .storage
                    .get_or_init(|| self.materialize(entry))
                    .bytes(),
            );
        }
        if name.ends_with(".entropack_quant_state") || name.ends_with("_quant_scale") {
            return None;
        }
        self.raw.bytes(name)
    }
}

fn align16(value: usize) -> usize {
    (value + 15) & !15
}

struct F32Entry {
    file: usize,
    start: usize,
    end: usize,
    source_type: GGMLType,
    info: TensorInfo,
}

pub struct MappedF32Source {
    files: Vec<Mmap>,
    entries: HashMap<String, F32Entry>,
    cache: HashMap<String, OnceLock<Vec<f32>>>,
}

impl MappedF32Source {
    fn open(path: &Path, map_name: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        let raw = RawSafetensors::open(&[path])?;
        let mut entries = HashMap::new();
        let mut cache = HashMap::new();
        for (source_name, source) in &raw.entries {
            let Some(logical) = map_name(source_name) else {
                continue;
            };
            if !matches!(
                source.info.ggml_type,
                GGMLType::BF16 | GGMLType::F16 | GGMLType::F32
            ) {
                return Err(format!(
                    "Unsupported VAE tensor type {:?} for {source_name}",
                    source.info.ggml_type
                ));
            }
            let info = TensorInfo {
                name: logical.clone(),
                dims: source.info.dims.clone(),
                ggml_type: GGMLType::F32,
                offset: 0,
            };
            entries.insert(
                logical.clone(),
                F32Entry {
                    file: source.file,
                    start: source.start,
                    end: source.end,
                    source_type: source.info.ggml_type,
                    info,
                },
            );
            cache.insert(logical, OnceLock::new());
        }
        Ok(Self {
            files: raw.files,
            entries,
            cache,
        })
    }
}

impl TensorSource for MappedF32Source {
    fn metadata(&self, _key: &str) -> Option<&MetaValue> {
        None
    }

    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.entries.get(name).map(|entry| &entry.info)
    }

    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        let entry = self.entries.get(name)?;
        let values = self.cache[name].get_or_init(|| {
            let bytes = &self.files[entry.file][entry.start..entry.end];
            match entry.source_type {
                GGMLType::F32 => bytes
                    .chunks_exact(4)
                    .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                    .collect(),
                GGMLType::F16 => bytes
                    .chunks_exact(2)
                    .map(|bytes| {
                        crate::ops::f16_to_f32(u16::from_le_bytes(bytes.try_into().unwrap()))
                    })
                    .collect(),
                GGMLType::BF16 => bytes
                    .chunks_exact(2)
                    .map(|bytes| {
                        crate::ops::bf16_to_f32(u16::from_le_bytes(bytes.try_into().unwrap()))
                    })
                    .collect(),
                other => panic!("unexpected VAE source type {other:?}"),
            }
        });
        // SAFETY: the byte view is tied to the owned, immutable Vec<f32>.
        Some(unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4) })
    }
}

pub fn open_vae_source(path: &Path) -> Result<MappedF32Source, String> {
    MappedF32Source::open(path, |name| {
        if name.starts_with("model_ema.") {
            return None;
        }
        Some(format!("dreamx.video_vae.{}", vae_name(name)))
    })
}

pub fn open_lightvae_source(path: &Path) -> Result<MappedF32Source, String> {
    MappedF32Source::open(path, |name| {
        name.strip_prefix("ae.student.")
            .map(|suffix| format!("dreamx.refiner.lightvae.{}", vae_name(suffix)))
    })
}

fn vae_name(name: &str) -> String {
    name.split_once(".shortcut.")
        .map(|(head, tail)| format!("{head}.residual.shortcut.{tail}"))
        .unwrap_or_else(|| name.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn state(codes: &[i8], rows: usize, columns: usize) -> Vec<u8> {
        let header = serde_json::json!({
            "compress_method": "raw",
            "dtype": "int8",
            "buffer_names": ["data"],
            "buffer_dtypes": ["int8"],
            "buffer_shapes": [[rows, columns]],
        })
        .to_string();
        let mut output = Vec::new();
        output.extend_from_slice(&(header.len() as u64).to_le_bytes());
        output.extend_from_slice(header.as_bytes());
        while output.len() % 16 != 0 {
            output.push(0);
        }
        output.extend(codes.iter().map(|value| *value as u8));
        output
    }

    fn write_file(tensors: &[(&str, &str, Vec<u64>, Vec<u8>)]) -> std::path::PathBuf {
        let mut data = Vec::new();
        let mut table = serde_json::Map::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            table.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, data.len()],
                }),
            );
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(table)).unwrap();
        let path = std::env::temp_dir().join(format!(
            "rmi-vidu-source-{}-{:016x}.safetensors",
            std::process::id(),
            rand::random::<u64>()
        ));
        let mut file = File::create(&path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header).unwrap();
        file.write_all(&data).unwrap();
        path
    }

    #[test]
    fn packs_entropack_codes_as_q8_0_and_falls_back_for_48_inputs() {
        let mut q8_codes = vec![0i8; 2 * 64];
        q8_codes[..4].copy_from_slice(&[1, -2, 3, -4]);
        let q8_state = state(&q8_codes, 2, 64);
        let f32_codes = vec![1i8; 48];
        let f32_state = state(&f32_codes, 1, 48);
        let path = write_file(&[
            (
                "w.weight.entropack_quant_state",
                "U8",
                vec![q8_state.len() as u64],
                q8_state,
            ),
            (
                "w.weight_quant_scale",
                "F32",
                vec![2],
                [0.5f32, 0.25]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            ),
            (
                "small.weight.entropack_quant_state",
                "U8",
                vec![f32_state.len() as u64],
                f32_state,
            ),
            (
                "small.weight_quant_scale",
                "F32",
                vec![1],
                0.5f32.to_le_bytes().to_vec(),
            ),
        ]);
        let source = QuantizedSafetensors::open(&path).unwrap();
        let q8 = source.tensor_info("w.weight").unwrap();
        assert_eq!(q8.ggml_type, GGMLType::Q8_0);
        assert_eq!(q8.dims, [64, 2]);
        let bytes = source.tensor_slice("w.weight").unwrap();
        assert_eq!(bytes.len(), 2 * 2 * 34);
        assert_eq!(&bytes[2..6], &[1, 0xfe, 3, 0xfc]);
        let small = source.tensor_info("small.weight").unwrap();
        assert_eq!(small.ggml_type, GGMLType::F32);
        assert_eq!(small.dims, [48, 1]);
        let f32_bytes = source.tensor_slice("small.weight").unwrap();
        assert_eq!(f32_bytes.len(), 48 * 4);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn lightvae_source_exposes_the_refiner_prefix_the_decoder_rewrites_to() {
        let weight = vec![0u8; 4 * 4];
        let path = write_file(&[("ae.student.conv2.weight", "F32", vec![2, 2], weight)]);
        let source = open_lightvae_source(&path).unwrap();
        assert!(source
            .tensor_info("dreamx.refiner.lightvae.conv2.weight")
            .is_some());
        assert!(source
            .tensor_info("dreamx.video_vae.conv2.weight")
            .is_none());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn maps_checkpoint_shortcut_names_to_the_residual_block_path() {
        assert_eq!(
            vae_name("encoder.downsamples.1.downsamples.0.shortcut.weight"),
            "encoder.downsamples.1.downsamples.0.residual.shortcut.weight"
        );
        assert_eq!(vae_name("conv2.weight"), "conv2.weight");
    }
}
