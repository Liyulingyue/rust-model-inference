//! Reader for the official ONNX v2 `enroll` + `chunk` graph pairs.
//!
//! Only protobuf fields needed for initializers are parsed (zero dependency).
//! F16 weights convert to F32; QInt8 LSTM/MatMul weights are dequantized to
//! F32 in ONNX Runtime's `quantize_dynamic` layout, so all precisions share
//! one Rust forward implementation.

use super::weights::{Block, Conv1d, Linear, Lstm, SpkLayer, Weights};
use super::{FEATURE_DIM, HEADS, HEAD_DIM, HIDDEN, LAYERS, NBAND, N_FFT, N_FREQ};
use std::collections::HashMap;
use std::path::Path;

type Initializers = HashMap<String, (Vec<u64>, u64, Vec<u8>)>;

fn varint(bytes: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut value = 0u64;
    for shift in (0u32..=63).step_by(7) {
        let byte = *bytes.get(*pos).ok_or("truncated protobuf varint")?;
        *pos += 1;
        let payload = u64::from(byte & 0x7f);
        if payload > (u64::MAX >> shift) {
            return Err("oversized protobuf varint".into());
        }
        value |= payload << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    Err("oversized protobuf varint".into())
}

fn field<'a>(bytes: &'a [u8], pos: &mut usize) -> Result<Option<(u64, u8, &'a [u8])>, String> {
    if *pos >= bytes.len() {
        return Ok(None);
    }
    let tag = varint(bytes, pos)?;
    let id = tag >> 3;
    let wire = (tag & 7) as u8;
    let payload = match wire {
        0 => {
            let start = *pos;
            varint(bytes, pos)?;
            &bytes[start..*pos]
        }
        1 => {
            let end = pos.checked_add(8).ok_or("protobuf overflow")?;
            if end > bytes.len() {
                return Err("truncated fixed64".into());
            }
            let slice = &bytes[*pos..end];
            *pos = end;
            slice
        }
        2 => {
            let len = varint(bytes, pos)? as usize;
            let end = pos.checked_add(len).ok_or("protobuf overflow")?;
            if end > bytes.len() {
                return Err("truncated length-delimited field".into());
            }
            let slice = &bytes[*pos..end];
            *pos = end;
            slice
        }
        5 => {
            let end = pos.checked_add(4).ok_or("protobuf overflow")?;
            if end > bytes.len() {
                return Err("truncated fixed32".into());
            }
            let slice = &bytes[*pos..end];
            *pos = end;
            slice
        }
        _ => return Err(format!("unsupported protobuf wire type {wire}")),
    };
    Ok(Some((id, wire, payload)))
}

fn parse_initializers(bytes: &[u8]) -> Result<Initializers, String> {
    let mut out = Initializers::new();
    let mut pos = 0;
    while let Some((id, wire, payload)) = field(bytes, &mut pos)? {
        if id != 7 || wire != 2 {
            continue;
        }
        let mut gpos = 0;
        while let Some((gid, gwire, gpayload)) = field(payload, &mut gpos)? {
            if gid != 5 || gwire != 2 {
                continue;
            }
            let mut name = String::new();
            let mut dims = Vec::new();
            let mut data_type = 1u32;
            let mut raw: Option<Vec<u8>> = None;
            let mut float_data: Option<Vec<u8>> = None;
            let mut int32_data: Option<Vec<u64>> = None;
            let mut int64_data: Option<Vec<u64>> = None;
            let mut external_data = false;
            let mut data_location = 0u64;
            let mut p = 0;
            while let Some((fid, fwire, fval)) = field(gpayload, &mut p)? {
                match (fid, fwire) {
                    (1, 0) => {
                        let mut q = 0;
                        dims.push(varint(fval, &mut q)?);
                    }
                    (1, 2) => {
                        let mut q = 0;
                        while q < fval.len() {
                            dims.push(varint(fval, &mut q)?);
                        }
                    }
                    (2, 0) => {
                        let mut q = 0;
                        data_type = varint(fval, &mut q)? as u32;
                    }
                    (4, 2) | (4, 5) => float_data
                        .get_or_insert_with(Vec::new)
                        .extend_from_slice(fval),
                    (5, 0) => {
                        let mut q = 0;
                        int32_data
                            .get_or_insert_with(Vec::new)
                            .push(varint(fval, &mut q)?);
                    }
                    (5, 2) => {
                        let mut q = 0;
                        let values = int32_data.get_or_insert_with(Vec::new);
                        while q < fval.len() {
                            values.push(varint(fval, &mut q)?);
                        }
                    }
                    (7, 0) => {
                        let mut q = 0;
                        int64_data
                            .get_or_insert_with(Vec::new)
                            .push(varint(fval, &mut q)?);
                    }
                    (7, 2) => {
                        let mut q = 0;
                        let values = int64_data.get_or_insert_with(Vec::new);
                        while q < fval.len() {
                            values.push(varint(fval, &mut q)?);
                        }
                    }
                    (8, 2) => {
                        name = String::from_utf8(fval.to_vec()).map_err(|_| "bad ONNX name")?
                    }
                    (9, 2) => raw = Some(fval.to_vec()),
                    (13, 2) => external_data = true,
                    (14, 0) => {
                        let mut q = 0;
                        data_location = varint(fval, &mut q)?;
                    }
                    _ => {}
                }
            }
            if name.is_empty() {
                continue;
            }
            if external_data || data_location != 0 {
                return Err(format!(
                    "VoxLock ONNX initializer {name} uses unsupported external data"
                ));
            }
            let data = if let Some(raw) = raw {
                raw
            } else if let Some(float) = float_data {
                float
            } else if let Some(values) = int32_data {
                match data_type {
                    2 | 3 => values.into_iter().map(|v| v as u8).collect(),
                    6 => values
                        .into_iter()
                        .flat_map(|v| (v as i32).to_le_bytes())
                        .collect(),
                    _ => Vec::new(),
                }
            } else if let Some(values) = int64_data {
                if data_type == 7 {
                    values.into_iter().flat_map(u64::to_le_bytes).collect()
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            out.insert(name, (dims, u64::from(data_type), data));
        }
    }
    Ok(out)
}

fn load_initializers(path: &Path) -> Result<Initializers, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Open {}: {e}", path.display()))?;
    parse_initializers(&bytes)
}

fn f32_values(data: &[u8], dims: &[u64]) -> Result<Vec<f32>, String> {
    let count: usize = dims
        .iter()
        .try_fold(1usize, |acc, &v| acc.checked_mul(v as usize))
        .ok_or("shape overflow")?;
    if data.len() == count * 4 {
        return Ok(data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect());
    }
    if data.len() == count * 2 {
        return Ok(data
            .chunks_exact(2)
            .map(|b| half::f16::from_le_bytes(b.try_into().unwrap()).to_f32())
            .collect());
    }
    Err(format!(
        "unexpected initializer length {} for {count} elements",
        data.len()
    ))
}

/// Dequantize ORT `quantize_dynamic` QInt8 LSTM W/R matrices.
///
/// ORT stores the quantized tensor as `(directions, input, 4H)`, but an export
/// that already carries ONNX-shaped `(directions, 4H, input)` data is equally
/// valid. The two are told apart by their dims, and each is read with the
/// matching permutation: the storage layout is transposed into the ONNX
/// layout, the ONNX layout is read as it is. Reading both as the storage
/// layout silently mixes the gates of an ONNX-shaped checkpoint.
fn dequant_lstm(
    data: &[u8],
    dims: &[u64],
    quantized_dims: &[u64],
    float_dims: &[u64],
    scale: &[f32],
    zero_point: &[i8],
) -> Result<Vec<f32>, String> {
    if dims.len() != 3 {
        return Err("invalid quantized LSTM rank".into());
    }
    let directions = dims[0] as usize;
    let rows = dims[1] as usize;
    let cols = dims[2] as usize;
    if data.len() != directions * rows * cols
        || scale.len() != directions
        || zero_point.len() != directions
    {
        return Err("truncated quantized LSTM initializer".into());
    }
    let quantized = dims == quantized_dims;
    let float = dims == float_dims;
    if !quantized && !float {
        return Err(format!(
            "VoxLock quantized LSTM shape {dims:?}, expected {quantized_dims:?} or {float_dims:?}"
        ));
    }
    let mut out = vec![0.0; directions * rows * cols];
    for d in 0..directions {
        let factor = scale[d];
        let zero = i32::from(zero_point[d]);
        for r in 0..rows {
            for c in 0..cols {
                let value =
                    (i32::from(data[(d * rows + r) * cols + c] as i8) - zero) as f32 * factor;
                if quantized {
                    // stored (directions, input, 4H) -> ONNX (directions, 4H, input)
                    out[(d * cols + c) * rows + r] = value;
                } else {
                    // stored (directions, 4H, input) -> ONNX (directions, 4H, input)
                    out[(d * rows + r) * cols + c] = value;
                }
            }
        }
    }
    Ok(out)
}

/// Dequantize ORT QInt8 MatMul weights `(output, input)` with per-tensor scale.
fn dequant_matmul(
    data: &[u8],
    dims: &[u64],
    scale: &[f32],
    zero_point: &[i8],
) -> Result<Vec<f32>, String> {
    let count: usize = dims.iter().product::<u64>() as usize;
    if data.len() != count || scale.len() != 1 || zero_point.len() != 1 {
        return Err("truncated quantized MatMul initializer".into());
    }
    let zero = i32::from(zero_point[0]);
    Ok(data
        .iter()
        .map(|&v| (i32::from(v as i8) - zero) as f32 * scale[0])
        .collect())
}

/// Per-tensor quantization scales of a quantized initializer.
///
/// A non-finite scale turns every dequantized weight into `inf`/`NaN`, so it is
/// rejected here instead of surfacing as a non-finite output much later.
fn f32_scales(inits: &Initializers, name: &str) -> Result<Vec<f32>, String> {
    let (_, dtype, data) = inits
        .get(name)
        .ok_or_else(|| format!("VoxLock ONNX missing initializer {name}"))?;
    if *dtype != 1 || data.len() % 4 != 0 {
        return Err(format!(
            "VoxLock ONNX initializer {name} is not a float32 scale"
        ));
    }
    let scales: Vec<f32> = data
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    if scales.iter().any(|value| !value.is_finite()) {
        return Err(format!("VoxLock ONNX non-finite scale {name}"));
    }
    Ok(scales)
}

fn i8_zero_points(inits: &Initializers, name: &str) -> Option<Vec<i8>> {
    let (_, dtype, data) = inits.get(name)?;
    if *dtype != 3 {
        return None;
    }
    Some(data.iter().map(|&v| v as i8).collect())
}

/// Reject a dequantized initializer that carries `inf`/`NaN`.
///
/// The float path validates its initializers at load time; the quantized path
/// has to do the same after dequantization, otherwise a broken scale only
/// shows up as a non-finite output at the very end of a full inference.
fn ensure_finite_values(values: &[f32], name: &str) -> Result<(), String> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(format!("VoxLock ONNX non-finite initializer {name}"));
    }
    Ok(())
}

/// PyTorch `(out, in/groups, k)` -> Rust `(out, k, in/groups)` for kernel > 1.
fn transpose3d(x: &[f32], out: usize, kernel: usize) -> Vec<f32> {
    assert_eq!(x.len() % (out * kernel), 0);
    let per_in = x.len() / (out * kernel);
    let mut y = vec![0.0; out * kernel * per_in];
    for o in 0..out {
        for k in 0..kernel {
            for c in 0..per_in {
                y[(o * kernel + k) * per_in + c] = x[(o * per_in + c) * kernel + k];
            }
        }
    }
    y
}

fn transpose2d(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = x[r * cols + c];
        }
    }
    out
}

fn has_key(inits: &Initializers, base: &str) -> bool {
    inits.contains_key(base) || inits.contains_key(&format!("{base}_f16"))
}

pub(super) fn is_voxlock_enroll(enroll: &Path) -> bool {
    let Ok(e) = load_initializers(enroll) else {
        return false;
    };
    has_key(&e, "stft.w")
        && has_key(&e, "fbank.mel")
        && has_key(&e, "bkv")
        && has_key(&e, "onnx::MatMul_578")
        && has_key(&e, "onnx::MatMul_579")
}

pub(super) fn is_voxlock_chunk(chunk: &Path) -> bool {
    let Ok(c) = load_initializers(chunk) else {
        return false;
    };
    has_key(&c, "in_g0")
        && has_key(&c, "in_w0")
        && has_key(&c, "mk_g")
        && has_key(&c, "mk_w1")
        && has_key(&c, "mk_w5_0")
        && (has_key(&c, "bq") || has_key(&c, "bq_mm_b1.0"))
        && (has_key(&c, "onnx::LSTM_3672") || has_key(&c, "onnx::LSTM_3672_quantized"))
}

pub(super) fn is_voxlock(enroll: &Path, chunk: &Path) -> bool {
    is_voxlock_enroll(enroll) && is_voxlock_chunk(chunk)
}

/// Resolve official ONNX v2 pair names (`enroll`, `enroll_fp16`, `chunk`,
/// `chunk_fp16`, `chunk_int8`, `chunk_int8_full`) in a directory.
pub(super) fn resolve_pair(dir: &Path) -> Option<(std::path::PathBuf, std::path::PathBuf)> {
    const PAIRS: [(&str, &str); 4] = [
        ("enroll", "chunk"),
        ("enroll", "chunk_int8"),
        ("enroll", "chunk_int8_full"),
        ("enroll_fp16", "chunk_fp16"),
    ];
    for (enroll, chunk) in PAIRS {
        let enroll_path = dir.join(format!("{enroll}.onnx"));
        let chunk_path = dir.join(format!("{chunk}.onnx"));
        if is_voxlock(&enroll_path, &chunk_path) {
            return Some((enroll_path, chunk_path));
        }
    }
    None
}

/// Resolve a direct path to one of the official ONNX files and its companion.
pub(super) fn resolve_file(path: &Path) -> Option<(std::path::PathBuf, std::path::PathBuf)> {
    const PAIRS: [(&str, &str); 4] = [
        ("enroll", "chunk"),
        ("enroll", "chunk_int8"),
        ("enroll", "chunk_int8_full"),
        ("enroll_fp16", "chunk_fp16"),
    ];
    let dir = path.parent()?;
    let stem = path.file_stem()?.to_str()?;
    for (enroll, chunk) in PAIRS {
        if stem != enroll && stem != chunk {
            continue;
        }
        let e = dir.join(format!("{enroll}.onnx"));
        let c = dir.join(format!("{chunk}.onnx"));
        if is_voxlock(&e, &c) {
            return Some((e, c));
        }
    }
    None
}

pub(super) fn is_voxlock_onnx(path: &Path) -> bool {
    if path.is_dir() {
        return resolve_pair(path).is_some();
    }
    resolve_file(path).is_some()
}

pub(super) fn load_files(
    enroll_path: &Path,
    chunk_path: &Path,
) -> Result<(Weights, super::Precision), String> {
    let enroll = load_initializers(enroll_path)?;
    let chunk = load_initializers(chunk_path)?;
    let f32 = |inits: &Initializers, key: &str, expected: &[u64]| -> Result<Vec<f32>, String> {
        let name = if inits.contains_key(key) {
            key.to_string()
        } else if inits.contains_key(&format!("{key}_f16")) {
            format!("{key}_f16")
        } else {
            return Err(format!("VoxLock ONNX missing initializer {key}"));
        };
        let (dims, _, data) = inits.get(&name).unwrap();
        if dims != expected {
            return Err(format!(
                "VoxLock ONNX initializer {name}: expected shape {expected:?}, got {dims:?}"
            ));
        }
        let values = f32_values(data, dims)?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(format!("VoxLock ONNX non-finite initializer {name}"));
        }
        Ok(values)
    };
    let f32_dims = |inits: &Initializers, key: &str| -> Result<(Vec<f32>, Vec<u64>), String> {
        let name = if inits.contains_key(key) {
            key.to_string()
        } else if inits.contains_key(&format!("{key}_f16")) {
            format!("{key}_f16")
        } else {
            return Err(format!("VoxLock ONNX missing initializer {key}"));
        };
        let (dims, _, data) = inits.get(&name).unwrap();
        let values = f32_values(data, dims)?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(format!("VoxLock ONNX non-finite initializer {name}"));
        }
        Ok((values, dims.clone()))
    };
    let is_quant = |inits: &Initializers, key: &str| -> bool {
        inits.get(key).is_some_and(|(_, t, _)| *t == 2 || *t == 3)
    };
    let precision = if is_quant(&chunk, "onnx::MatMul_3636_mm_t0_a1.0_quantized") {
        super::Precision::OnnxInt8Full
    } else if is_quant(&chunk, "onnx::LSTM_3672_quantized") {
        super::Precision::OnnxInt8
    } else if enroll.values().any(|(_, t, _)| *t == 10) || chunk.values().any(|(_, t, _)| *t == 10)
    {
        super::Precision::OnnxF16
    } else {
        super::Precision::OnnxF32
    };
    let stft_w = f32(&enroll, "stft.w", &[2 * N_FREQ as u64, 1, N_FFT as u64])?;
    let fbank_mel = f32(&enroll, "fbank.mel", &[N_FREQ as u64, 80])?;
    super::signal::validate_frontend(
        &stft_w,
        &fbank_mel,
        if precision == super::Precision::OnnxF16 {
            5e-4
        } else {
            2e-4
        },
    )?;
    let matmul_q = |inits: &Initializers, base: &str| -> Result<(Vec<f32>, Vec<u64>), String> {
        let key = format!("{base}_quantized");
        if let Some((dims, dtype, data)) = inits.get(&key) {
            if *dtype != 2 && *dtype != 3 {
                return Err(format!(
                    "VoxLock quantized {key} has unsupported dtype {dtype}"
                ));
            }
            let scale = f32_scales(inits, &format!("{base}_scale"))
                .map_err(|error| format!("VoxLock quantized {key}: {error}"))?;
            let zero = i8_zero_points(inits, &format!("{base}_zero_point"))
                .ok_or_else(|| format!("VoxLock quantized {key} has no zero point"))?;
            let values = dequant_matmul(data, dims, &scale, &zero)?;
            ensure_finite_values(&values, &key)?;
            return Ok((values, dims.clone()));
        }
        let mm_key = format!("{base}_mm_t0_a1.0_quantized");
        if let Some((dims, dtype, data)) = inits.get(&mm_key) {
            if *dtype != 2 && *dtype != 3 {
                return Err(format!(
                    "VoxLock quantized {mm_key} has unsupported dtype {dtype}"
                ));
            }
            let scale = f32_scales(inits, &format!("{base}_mm_t0_a1.0_scale"))
                .map_err(|error| format!("VoxLock quantized {mm_key}: {error}"))?;
            let zero = i8_zero_points(inits, &format!("{base}_mm_t0_a1.0_zero_point"))
                .ok_or_else(|| format!("VoxLock quantized {mm_key} has no zero point"))?;
            let values = dequant_matmul(data, dims, &scale, &zero)?;
            ensure_finite_values(&values, &mm_key)?;
            return Ok((values, dims.clone()));
        }
        if base.starts_with("t.sep_model.separator.separation.") && base.contains("band_comm.proj")
        {
            let stripped = base
                .strip_suffix(".weight_mm_t1_a1.0")
                .or_else(|| base.strip_suffix(".bias_mm_b1.0"));
            if let Some(name) = stripped {
                return f32_dims(inits, name);
            }
        }
        f32_dims(inits, base)
    };
    let lstm_q = |inits: &Initializers,
                  base: &str,
                  quantized_dims: &[u64],
                  float_dims: &[u64]|
     -> Result<(Vec<f32>, Vec<u64>), String> {
        let key = format!("{base}_quantized");
        if let Some((dims, dtype, data)) = inits.get(&key) {
            if *dtype != 2 && *dtype != 3 {
                return Err(format!(
                    "VoxLock quantized {key} has unsupported dtype {dtype}"
                ));
            }
            let scale = f32_scales(inits, &format!("{base}_scale"))
                .map_err(|error| format!("VoxLock quantized {key}: {error}"))?;
            let zero = i8_zero_points(inits, &format!("{base}_zero_point"))
                .ok_or_else(|| format!("VoxLock quantized {key} has no zero point"))?;
            let values = dequant_lstm(data, dims, quantized_dims, float_dims, &scale, &zero)?;
            ensure_finite_values(&values, &key)?;
            return Ok((values, dims.clone()));
        }
        let (values, dims) = f32_dims(inits, base)?;
        if dims != float_dims {
            return Err(format!(
                "VoxLock ONNX LSTM {base} shape {dims:?}, expected {float_dims:?}"
            ));
        }
        Ok((values, dims))
    };
    let groups = super::signal::band_groups();

    let in_norm = groups
        .iter()
        .enumerate()
        .map(|(group, &(_first, count, bw, _))| {
            let per_band = 3 * bw;
            let channels = count * per_band;
            let w = f32(
                &chunk,
                &format!("in_w{group}"),
                &[count as u64, FEATURE_DIM as u64, per_band as u64],
            )?;
            let mut wt = Vec::with_capacity(w.len());
            for band in 0..count {
                let start = band * FEATURE_DIM * per_band;
                wt.extend(transpose2d(
                    &w[start..start + FEATURE_DIM * per_band],
                    FEATURE_DIM,
                    per_band,
                ));
            }
            Ok((
                f32(
                    &chunk,
                    &format!("in_g{group}"),
                    &[count as u64, per_band as u64, 1],
                )?,
                f32(
                    &chunk,
                    &format!("in_b{group}"),
                    &[count as u64, per_band as u64, 1],
                )?,
                w,
                wt,
                f32(
                    &chunk,
                    &format!("in_c{group}"),
                    &[count as u64, FEATURE_DIM as u64, 1],
                )?,
                channels,
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mk_5 = groups
        .iter()
        .enumerate()
        .map(|(group, &(_, count, bw, _))| {
            Ok(Linear::batched(
                f32(
                    &chunk,
                    &format!("mk_w5_{group}"),
                    &[count as u64, (4 * bw) as u64, 512],
                )?,
                Some(f32(
                    &chunk,
                    &format!("mk_c5_{group}"),
                    &[count as u64, (4 * bw) as u64, 1],
                )?),
                count,
                512,
                4 * bw,
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;

    let blocks = (0..LAYERS)
        .map(|layer| {
            let load_lstm =
                |w: &str, r: &str, b: &str, directions: usize| -> Result<Lstm, String> {
                    let quantized_w = [
                        directions as u64,
                        FEATURE_DIM as u64,
                        (4 * HIDDEN) as u64,
                    ];
                    let float_w = [
                        directions as u64,
                        (4 * HIDDEN) as u64,
                        FEATURE_DIM as u64,
                    ];
                    let quantized_r = [directions as u64, HIDDEN as u64, (4 * HIDDEN) as u64];
                    let float_r = [directions as u64, (4 * HIDDEN) as u64, HIDDEN as u64];
                    let (w, _) = lstm_q(&chunk, w, &quantized_w, &float_w)?;
                    let (r, _) = lstm_q(&chunk, r, &quantized_r, &float_r)?;
                    Ok(Lstm::from_onnx(
                        w,
                        r,
                        f32(
                            &chunk,
                            b,
                            &[directions as u64, (2 * 4 * HIDDEN) as u64],
                        )?,
                        directions,
                    ))
                };
            let root = format!("t.sep_model.separator.separation.{layer}");
            let band_proj =
                matmul_q(&chunk, &format!("onnx::MatMul_{}", 3675 + layer * 77))?;
            if band_proj.1 != [256, 128] {
                return Err(format!(
                    "VoxLock ONNX band projection shape {:?}, expected [256, 128]",
                    band_proj.1
                ));
            }
            let band_proj_bias = if precision == super::Precision::OnnxInt8Full {
                f32(
                    &chunk,
                    &format!("{root}.band_rnn.proj.bias_mm_b1.0"),
                    &[FEATURE_DIM as u64],
                )?
            } else {
                f32(
                    &chunk,
                    &format!("{root}.band_rnn.proj.bias"),
                    &[FEATURE_DIM as u64],
                )?
            };
            let comm_proj = if precision == super::Precision::OnnxInt8Full {
                let (weight, dims) = matmul_q(
                    &chunk,
                    &format!("{root}.band_comm.proj.weight_mm_t1_a1.0"),
                )?;
                if dims != [512, 128] {
                    return Err(format!(
                        "VoxLock ONNX band communication projection shape {dims:?}, expected [512, 128]"
                    ));
                }
                transpose2d(&weight, 512, 128)
            } else {
                let (weight, dims) =
                    f32_dims(&chunk, &format!("{root}.band_comm.proj.weight"))?;
                if dims != [128, 512] && dims != [512, 128] {
                    return Err(format!(
                        "VoxLock ONNX band communication projection shape {dims:?}, expected [128, 512] or [512, 128]"
                    ));
                }
                if dims == [512, 128] {
                    transpose2d(&weight, 512, 128)
                } else {
                    weight
                }
            };
            let comm_proj_bias = if precision == super::Precision::OnnxInt8Full {
                f32(
                    &chunk,
                    &format!("{root}.band_comm.proj.bias_mm_b1.0"),
                    &[FEATURE_DIM as u64],
                )?
            } else {
                f32(
                    &chunk,
                    &format!("{root}.band_comm.proj.bias"),
                    &[FEATURE_DIM as u64],
                )?
            };
            Ok(Block {
                band_norm: (
                    f32(
                        &chunk,
                        &format!("{root}.band_rnn.norm.weight"),
                        &[FEATURE_DIM as u64],
                    )?,
                    f32(
                        &chunk,
                        &format!("{root}.band_rnn.norm.bias"),
                        &[FEATURE_DIM as u64],
                    )?,
                ),
                band_lstm: load_lstm(
                    &format!("onnx::LSTM_{}", 3672 + layer * 77),
                    &format!("onnx::LSTM_{}", 3673 + layer * 77),
                    &format!("onnx::LSTM_{}", 3674 + layer * 77),
                    1,
                )?,
                band_proj: Linear::single(
                    transpose2d(&band_proj.0, 256, 128),
                    Some(band_proj_bias),
                    HIDDEN,
                    FEATURE_DIM,
                ),
                band_comm_norm: (
                    f32(
                        &chunk,
                        &format!("onnx::Mul_{}", 3676 + layer * 77),
                        &[FEATURE_DIM as u64, 1],
                    )?,
                    f32(
                        &chunk,
                        &format!("onnx::Add_{}", 3677 + layer * 77),
                        &[FEATURE_DIM as u64, 1],
                    )?,
                ),
                band_comm_lstm: load_lstm(
                    &format!("onnx::LSTM_{}", 3721 + layer * 77),
                    &format!("onnx::LSTM_{}", 3722 + layer * 77),
                    &format!("onnx::LSTM_{}", 3720 + layer * 77),
                    2,
                )?,
                band_comm_proj: Linear::single(
                    comm_proj,
                    Some(comm_proj_bias),
                    2 * HIDDEN,
                    FEATURE_DIM,
                ),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;

    let mut spk_layers = Vec::new();
    for (layer, dilation) in [(2, 2usize), (3, 3), (4, 4)] {
        let root = format!("spk.layer{layer}.se_res2block");
        let mut convs = Vec::new();
        let mut bns = Vec::new();
        for j in 0..7 {
            convs.push(Conv1d::new(
                transpose3d(
                    &f32(&enroll, &format!("{root}.1.convs.{j}.weight"), &[64, 64, 3])?,
                    64,
                    3,
                ),
                f32(&enroll, &format!("{root}.1.convs.{j}.bias"), &[64])?,
                dilation,
                dilation,
                64,
                3,
            ));
            bns.push([
                f32(&enroll, &format!("{root}.1.bns.{j}.weight"), &[64])?,
                f32(&enroll, &format!("{root}.1.bns.{j}.bias"), &[64])?,
                f32(&enroll, &format!("{root}.1.bns.{j}.running_mean"), &[64])?,
                f32(&enroll, &format!("{root}.1.bns.{j}.running_var"), &[64])?,
            ]);
        }
        spk_layers.push(SpkLayer {
            conv0: Conv1d::new(
                f32(&enroll, &format!("{root}.0.conv.weight"), &[512, 512, 1])?,
                f32(&enroll, &format!("{root}.0.conv.bias"), &[512])?,
                1,
                0,
                512,
                1,
            ),
            bn0: [
                f32(&enroll, &format!("{root}.0.bn.weight"), &[512])?,
                f32(&enroll, &format!("{root}.0.bn.bias"), &[512])?,
                f32(&enroll, &format!("{root}.0.bn.running_mean"), &[512])?,
                f32(&enroll, &format!("{root}.0.bn.running_var"), &[512])?,
            ],
            se1: f32(&enroll, &format!("{root}.3.linear1.weight"), &[128, 512])?,
            se1_b: f32(&enroll, &format!("{root}.3.linear1.bias"), &[128])?,
            se2: f32(&enroll, &format!("{root}.3.linear2.weight"), &[512, 128])?,
            se2_b: f32(&enroll, &format!("{root}.3.linear2.bias"), &[512])?,
            convs: convs.try_into().unwrap(),
            bns: bns.try_into().unwrap(),
            conv2: Conv1d::new(
                f32(&enroll, &format!("{root}.2.conv.weight"), &[512, 512, 1])?,
                f32(&enroll, &format!("{root}.2.conv.bias"), &[512])?,
                1,
                0,
                512,
                1,
            ),
            bn2: [
                f32(&enroll, &format!("{root}.2.bn.weight"), &[512])?,
                f32(&enroll, &format!("{root}.2.bn.bias"), &[512])?,
                f32(&enroll, &format!("{root}.2.bn.running_mean"), &[512])?,
                f32(&enroll, &format!("{root}.2.bn.running_var"), &[512])?,
            ],
        });
    }

    let lw_raw = f32(
        &enroll,
        "onnx::MatMul_578",
        &[NBAND as u64, 512, (HEAD_DIM * HEADS) as u64],
    )?;
    let mut lw = Vec::with_capacity(lw_raw.len());
    for band in 0..NBAND {
        let start = band * 512 * HEAD_DIM * HEADS;
        lw.extend(transpose2d(
            &lw_raw[start..start + 512 * HEAD_DIM * HEADS],
            512,
            HEAD_DIM * HEADS,
        ));
    }

    let (wq_raw, wq_dims) = matmul_q(&chunk, "onnx::MatMul_3636")?;
    if wq_dims != [128, 128] {
        return Err(format!(
            "VoxLock ONNX query projection shape {wq_dims:?}, expected [128, 128]"
        ));
    }
    let wq = Linear::single(
        transpose2d(&wq_raw, 128, 128),
        Some(f32(
            &chunk,
            if precision == super::Precision::OnnxInt8Full {
                "bq_mm_b1.0"
            } else {
                "bq"
            },
            &[FEATURE_DIM as u64],
        )?),
        FEATURE_DIM,
        FEATURE_DIM,
    );
    let (wo_raw, wo_dims) = matmul_q(&chunk, "onnx::MatMul_3646")?;
    if wo_dims != [128, 128] {
        return Err(format!(
            "VoxLock ONNX output projection shape {wo_dims:?}, expected [128, 128]"
        ));
    }
    let wo = Linear::single(
        transpose2d(&wo_raw, 128, 128),
        Some(f32(
            &chunk,
            if precision == super::Precision::OnnxInt8Full {
                "bo_mm_b1.0"
            } else {
                "bo"
            },
            &[FEATURE_DIM as u64],
        )?),
        FEATURE_DIM,
        FEATURE_DIM,
    );
    let mk_1 = Linear::batched(
        f32(&chunk, "mk_w1", &[NBAND as u64, 512, FEATURE_DIM as u64])?,
        Some(f32(&chunk, "mk_c1", &[NBAND as u64, 512, 1])?),
        NBAND,
        FEATURE_DIM,
        512,
    );
    let mk_3 = Linear::batched(
        f32(&chunk, "mk_w3", &[NBAND as u64, 512, 512])?,
        Some(f32(&chunk, "mk_c3", &[NBAND as u64, 512, 1])?),
        NBAND,
        512,
        512,
    );
    let lw_t = f32(
        &enroll,
        "onnx::MatMul_578",
        &[NBAND as u64, 512, (HEAD_DIM * HEADS) as u64],
    )?;
    let wkv = transpose2d(&f32(&enroll, "onnx::MatMul_579", &[128, 256])?, 128, 256);
    let wkv_t = transpose2d(&wkv, 256, 128);

    Ok((
        Weights {
            wq,
            wo,
            in_norm,
            blocks,
            mk_norm: (
                f32(&chunk, "mk_g", &[NBAND as u64, FEATURE_DIM as u64, 1])?,
                f32(&chunk, "mk_b", &[NBAND as u64, FEATURE_DIM as u64, 1])?,
            ),
            mk_1,
            mk_3,
            mk_5,
            spk_conv: Conv1d::new(
                transpose3d(
                    &f32(&enroll, "spk.layer1.conv.weight", &[512, 80, 5])?,
                    512,
                    5,
                ),
                f32(&enroll, "spk.layer1.conv.bias", &[512])?,
                1,
                2,
                512,
                5,
            ),
            spk_layer1_bn: [
                f32(&enroll, "spk.layer1.bn.weight", &[512])?,
                f32(&enroll, "spk.layer1.bn.bias", &[512])?,
                f32(&enroll, "spk.layer1.bn.running_mean", &[512])?,
                f32(&enroll, "spk.layer1.bn.running_var", &[512])?,
            ],
            spk_layers,
            lw_t,
            lb: f32(&enroll, "lb", &[NBAND as u64, 1, (HEAD_DIM * HEADS) as u64])?,
            wkv_t,
            bkv: f32(&enroll, "bkv", &[256])?,
        },
        precision,
    ))
}

pub(super) fn load(path: &Path) -> Result<(Weights, super::Precision), String> {
    let (enroll, chunk) = resolve_file(path)
        .or_else(|| path.is_dir().then(|| resolve_pair(path)).flatten())
        .ok_or_else(|| format!("VoxLock ONNX v2 pair not found at {}", path.display()))?;
    load_files(&enroll, &chunk)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Directory that holds the official `enroll.onnx` / `chunk.onnx` pair.
    ///
    /// `VOXLOCK_MODEL_DIR` points at the model root for the other VoxLock
    /// tests, so the pair is resolved from it as well: the directory itself
    /// when it holds the pair, its `onnx/v2` subdirectory otherwise.
    pub(super) fn model_base() -> std::path::PathBuf {
        let path = std::env::var_os("VOXLOCK_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("/Volumes/ROG银-2T/llm_models/VoxLock"));
        if path.join("chunk.onnx").is_file() {
            return path;
        }
        let nested = path.join("onnx").join("v2");
        if nested.join("chunk.onnx").is_file() {
            return nested;
        }
        path
    }

    #[test]
    fn transposes_conv_weights_from_pytorch_layout() {
        let raw: Vec<f32> = (0..12).map(|v| v as f32).collect();
        assert_eq!(
            transpose3d(&raw, 2, 3),
            vec![0., 3., 1., 4., 2., 5., 6., 9., 7., 10., 8., 11.]
        );
    }

    #[test]
    fn quantized_lstm_reads_both_storage_layouts() {
        // A quantized LSTM weight is stored either in ORT's storage layout
        // (directions, input, 4H) or already ONNX-shaped (directions, 4H, input).
        // Both must dequantize to the same ONNX-ordered values.
        let input = 2usize;
        let hidden = 3usize;
        let quantized_dims = [1u64, input as u64, (4 * hidden) as u64];
        let float_dims = [1u64, (4 * hidden) as u64, input as u64];
        let storage: Vec<u8> = (0..input * 4 * hidden).map(|value| value as u8).collect();
        let scale = [0.5f32];
        let zero = [0i8];

        let from_storage = dequant_lstm(
            &storage,
            &quantized_dims,
            &quantized_dims,
            &float_dims,
            &scale,
            &zero,
        )
        .unwrap();
        for gate in 0..4 * hidden {
            for column in 0..input {
                assert_eq!(
                    from_storage[gate * input + column],
                    storage[column * 4 * hidden + gate] as f32 * 0.5
                );
            }
        }

        let mut onnx_shaped = vec![0u8; 4 * hidden * input];
        for gate in 0..4 * hidden {
            for column in 0..input {
                onnx_shaped[gate * input + column] = storage[column * 4 * hidden + gate];
            }
        }
        let from_float = dequant_lstm(
            &onnx_shaped,
            &float_dims,
            &quantized_dims,
            &float_dims,
            &scale,
            &zero,
        )
        .unwrap();
        assert_eq!(from_float, from_storage);
    }

    #[test]
    fn quantized_lstm_rejects_an_unknown_layout() {
        let dims = [1u64, 7, 9];
        let data = vec![0u8; 63];
        let error = dequant_lstm(&data, &dims, &[1, 2, 12], &[1, 12, 2], &[1.0], &[0]).unwrap_err();
        assert!(error.contains("expected"), "{error}");
    }

    #[test]
    fn rejects_non_finite_quantization_scale() {
        let mut inits: Initializers = HashMap::new();
        inits.insert(
            "onnx::LSTM_3672_scale".to_string(),
            (vec![1], 1, f32::NAN.to_le_bytes().to_vec()),
        );
        let error = f32_scales(&inits, "onnx::LSTM_3672_scale").unwrap_err();
        assert!(error.contains("non-finite"), "{error}");
    }

    #[test]
    fn parses_official_onnx_graph_initializers() {
        let base = model_base();
        if !base.is_dir() {
            return;
        }
        let enroll = load_initializers(&base.join("enroll.onnx")).expect("enroll");
        assert_eq!(enroll.len(), 202);
        assert_eq!(enroll["_v_455"].1, 7);
        assert_eq!(enroll["stft.w"].0, vec![514, 1, 512]);
        assert_eq!(enroll["stft.w"].1, 1);
        assert_eq!(enroll["stft.w"].2.len(), 1_052_672);
        let stft = f32_values(&enroll["stft.w"].2, &enroll["stft.w"].0).unwrap();
        let mel = f32_values(&enroll["fbank.mel"].2, &enroll["fbank.mel"].0).unwrap();
        assert!(super::super::signal::validate_frontend(&stft, &mel, 2e-4).is_ok());
        assert!(is_voxlock_enroll(&base.join("enroll.onnx")));
        assert!(is_voxlock_enroll(&base.join("enroll_fp16.onnx")));

        let chunk = load_initializers(&base.join("chunk.onnx")).expect("chunk");
        assert_eq!(chunk.len(), 184);
        assert_eq!(chunk["_v_1473"].1, 7);
        assert_eq!(chunk["in_g0"].0, vec![15, 9, 1]);
        assert_eq!(chunk["onnx::LSTM_3672"].0, vec![1, 1024, 128]);
        assert_eq!(chunk["onnx::Add_3677"].2.len(), 512);
        assert!(is_voxlock_chunk(&base.join("chunk.onnx")));
        assert!(is_voxlock_chunk(&base.join("chunk_fp16.onnx")));
        assert!(is_voxlock_chunk(&base.join("chunk_int8.onnx")));
        assert!(is_voxlock_chunk(&base.join("chunk_int8_full.onnx")));
        let int8 = load_initializers(&base.join("chunk_int8.onnx")).expect("int8 chunk");
        assert_eq!(
            i8_zero_points(&int8, "onnx::LSTM_3672_zero_point").unwrap(),
            vec![0]
        );
        let pair = resolve_pair(&base).expect("official pair");
        assert_eq!(pair.0.file_name().unwrap(), "enroll.onnx");
        assert_eq!(pair.1.file_name().unwrap(), "chunk.onnx");
        let fp16 = resolve_file(&base.join("chunk_fp16.onnx")).expect("fp16 pair");
        assert_eq!(fp16.0.file_name().unwrap(), "enroll_fp16.onnx");
        assert_eq!(fp16.1.file_name().unwrap(), "chunk_fp16.onnx");
        let int8 = resolve_file(&base.join("chunk_int8.onnx")).expect("int8 pair");
        assert_eq!(int8.0.file_name().unwrap(), "enroll.onnx");
        assert_eq!(int8.1.file_name().unwrap(), "chunk_int8.onnx");
    }
}

#[cfg(test)]
mod group_tests {
    use super::*;

    #[test]
    fn band_groups_match_onnx_initializers() {
        let groups = super::super::signal::band_groups();
        assert_eq!(
            groups,
            [
                (0, 15, 3, 0),
                (15, 10, 6, 45),
                (25, 5, 16, 105),
                (30, 1, 64, 185),
                (31, 1, 8, 249),
            ]
        );
        let chunk_path = super::tests::model_base().join("chunk.onnx");
        if !chunk_path.is_file() {
            return;
        }
        let chunk = load_initializers(&chunk_path).unwrap();
        for (group, &(first, _, _, _)) in groups.iter().enumerate() {
            let _ = first;
            assert!(chunk.contains_key(&format!("in_g{group}")), "in_g{group}");
            assert!(
                chunk.contains_key(&format!("mk_w5_{group}")),
                "mk_w5_{group}"
            );
        }
    }
}
