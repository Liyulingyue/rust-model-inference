//! Local mixed-precision safetensors reader. The common SafetensorSource
//! only models GGML types and cannot represent these paired FP8 matrices.
use super::Config;
use crate::core::{
    loader::GGUFLoader,
    tensor::{GGMLType, MetaValue},
};
use crate::ops::kernel::QuantizedTensor;
use crate::ops::{dot_bf16_f32, dot_f16_f32, dot_f32};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    fs::File,
    ops::Range,
    path::Path,
    sync::LazyLock,
};

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
enum Dtype {
    BF16,
    F16,
    F32,
    #[serde(rename = "F8_E4M3")]
    Fp8,
    #[serde(skip)]
    Block(GGMLType),
}
impl Dtype {
    fn bytes(self) -> usize {
        match self {
            Self::Block(_) => unreachable!("block stride comes from TensorInfo"),
            Self::Fp8 => 1,
            Self::F32 => 4,
            _ => 2,
        }
    }
}

#[derive(Deserialize)]
struct Header {
    dtype: Dtype,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}
struct Tensor {
    file: usize,
    range: Range<usize>,
    dtype: Dtype,
    shape: Vec<usize>,
}
#[derive(Deserialize)]
struct Index {
    weight_map: HashMap<String, String>,
    #[serde(default)]
    metadata: serde_json::Value,
}
pub(super) struct Weights {
    files: Vec<Mmap>,
    entries: HashMap<String, Tensor>,
}
impl Weights {
    pub(super) fn open(dir: &Path, c: &Config) -> Result<Self, String> {
        let path = dir.join("model.safetensors.index.json");
        if dir.join("model.gguf").exists() {
            if path.exists() || dir.join("model.safetensors").exists() || c.fp8 {
                return Err(
                    "Drama 3: use a separate GGUF directory with matching config and tokenizer"
                        .into(),
                );
            }
            return Self::gguf(dir, c);
        }
        let index = if path.exists() {
            Some(
                serde_json::from_reader::<_, Index>(
                    File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?,
                )
                .map_err(|e| format!("Drama 3 index: {e}"))?,
            )
        } else {
            None
        };
        let w = Self::read_native(dir, index)?;
        w.validate(c)?;
        Ok(w)
    }

    fn read_native(dir: &Path, index: Option<Index>) -> Result<Self, String> {
        let files = if let Some(index) = &index {
            index
                .weight_map
                .values()
                .map(String::as_str)
                .collect::<BTreeSet<_>>()
        } else {
            BTreeSet::from(["model.safetensors"])
        };
        let mut w = Self {
            files: Vec::new(),
            entries: HashMap::new(),
        };
        let mut total = 0u64;
        for name in files {
            if !name.ends_with(".safetensors")
                || name.contains(['/', '\\'])
                || name == "codec.safetensors"
            {
                return Err(format!("Drama 3 invalid shard name {name}"));
            }
            let path = dir.join(name);
            let file =
                File::open(&path).map_err(|e| format!("Drama 3 shard {}: {e}", path.display()))?;
            // SAFETY: read-only mmap owned by Weights. Checkpoint files must
            // remain immutable for the lifetime of the model.
            let m = unsafe { Mmap::map(&file) }.map_err(|e| format!("Map {name}: {e}"))?;
            let len = u64::from_le_bytes(
                m.get(..8)
                    .ok_or_else(|| format!("Truncated {name}"))?
                    .try_into()
                    .unwrap(),
            );
            if len > 100 * 1024 * 1024 || len > (m.len() - 8) as u64 {
                return Err(format!("Invalid header length: {name}"));
            }
            let start = 8 + len as usize;
            let mut headers: HashMap<String, serde_json::Value> =
                serde_json::from_slice(&m[8..start]).map_err(|e| format!("{name} header: {e}"))?;
            headers.remove("__metadata__");
            let mut ranges = Vec::with_capacity(headers.len());
            for (key, value) in headers {
                if index
                    .as_ref()
                    .is_some_and(|i| i.weight_map.get(&key).map(String::as_str) != Some(name))
                {
                    return Err(format!("Drama 3 index/shard mismatch for {key} in {name}"));
                }
                let Header {
                    dtype,
                    shape,
                    data_offsets: [lo, hi],
                } = serde_json::from_value(value).map_err(|e| format!("{name} {key}: {e}"))?;
                let size = shape
                    .iter()
                    .try_fold(dtype.bytes(), |n, d| n.checked_mul(*d));
                if lo >= hi
                    || hi > m.len() - start
                    || size != Some(hi - lo)
                    || (start + lo) % dtype.bytes() != 0
                {
                    return Err(format!("Invalid shape, alignment or range: {name} {key}"));
                }
                ranges.push((lo, hi));
                let t = Tensor {
                    file: w.files.len(),
                    range: start + lo..start + hi,
                    dtype,
                    shape,
                };
                if w.entries.insert(key.clone(), t).is_some() {
                    return Err(format!("Duplicate tensor {key}"));
                }
            }
            ranges.sort_unstable();
            let mut offset = 0;
            for (lo, hi) in ranges {
                if lo != offset {
                    return Err(format!("Gap or overlapping tensors in {name}"));
                }
                offset = hi;
            }
            if offset != m.len() - start {
                return Err(format!("Trailing bytes in {name}"));
            }
            total += offset as u64;
            w.files.push(m);
        }
        if let Some(index) = index {
            if let Some(key) = index
                .weight_map
                .keys()
                .find(|key| !w.entries.contains_key(*key))
            {
                return Err(format!("Drama 3 index references missing {key}"));
            }
            if index.metadata["total_size"]
                .as_u64()
                .is_some_and(|n| n != total)
            {
                return Err("Drama 3 index total_size mismatch".into());
            }
        }
        Ok(w)
    }

    fn gguf(dir: &Path, c: &Config) -> Result<Self, String> {
        let file = File::open(dir.join("model.gguf")).map_err(|e| format!("model.gguf: {e}"))?;
        // SAFETY: both views map the same immutable file descriptor. Drop
        // the parser mapping after indexing; no per-call tensor name scans.
        let map = || unsafe { Mmap::map(&file) }.map_err(|e| format!("model.gguf: {e}"));
        let parser = GGUFLoader::from_mmap(map()?)?;
        let metadata = |key| parser.metadata(key).and_then(MetaValue::to_string_val);
        if metadata("general.architecture") != Some("drama3") {
            return Err("Expected drama3 GGUF architecture".into());
        }
        for name in ["config", "tokenizer"] {
            let bytes =
                std::fs::read(dir.join(format!("{name}.json"))).map_err(|e| e.to_string())?;
            let sha = format!("{:x}", Sha256::digest(&bytes));
            if parser
                .metadata(&format!("drama3.{name}_sha256"))
                .and_then(MetaValue::to_string_val)
                != Some(sha.as_str())
            {
                return Err(format!("model.gguf: mismatched {name}.json"));
            }
        }
        let mut w = Self {
            files: vec![map()?],
            entries: HashMap::new(),
        };
        for info in parser.tensors() {
            let name = &info.name;
            let shape: Vec<_> = info.dims.iter().rev().map(|&v| v as usize).collect();
            let dtype = match info.ggml_type {
                GGMLType::F32 => Dtype::F32,
                GGMLType::BF16 => Dtype::BF16,
                GGMLType::F16 => Dtype::F16,
                ty @ (GGMLType::Q8_0
                | GGMLType::Q4_0
                | GGMLType::Q4_1
                | GGMLType::Q4K
                | GGMLType::Q5K
                | GGMLType::Q6K)
                    if shape.len() == 2
                        && !name.contains("embed")
                        && QuantizedTensor::supports(ty) =>
                {
                    Dtype::Block(ty)
                }
                ty => return Err(format!("Unsupported Drama 3 GGUF {name} type {ty:?}")),
            };
            let start = parser
                .data_offset()
                .checked_add(info.offset as usize)
                .ok_or("GGUF offset overflow")?;
            let bytes = info.checked_nbytes().ok_or("Invalid GGUF row geometry")? as usize;
            let end = start.checked_add(bytes).ok_or("GGUF range overflow")?;
            if end > w.files[0].len() || start % 4 != 0 {
                return Err(format!("Invalid GGUF range or alignment for {name}"));
            }
            if w.entries
                .insert(
                    name.clone(),
                    Tensor {
                        file: 0,
                        range: start..end,
                        dtype,
                        shape,
                    },
                )
                .is_some()
            {
                return Err(format!("Duplicate tensor {name}"));
            }
        }
        w.validate(c)?;
        Ok(w)
    }

    fn bytes(&self, t: &Tensor) -> &[u8] {
        &self.files[t.file][t.range.clone()]
    }
    pub(super) fn vector(&self, name: &str) -> Vec<f32> {
        let t = &self.entries[name];
        unpack(t.dtype, self.bytes(t))
    }
    pub(super) fn row(&self, name: &str, row: usize) -> Vec<f32> {
        let t = &self.entries[name];
        let stride = t.shape[1] * t.dtype.bytes();
        unpack(t.dtype, &self.bytes(t)[row * stride..(row + 1) * stride])
    }
    pub(super) fn linear(&self, name: &str, x: &[f32]) -> Vec<f32> {
        self.rows(name, x, 0..self.entries[name].shape[0])
    }
    pub(super) fn rows(&self, name: &str, x: &[f32], rows: Range<usize>) -> Vec<f32> {
        let t = &self.entries[name];
        debug_assert_eq!(x.len(), t.shape[1]);
        if let Dtype::Block(kind) = t.dtype {
            let stride = t.range.len() / t.shape[0];
            let data = &self.bytes(t)[stride * rows.start..stride * rows.end];
            let mut output = vec![0.; rows.len()];
            let run = |row: usize, out: &mut [f32]| {
                let b = &data[stride * row..stride * (row + out.len())];
                let kernel = QuantizedTensor::from_bytes(b, kind, x.len(), out.len()).into_kernel();
                kernel.forward(x, out, x.len(), out.len());
            };
            if output.len() >= 256 && rayon::current_num_threads() > 1 {
                output
                    .par_chunks_mut(128)
                    .enumerate()
                    .for_each(|(i, chunk)| run(i * 128, chunk))
            } else {
                run(0, &mut output)
            }
            return output;
        }
        let stride = t.dtype.bytes() * x.len();
        let data = self.bytes(t);
        let scales: &[f32] = if t.dtype == Dtype::Fp8 {
            bytemuck::cast_slice(self.bytes(&self.entries[&format!("{name}_scale_inv")]))
        } else {
            &[]
        };
        let dot = |r: usize| {
            let bytes = &data[r * stride..(r + 1) * stride];
            match t.dtype {
                Dtype::BF16 => dot_bf16_f32(x, bytes, x.len()),
                Dtype::F16 => dot_f16_f32(x, bytemuck::cast_slice(bytes), x.len()),
                Dtype::F32 => dot_f32(x, bytemuck::cast_slice(bytes), x.len()),
                Dtype::Block(_) => unreachable!(),
                Dtype::Fp8 => {
                    let begin = (r / 128) * (x.len() / 128);
                    fp8_dot(x, bytes, &scales[begin..begin + x.len() / 128])
                }
            }
        };
        if rows.len() >= 256 && rayon::current_num_threads() > 1 {
            rows.into_par_iter().map(dot).collect()
        } else {
            rows.map(dot).collect()
        }
    }

    fn validate(&self, c: &Config) -> Result<(), String> {
        let mut count = 0;
        let mut expect =
            |name: &str, shape: &[usize], dtype: Option<Dtype>| -> Result<(), String> {
                let t = self
                    .entries
                    .get(name)
                    .ok_or_else(|| format!("Missing Drama 3 tensor {name}"))?;
                if t.shape != shape || !dtype.map_or(t.dtype != Dtype::Fp8, |d| t.dtype == d) {
                    return Err(format!(
                        "{name}: expected {shape:?} {dtype:?}, got {:?} {:?}",
                        t.shape, t.dtype
                    ));
                }
                count += 1;
                Ok(())
            };
        let x = &c.text_config;
        let d = x.hidden_size;
        let dense = if c.fp8 { Some(Dtype::BF16) } else { None };
        expect(
            "model.language_model.embed_tokens.weight",
            &[x.vocab_size, d],
            dense,
        )?;
        expect("model.language_model.norm.weight", &[d], dense)?;
        expect("lm_head.weight", &[x.vocab_size, d], dense)?;
        for (i, kind) in x.layer_types.iter().enumerate() {
            let p = format!("model.language_model.layers.{i}");
            for n in ["input_layernorm", "post_attention_layernorm"] {
                expect(&format!("{p}.{n}.weight"), &[d], dense)?;
            }
            if kind == "linear_attention" {
                let p = format!("{p}.linear_attn");
                let h = x.linear_num_value_heads;
                let v = h * x.linear_value_head_dim;
                let qkv = 2 * x.linear_num_key_heads * x.linear_key_head_dim + v;
                for (key, shape) in [
                    ("in_proj_qkv", [qkv, d]),
                    ("in_proj_z", [v, d]),
                    ("in_proj_a", [h, d]),
                    ("in_proj_b", [h, d]),
                    ("out_proj", [d, v]),
                ] {
                    expect(&format!("{p}.{key}.weight"), &shape, dense)?;
                }
                expect(
                    &format!("{p}.conv1d.weight"),
                    &[qkv, 1, x.linear_conv_kernel_dim],
                    dense,
                )?;
                expect(
                    &format!("{p}.norm.weight"),
                    &[x.linear_value_head_dim],
                    dense,
                )?;
                for n in ["A_log", "dt_bias"] {
                    expect(&format!("{p}.{n}"), &[h], dense)?
                }
            } else {
                let p = format!("{p}.self_attn");
                let q = x.num_attention_heads * x.head_dim;
                let kv = x.num_key_value_heads * x.head_dim;
                for (key, shape) in [
                    ("q_proj", [2 * q, d]),
                    ("k_proj", [kv, d]),
                    ("v_proj", [kv, d]),
                    ("o_proj", [d, q]),
                ] {
                    expect(&format!("{p}.{key}.weight"), &shape, dense)?;
                }
                for n in ["q_norm", "k_norm"] {
                    expect(&format!("{p}.{n}.weight"), &[x.head_dim], dense)?
                }
            }
            let p = format!("{p}.mlp");
            expect(&format!("{p}.gate.weight"), &[x.num_experts, d], dense)?;
            expect(&format!("{p}.shared_expert_gate.weight"), &[1, d], dense)?;
            for e in 0..=x.num_experts {
                let shared = e == x.num_experts;
                let (prefix, width) = if shared {
                    (
                        format!("{p}.shared_expert"),
                        x.shared_expert_intermediate_size,
                    )
                } else {
                    (format!("{p}.experts.{e}"), x.moe_intermediate_size)
                };
                for (key, [rows, cols]) in [
                    ("gate_proj", [width, d]),
                    ("up_proj", [width, d]),
                    ("down_proj", [d, width]),
                ] {
                    let name = format!("{prefix}.{key}.weight");
                    if !shared && c.fp8 {
                        expect(&name, &[rows, cols], Some(Dtype::Fp8))?;
                        expect(
                            &format!("{name}_scale_inv"),
                            &[rows / 128, cols / 128],
                            Some(Dtype::F32),
                        )?;
                    } else {
                        expect(&name, &[rows, cols], dense)?
                    }
                }
            }
        }
        let a = &c.audio_decoder_config;
        let q = a.n_head * a.head_dim;
        let kv = a.n_local_heads * a.head_dim;
        let f = a.intermediate_size;
        expect(
            "audio_decoder.codebook_embeddings.weight",
            &[40960, d],
            dense,
        )?;
        for (prefix, embedding, n) in [
            (
                "audio_decoder_mtp_shared",
                "semantic_embedding",
                a.shared_enrichment_layers,
            ),
            ("audio_decoder_mtp", "codebook_embedding", 9),
        ] {
            for i in 0..n {
                let p = format!("{prefix}.layers.{i}");
                expect(&format!("{p}.{embedding}.weight"), &[4096, d], dense)?;
                expect(&format!("{p}.eh_proj.weight"), &[d, d * 2], dense)?;
                for k in [
                    "enorm",
                    "hnorm",
                    "final_layernorm",
                    "transformer_layer.attention_norm",
                    "transformer_layer.ffn_norm",
                ] {
                    expect(&format!("{p}.{k}.weight"), &[d], dense)?;
                }
                let p = format!("{p}.transformer_layer");
                for k in ["q_norm", "k_norm"] {
                    expect(&format!("{p}.attention.{k}.weight"), &[a.head_dim], dense)?
                }
                for (key, shape) in [
                    ("attention.wqkv", [2 * (q + kv), d]),
                    ("attention.wo", [d, q]),
                    ("feed_forward.w1", [f, d]),
                    ("feed_forward.w2", [d, f]),
                    ("feed_forward.w3", [f, d]),
                ] {
                    expect(&format!("{p}.{key}.weight"), &shape, dense)?;
                }
            }
        }
        for i in 0..9 {
            expect(
                &format!("audio_decoder_mtp.heads.{i}.weight"),
                &[4096, d],
                dense,
            )?
        }
        if count != self.entries.len() {
            return Err(format!(
                "Drama 3: expected {count} tensors, got {}",
                self.entries.len()
            ));
        }
        Ok(())
    }
}

fn unpack(dtype: Dtype, bytes: &[u8]) -> Vec<f32> {
    match dtype {
        Dtype::F32 => bytemuck::cast_slice::<_, f32>(bytes).to_vec(),
        Dtype::BF16 => bytemuck::cast_slice::<_, u16>(bytes)
            .iter()
            .map(|&n| half::bf16::from_bits(n).to_f32())
            .collect(),
        Dtype::F16 => bytemuck::cast_slice::<_, u16>(bytes)
            .iter()
            .map(|&n| half::f16::from_bits(n).to_f32())
            .collect(),
        Dtype::Block(_) => unreachable!("quantized weights only occur in linear layers"),
        Dtype::Fp8 => unreachable!("FP8 only occurs in routed expert matmuls"),
    }
}

// E4M3FN (not E4M3FNUZ): exponent 15 is finite except for mantissa 7.
pub(super) fn e4m3(b: u8) -> f32 {
    let m = b & 7;
    let e = (b >> 3) & 15;
    let sign = if b < 128 { 1. } else { -1. };
    sign * match (e, m) {
        (15, 7) => f32::NAN,
        (0, m) => m as f32 / 512.,
        (e, m) => (1. + m as f32 / 8.) * 2f32.powi(e as i32 - 7),
    }
}

pub(super) fn fp8_dot(x: &[f32], row: &[u8], scales: &[f32]) -> f32 {
    static LUT: LazyLock<[f32; 256]> = LazyLock::new(|| std::array::from_fn(|n| e4m3(n as u8)));
    let table = &*LUT;
    let mut block = [0f32; 128];
    let mut sum = 0.;
    for ((values, weights), &scale) in x.chunks_exact(128).zip(row.chunks_exact(128)).zip(scales) {
        for (out, &b) in block.iter_mut().zip(weights) {
            *out = table[b as usize];
        }
        sum += dot_f32(values, &block, 128) * scale;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn index_rejects_paths_and_missing_components() {
        for name in [
            "../shard.safetensors",
            "codec.safetensors",
            "/a.safetensors",
            "model.bin",
        ] {
            let index = Index {
                weight_map: HashMap::from([("a".to_string(), name.to_string())]),
                metadata: serde_json::Value::Null,
            };
            assert!(Weights::read_native(Path::new("."), Some(index))
                .err()
                .unwrap()
                .contains("invalid shard"));
        }
    }

    #[test]
    fn malformed_shards_fail_before_reading_data() {
        let base = std::env::temp_dir().join(format!(
            "drama3-header-{}-{}",
            std::process::id(),
            rand::random::<u64>()
        ));
        std::fs::create_dir(&base).unwrap();
        let path = base.join("model.safetensors");
        let tensor = |offsets: [u64; 2]| serde_json::json!({"dtype":"F32","shape":[1],"data_offsets":offsets});
        for (header, msg) in [
            (serde_json::json!({"a":tensor([0, 8])}), "Invalid shape"),
            (serde_json::json!({"a":tensor([4, 0])}), "Invalid shape"),
            (
                serde_json::json!({"a":tensor([0, 4]),"b":tensor([0, 4])}),
                "overlapping",
            ),
            (serde_json::json!({"a":tensor([4, 8])}), "Gap"),
            (serde_json::json!({"a":tensor([0, 4])}), "Trailing"),
        ] {
            let mut hdr = header.to_string().into_bytes();
            hdr.resize(hdr.len().next_multiple_of(8), b' ');
            let mut data = (hdr.len() as u64).to_le_bytes().to_vec();
            data.extend(hdr);
            data.extend([0; 8]);
            std::fs::write(&path, data).unwrap();
            let err = Weights::read_native(&base, None).err().unwrap();
            assert!(err.contains(msg), "{err}");
        }
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(base).unwrap();
    }

    #[test]
    #[ignore = "requires official config, captured headers and first ModelScope shard"]
    fn real_prefix() {
        let dir = Path::new("models/drama-3");
        let mut c = Config::load(dir).unwrap();
        let headers: HashMap<String, Header> =
            serde_json::from_reader(File::open("target/drama3/headers.json").unwrap()).unwrap();
        let mut index: Index =
            serde_json::from_reader(File::open(dir.join("model.safetensors.index.json")).unwrap())
                .unwrap();
        assert_eq!(headers.len(), 62245);
        assert_eq!(index.weight_map.len(), headers.len());
        let mut inventory = Weights {
            files: vec![],
            entries: HashMap::new(),
        };
        for (key, h) in headers {
            assert!(index.weight_map.contains_key(&key));
            inventory.entries.insert(
                key,
                Tensor {
                    file: 0,
                    range: 0..0,
                    dtype: h.dtype,
                    shape: h.shape,
                },
            );
        }
        inventory.validate(&c).unwrap();
        let scale = "model.language_model.layers.1.mlp.experts.17.up_proj.weight_scale_inv";
        inventory.entries.get_mut(scale).unwrap().shape.swap(0, 1);
        assert!(inventory.validate(&c).unwrap_err().contains(scale));
        inventory.entries.get_mut(scale).unwrap().shape.swap(0, 1);
        index
            .weight_map
            .retain(|_, file| file == "model-00001-of-00015.safetensors");
        index.metadata = serde_json::Value::Null;
        let w = Weights::read_native(dir, Some(index)).unwrap();
        for (key, t) in &w.entries {
            assert_eq!(inventory.entries[key].shape, t.shape);
            assert_eq!(inventory.entries[key].dtype, t.dtype);
        }
        let reference: serde_json::Value =
            serde_json::from_reader(File::open("target/drama3/prefix.json").unwrap()).unwrap();
        let trace = &reference["trace"];
        let ids: Vec<usize> = serde_json::from_value(reference["input_ids"].clone()).unwrap();
        let mut rows: Vec<_> = ids
            .iter()
            .map(|&id| w.row("model.language_model.embed_tokens.weight", id))
            .collect();
        let expected: Vec<Vec<f32>> = serde_json::from_value(trace["embedding"].clone()).unwrap();
        assert_eq!(rows, expected);
        c.text_config.layer_types.truncate(2);
        let mut backbone = super::super::Backbone::new(&c);
        let mut max = [0f32; 2];
        let mut squared = [0f64; 2];
        let mut mismatches = [0; 2];
        backbone.run_layers(&w, &c, &mut rows, 0, |layer, pos, x, route| {
            let want = &trace["layers"][layer];
            let experts: Vec<usize> = serde_json::from_value(want["experts"][pos].clone()).unwrap();
            if experts != route.iter().map(|r| r.0).collect::<Vec<_>>() {
                mismatches[layer] += 1;
            }
            let expected: Vec<f32> = serde_json::from_value(want["hidden"][pos].clone()).unwrap();
            assert_eq!(x.len(), expected.len());
            for (&v, e) in x.iter().zip(expected) {
                let delta = (v - e).abs();
                max[layer] = max[layer].max(delta);
                squared[layer] += (delta as f64).powi(2);
            }
        });
        for i in 0..2 {
            let rmse = (squared[i] / (ids.len() * c.text_config.hidden_size) as f64).sqrt();
            eprintln!(
                "real layer {i} max_abs={:e} RMSE={rmse:e} route mismatches={}",
                max[i], mismatches[i]
            );
            assert!(max[i] <= 5e-4 && rmse <= 5e-5);
            assert_eq!(mismatches[i], 0);
        }
    }
}
