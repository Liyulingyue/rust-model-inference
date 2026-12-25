//! GGUF file loader: byte-level GGUF parser, mmap-backed [`GGUFLoader`], and
//! free-function [`model_config_from_source`] that derives a
//! [`crate::core::traits::ModelConfig`] from GGUF metadata.
//!
//! Depends on [`crate::core::tensor`] for the value types it produces.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

use crate::core::tensor::{
    GGMLType, MetaValue, MetaValueType, TensorInfo, TensorSource, GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
};
use crate::core::traits::ModelConfig;
use crate::ops::kernel::{QuantizedTensor, Weight};

pub(crate) struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_len(&mut self, context: &str) -> Result<usize, String> {
        usize::try_from(self.read_u64()?)
            .map_err(|_| format!("{context} length does not fit usize"))
    }

    pub(crate) fn read_exact(&mut self, len: usize, context: &str) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| format!("{context} range overflow"))?;
        let value = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| format!("EOF reading {context} of length {len}"))?;
        self.pos = end;
        Ok(value)
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn ensure_count(
        &self,
        count: usize,
        minimum_item_bytes: usize,
        context: &str,
    ) -> Result<(), String> {
        if count > self.remaining() / minimum_item_bytes {
            return Err(format!("{context} count exceeds remaining bytes"));
        }
        Ok(())
    }

    fn try_vec<T>(count: usize, context: &str) -> Result<Vec<T>, String> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| format!("failed to allocate {context}"))?;
        Ok(values)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        if self.remaining() < 1 {
            return Err("EOF reading u8".into());
        }
        let v = self.data[self.pos];
        self.pos += 1;
        Ok(v)
    }

    fn read_i8(&mut self) -> Result<i8, String> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        if self.remaining() < 2 {
            return Err("EOF reading u16".into());
        }
        let v = u16::from_le_bytes([self.data[self.pos], self.data[self.pos + 1]]);
        self.pos += 2;
        Ok(v)
    }

    fn read_i16(&mut self) -> Result<i16, String> {
        Ok(self.read_u16()? as i16)
    }

    pub(crate) fn read_u32(&mut self) -> Result<u32, String> {
        if self.remaining() < 4 {
            return Err("EOF reading u32".into());
        }
        let v = u32::from_le_bytes([
            self.data[self.pos],
            self.data[self.pos + 1],
            self.data[self.pos + 2],
            self.data[self.pos + 3],
        ]);
        self.pos += 4;
        Ok(v)
    }

    pub(crate) fn read_i32(&mut self) -> Result<i32, String> {
        Ok(self.read_u32()? as i32)
    }

    pub(crate) fn read_u64(&mut self) -> Result<u64, String> {
        if self.remaining() < 8 {
            return Err("EOF reading u64".into());
        }
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&self.data[self.pos..self.pos + 8]);
        self.pos += 8;
        Ok(u64::from_le_bytes(bytes))
    }

    fn read_i64(&mut self) -> Result<i64, String> {
        Ok(self.read_u64()? as i64)
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.read_u64()?))
    }

    pub(crate) fn read_string(&mut self) -> Result<String, String> {
        let len = self.read_len("string")?;
        let bytes = self.read_exact(len, "string")?;
        String::from_utf8(bytes.to_vec()).map_err(|error| format!("Invalid UTF-8 string: {error}"))
    }

    pub(crate) fn read_meta_value(&mut self, vtype: MetaValueType) -> Result<MetaValue, String> {
        match vtype {
            MetaValueType::Uint8 => Ok(MetaValue::Uint8(self.read_u8()?)),
            MetaValueType::Int8 => Ok(MetaValue::Int8(self.read_i8()?)),
            MetaValueType::Uint16 => Ok(MetaValue::Uint16(self.read_u16()?)),
            MetaValueType::Int16 => Ok(MetaValue::Int16(self.read_i16()?)),
            MetaValueType::Uint32 => Ok(MetaValue::Uint32(self.read_u32()?)),
            MetaValueType::Int32 => Ok(MetaValue::Int32(self.read_i32()?)),
            MetaValueType::Float32 => Ok(MetaValue::Float32(self.read_f32()?)),
            MetaValueType::Bool => match self.read_u8()? {
                0 => Ok(MetaValue::Bool(false)),
                1 => Ok(MetaValue::Bool(true)),
                value => Err(format!("Invalid bool value: {value}")),
            },
            MetaValueType::String => Ok(MetaValue::String(self.read_string()?)),
            MetaValueType::Uint64 => Ok(MetaValue::Uint64(self.read_u64()?)),
            MetaValueType::Int64 => Ok(MetaValue::Int64(self.read_i64()?)),
            MetaValueType::Float64 => Ok(MetaValue::Float64(self.read_f64()?)),
            MetaValueType::Array => {
                let elem_type_i32 = self.read_i32()?;
                let elem_type = MetaValueType::from_i32(elem_type_i32)
                    .ok_or_else(|| format!("Unknown meta value type: {}", elem_type_i32))?;
                let n = self.read_len("array")?;
                let minimum_item_bytes = match elem_type {
                    MetaValueType::Uint8 | MetaValueType::Int8 | MetaValueType::Bool => 1,
                    MetaValueType::Uint16 | MetaValueType::Int16 => 2,
                    MetaValueType::Uint32 | MetaValueType::Int32 | MetaValueType::Float32 => 4,
                    MetaValueType::Uint64 | MetaValueType::Int64 | MetaValueType::Float64 => 8,
                    MetaValueType::String => 8,
                    MetaValueType::Array => {
                        return Err("Nested metadata arrays are not supported".into())
                    }
                };
                self.ensure_count(n, minimum_item_bytes, "array")?;
                let mut vals = Self::try_vec(n, "array values")?;
                for _ in 0..n {
                    vals.push(self.read_meta_value(elem_type)?);
                }
                Ok(MetaValue::Array(elem_type, vals))
            }
        }
    }

    pub(crate) fn pos(&self) -> usize {
        self.pos
    }
}

pub struct GGUFLoader {
    mmap: std::sync::Arc<Mmap>,
    pub version: u32,
    pub alignment: u64,
    data_offset: usize,
    metadata: Vec<(String, MetaValue)>,
    tensors: Vec<TensorInfo>,
}

impl std::fmt::Debug for GGUFLoader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GGUFLoader")
            .field("version", &self.version)
            .field("alignment", &self.alignment)
            .field("data_offset", &self.data_offset)
            .field("n_metadata", &self.metadata.len())
            .field("n_tensors", &self.tensors.len())
            .finish()
    }
}

impl GGUFLoader {
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("Failed to open GGUF file: {}", e))?;
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("Failed to mmap: {}", e))?;
        Self::from_mmap(mmap)
    }

    pub(crate) fn open_model_source(path: &Path) -> Result<Box<dyn TensorSource>, String> {
        let first = Self::from_file(path)?;
        let count = split_u16(&first, "split.count")?;
        let no = split_u16(&first, "split.no")?;
        match (count, no) {
            (None, Some(_)) => Err("missing split.count".into()),
            (Some(2..), None) => Err("missing split.no".into()),
            (_, Some(no)) if no != 0 => {
                Err(format!("first GGUF shard must have split.no=0, found {no}"))
            }
            (Some(count @ 2..), Some(0)) => {
                Ok(Box::new(SplitGgufLoader::open(path, first, count)?))
            }
            // llama.cpp sets split.count to zero when merging a split set.
            _ => Ok(Box::new(first)),
        }
    }

    pub fn from_mmap(mmap: Mmap) -> Result<Self, String> {
        let mut reader = ByteReader::new(&mmap);

        let magic = reader.read_u32()?;
        if &magic.to_le_bytes() != GGUF_MAGIC {
            return Err(format!(
                "Invalid GGUF magic: {:?} (expected {:?})",
                &magic.to_le_bytes(),
                GGUF_MAGIC
            ));
        }

        let version = reader.read_u32()?;
        if version < 2 || version > 3 {
            return Err(format!("Unsupported GGUF version: {}", version));
        }

        let n_tensors = usize::try_from(reader.read_u64()?)
            .map_err(|_| "tensor count does not fit usize".to_string())?;
        let n_kv = usize::try_from(reader.read_u64()?)
            .map_err(|_| "metadata count does not fit usize".to_string())?;

        reader.ensure_count(n_kv, 13, "metadata")?;
        let mut metadata = ByteReader::try_vec(n_kv, "metadata entries")?;
        for _ in 0..n_kv {
            let key = reader.read_string()?;
            let vtype_i32 = reader.read_i32()?;
            let vtype = MetaValueType::from_i32(vtype_i32)
                .ok_or_else(|| format!("Unknown meta value type: {}", vtype_i32))?;
            let value = reader.read_meta_value(vtype)?;
            metadata.push((key, value));
        }

        reader.ensure_count(n_tensors, 24, "tensor")?;
        let mut tensors = ByteReader::try_vec(n_tensors, "tensor entries")?;
        for _ in 0..n_tensors {
            let name = reader.read_string()?;
            let n_dims = usize::try_from(reader.read_u32()?)
                .map_err(|_| "tensor dimension count does not fit usize".to_string())?;
            reader.ensure_count(n_dims, 8, "tensor dimension")?;
            let mut dims = ByteReader::try_vec(n_dims, "tensor dimensions")?;
            for _ in 0..n_dims {
                dims.push(reader.read_u64()?);
            }
            let type_i32 = reader.read_i32()?;
            let ggml_type = GGMLType::from_i32(type_i32)
                .ok_or_else(|| format!("Unknown GGML type: {}", type_i32))?;
            let offset = reader.read_u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
            });
        }

        if tensors.iter().any(|t| t.ggml_type.trellis_bits().is_some())
            && !matches!(
                metadata.iter().find(|(k, _)| k == "trellis.version"),
                Some((_, MetaValue::Uint32(1)))
            )
        {
            return Err("NariQ coded tensors require trellis.version = UINT32 1".into());
        }

        // audio.cpp stores long tensor names as _audiocpp.N and records the
        // original names in this parallel array. Restore names without copying data.
        if let Some((_, value)) = metadata
            .iter()
            .find(|(key, _)| key == "audiocpp.tensor_names")
        {
            let MetaValue::Array(MetaValueType::String, names) = value else {
                return Err("audiocpp.tensor_names must be a string array".into());
            };
            if names.len() != tensors.len() {
                return Err("audiocpp.tensor_names count must match tensor count".into());
            }
            let mut unique = std::collections::HashSet::new();
            for (tensor, name) in tensors.iter_mut().zip(names) {
                let MetaValue::String(name) = name else {
                    return Err("audiocpp.tensor_names must contain strings".into());
                };
                if name.is_empty() || !unique.insert(name) {
                    return Err("audiocpp.tensor_names must be nonempty and unique".into());
                }
                tensor.name.clone_from(name);
            }
        }

        let alignment = metadata
            .iter()
            .find(|(k, _)| k == "general.alignment")
            .and_then(|(_, v)| v.to_u64())
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);
        if alignment == 0 {
            return Err("GGUF alignment must be nonzero".into());
        }
        let alignment = usize::try_from(alignment)
            .map_err(|_| "GGUF alignment does not fit usize".to_string())?;

        let data_offset = reader.pos();
        let remainder = data_offset % alignment;
        let padded_data_offset = if remainder == 0 {
            data_offset
        } else {
            data_offset
                .checked_add(alignment - remainder)
                .ok_or_else(|| "GGUF data offset overflow".to_string())?
        };

        for tensor in &tensors {
            let offset = usize::try_from(tensor.offset)
                .map_err(|_| format!("tensor {} offset does not fit usize", tensor.name))?;
            let nbytes = usize::try_from(
                tensor
                    .checked_nbytes()
                    .ok_or_else(|| format!("invalid tensor shape: {}", tensor.name))?,
            )
            .map_err(|_| format!("tensor {} byte size does not fit usize", tensor.name))?;
            let end = padded_data_offset
                .checked_add(offset)
                .and_then(|start| start.checked_add(nbytes))
                .ok_or_else(|| format!("tensor {} range overflow", tensor.name))?;
            if end > mmap.len() {
                return Err(format!("tensor {} exceeds GGUF data", tensor.name));
            }
        }

        Ok(Self {
            mmap: std::sync::Arc::new(mmap),
            version,
            alignment: alignment as u64,
            data_offset: padded_data_offset,
            metadata,
            tensors,
        })
    }

    pub fn n_tensors(&self) -> usize {
        self.tensors.len()
    }

    pub fn n_kv(&self) -> usize {
        self.metadata.len()
    }

    pub fn data_offset(&self) -> usize {
        self.data_offset
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn metadata_entries(&self) -> &[(String, MetaValue)] {
        &self.metadata
    }

    pub fn metadata(&self, key: &str) -> Option<&MetaValue> {
        for (k, v) in &self.metadata {
            if k == key {
                return Some(v);
            }
        }
        None
    }

    pub fn metadata_keys(&self) -> impl Iterator<Item = &str> {
        self.metadata.iter().map(|(k, _)| k.as_str())
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        for t in &self.tensors {
            if t.name == name {
                return Some(t);
            }
        }
        None
    }

    pub fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        self.tensor_slice_for_info(self.tensor_info(name)?)
    }

    fn tensor_slice_for_info(&self, tensor: &TensorInfo) -> Option<&[u8]> {
        let abs_offset = self
            .data_offset
            .checked_add(usize::try_from(tensor.offset).ok()?)?;
        let nbytes = usize::try_from(tensor.checked_nbytes()?).ok()?;
        let end = abs_offset.checked_add(nbytes)?;
        self.mmap.get(abs_offset..end)
    }

    pub fn model_config(&self) -> Result<ModelConfig, String> {
        model_config_from_source(self)
    }
}

pub fn model_config_from_source<S: TensorSource + ?Sized>(
    source: &S,
) -> Result<ModelConfig, String> {
    let arch = source
        .metadata("general.architecture")
        .and_then(MetaValue::to_string_val)
        .unwrap_or_default();
    let prefix: &str = if arch == "hunyuan-dense" {
        "hunyuan-dense"
    } else {
        &arch
    };
    if !matches!(
        prefix,
        "qwen2"
            | "mage_vl"
            | "qwen2vl"
            | "qwen3"
            | "qwen3moe"
            | "minimind2moe"
            | "qwen3vl"
            | "qwen3vlmoe"
            | "edgeinstant"
            | "qwen35"
            | "qwen35moe"
            | "qwen4exp"
            | "thx02"
            | "edge0"
            | "sensenova_loop"
            | "ace_music"
            | "qwen3tts"
            | "llama"
            | "exaone"
            | "k2-horizon"
            | "granite"
            | "hunyuan-dense"
            | "hy_v3"
            | "pig"
            | "lfm2"
            | "lfm2moe"
            | "lfm3"
            | "aion_instruct"
            | "xing4_0"
            | "nanbeige"
            | "nemotron_h"
            | "nemotron_h_moe"
            | "falcon-h1"
            | "phi3"
            | "glm4"
            | "gemma-embedding"
            | "gemma2"
            | "bert"
            | "jina-bert-v2"
            | "nomic-bert"
            | "nomic-bert-moe"
            | "mistral3"
            | "ernie_image"
            | "audiocpp"
            | "mellum"
            | "dory"
    ) {
        return Err(format!("Unsupported architecture: {arch}"));
    }

    // Pig (Z-Image) uses default config since it doesn't have standard LLM metadata
    if arch == "pig" {
        return Ok(ModelConfig {
            n_embd: 1024,
            n_layer: 30,
            n_head: 16,
            n_head_kv: 16,
            n_embd_head: 64,
            n_ff: 4096,
            n_ctx: 512,
            vocab_size: 0,
            rope_freq_base: 0.0,
            norm_eps: 1e-5,
        });
    }
    // ERNIE-Image / ERNIE-Image-Turbo DiT uses default config too: it's a
    // diffusion model whose GGUF metadata only carries general.architecture
    // = "ernie_image" (see stable-diffusion.cpp @ de298c2). The pipeline
    // loads its own config from the tensor inventory.
    // Note: the unsloth GGUF export mis-tags architecture as "wan", so we
    // fall back to tensor-name detection when the arch key is missing or
    // mismatched.
    let ernie_image_by_arch = arch == "ernie_image";
    let ernie_image_by_tensor = source
        .tensor_info("layers.0.self_attention.to_q.weight")
        .is_some()
        && source.tensor_info("text_proj.weight").is_some();
    if ernie_image_by_arch || ernie_image_by_tensor {
        return Ok(ModelConfig {
            n_embd: 4096,
            n_layer: 36,
            n_head: 32,
            n_head_kv: 32,
            n_embd_head: 128,
            n_ff: 12288,
            n_ctx: 0,
            vocab_size: 0,
            rope_freq_base: 0.0,
            norm_eps: 1e-6,
        });
    }
    // AuK / audiocpp arch (1.5B Flux2Edit audio DiT). Detection is by
    // tensor-name presence since the GGUF mis-tags arch as "audiocpp".
    let auk_by_arch = arch == "audiocpp";
    let auk_by_tensor = source
        .tensor_info("transformer.transformer_blocks.0.attn_norm_x.linear.weight")
        .is_some()
        && source
            .tensor_info("transformer.single_transformer_blocks.0.attn_norm.linear.weight")
            .is_some()
        && source
            .tensor_info("transformer.audio_embed.linear.weight")
            .is_some();
    if auk_by_arch || auk_by_tensor {
        return Ok(ModelConfig {
            n_embd: 1536,
            n_layer: 10,
            n_head: 24,
            n_head_kv: 24,
            n_embd_head: 64,
            // n_ff = packed gate+up (6144) + down (3072) summed = 9216
            n_ff: 9216,
            n_ctx: 0,
            vocab_size: 0,
            rope_freq_base: 0.0,
            norm_eps: 1e-6,
        });
    }
    // Nemotron-3 Nano is a hybrid Mamba-Transformer; n_head / n_ff /
    // n_head_kv are per-layer arrays that the trunk reads directly. We
    // hand back a placeholder ModelConfig so the generic loader can pass
    // through; the trunk's own config loader (see models::nemotron_h)
    // re-reads the metadata with array awareness.
    //
    // `nemotron_h_moe` is the 30B-A3B mixture-of-experts variant; it
    // shares the trunk and only differs in the metadata prefix (GGUF
    // namespaces every architecture-specific key under the architecture
    // name) and in the expert metadata the trunk reads separately.
    if arch == "nemotron_h" || arch == "nemotron_h_moe" {
        let n_embd = source
            .metadata(&format!("{arch}.embedding_length"))
            .and_then(MetaValue::to_u64)
            .map(|v| v as usize)
            .unwrap_or(0);
        let n_layer = source
            .metadata(&format!("{arch}.block_count"))
            .and_then(MetaValue::to_u64)
            .map(|v| v as usize)
            .unwrap_or(0);
        let vocab_size = source
            .metadata("tokenizer.ggml.tokens")
            .and_then(MetaValue::to_arr)
            .map(Vec::len)
            .unwrap_or(0);
        let n_ctx = source
            .metadata(&format!("{arch}.context_length"))
            .and_then(MetaValue::to_u64)
            .map(|v| v as usize)
            .unwrap_or(0);
        return Ok(ModelConfig {
            n_embd,
            n_layer,
            n_head: 0,
            n_head_kv: 0,
            n_embd_head: 0,
            n_ff: 0,
            n_ctx,
            vocab_size,
            rope_freq_base: 0.0,
            norm_eps: 1e-5,
        });
    }
    if arch == "dory" {
        let n_embd = source
            .metadata("dory.embedding_length")
            .and_then(MetaValue::to_u64)
            .map(|v| v as usize)
            .unwrap_or(0);
        let n_layer = source
            .metadata("dory.block_count")
            .and_then(MetaValue::to_u64)
            .map(|v| v as usize)
            .unwrap_or(0);
        let vocab_size = source
            .metadata("tokenizer.ggml.tokens")
            .and_then(MetaValue::to_arr)
            .map(Vec::len)
            .unwrap_or(0);
        let n_ctx = source
            .metadata("dory.context_length")
            .and_then(MetaValue::to_u64)
            .map(|v| v as usize)
            .unwrap_or(0);
        return Ok(ModelConfig {
            n_embd,
            n_layer,
            n_head: 0,
            n_head_kv: 0,
            n_embd_head: 0,
            n_ff: 0,
            n_ctx,
            vocab_size,
            rope_freq_base: 0.0,
            norm_eps: 1e-6,
        });
    }
    // Falcon-H1 declares key/value lengths (128) that differ from
    // n_embd / n_head (which would give 256); the trunk re-reads the
    // metadata via `models::falcon_h1::FalconH1Config`, but the generic
    // ModelConfig must still carry the true head dims.
    if arch == "falcon-h1" {
        let meta_usize = |key: &str| -> usize {
            source
                .metadata(key)
                .and_then(MetaValue::to_u64)
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(0)
        };
        let n_embd = meta_usize("falcon-h1.embedding_length");
        return Ok(ModelConfig {
            n_embd,
            n_layer: meta_usize("falcon-h1.block_count"),
            n_head: meta_usize("falcon-h1.attention.head_count"),
            n_head_kv: meta_usize("falcon-h1.attention.head_count_kv"),
            n_embd_head: meta_usize("falcon-h1.attention.key_length"),
            n_ff: meta_usize("falcon-h1.feed_forward_length"),
            n_ctx: meta_usize("falcon-h1.context_length"),
            vocab_size: source
                .metadata("tokenizer.ggml.tokens")
                .and_then(MetaValue::to_arr)
                .map(Vec::len)
                .unwrap_or(0),
            rope_freq_base: source
                .metadata("falcon-h1.rope.freq_base")
                .and_then(MetaValue::to_f64)
                .map(|v| v as f32)
                .unwrap_or(10_000.0),
            norm_eps: source
                .metadata("falcon-h1.attention.layer_norm_rms_epsilon")
                .and_then(MetaValue::to_f64)
                .map(|v| v as f32)
                .unwrap_or(1e-5),
        });
    }
    let get_u64 = |key: &str| -> Result<u64, String> {
        source
            .metadata(key)
            .and_then(MetaValue::to_u64)
            .ok_or_else(|| format!("Missing metadata: {key}"))
    };
    let get_f64 = |key: &str| -> Result<f64, String> {
        source
            .metadata(key)
            .and_then(MetaValue::to_f64)
            .ok_or_else(|| format!("Missing metadata: {key}"))
    };
    let get_f64_opt = |key: &str, default: f64| -> Result<f64, String> {
        Ok(source
            .metadata(key)
            .and_then(MetaValue::to_f64)
            .unwrap_or(default))
    };
    let n_embd = usize::try_from(get_u64(&format!("{prefix}.embedding_length"))?)
        .map_err(|_| format!("{prefix}.embedding_length does not fit usize"))?;
    let n_head = usize::try_from(get_u64(&format!("{prefix}.attention.head_count"))?)
        .map_err(|_| format!("{prefix}.attention.head_count does not fit usize"))?;
    let as_usize = |key: String| -> Result<usize, String> {
        usize::try_from(get_u64(&key)?).map_err(|_| format!("{key} does not fit usize"))
    };
    let n_embd_head = if arch == "qwen35"
        || arch == "qwen35moe"
        || arch == "qwen4exp"
        || arch == "thx02"
        || arch == "edgeinstant"
        || arch == "edge0"
        || arch == "sensenova_loop"
        || arch == "ace_music"
        || arch == "nanbeige"
        || arch == "mellum"
        || arch == "hy_v3"
        || arch == "aion_instruct"
    {
        if n_head == 0 {
            return Err(format!(
                "Invalid {prefix} head shape: embedding_length={n_embd}, head_count={n_head}"
            ));
        }
        let head_dim = as_usize(format!("{prefix}.attention.key_length"))?;
        if head_dim == 0 {
            return Err(format!("Invalid {prefix}.attention.key_length: 0"));
        }
        head_dim
    } else {
        if n_head == 0 || n_embd % n_head != 0 {
            return Err(format!(
                "Invalid {prefix} head shape: embedding_length={n_embd}, head_count={n_head}"
            ));
        }
        n_embd / n_head
    };

    Ok(ModelConfig {
        n_embd,
        n_layer: as_usize(format!("{prefix}.block_count"))?,
        n_head,
        n_head_kv: if arch == "lfm2" || arch == "lfm2moe" {
            // LFM2-family stores head_count_kv as a per-layer array; the
            // attention layers (kv=8) are the ones that matter for
            // ModelConfig defaults. The model trunks read their own
            // head_count_kv array for per-layer dispatch.
            8
        } else if arch == "lfm3" {
            // LFM3 stores a per-layer array; use the first attention entry
            // for the generic config while the LFM3 trunk keeps the full
            // array for recurrent/attention dispatch.
            source
                .metadata("lfm3.attention.head_count_kv")
                .and_then(MetaValue::to_arr)
                .and_then(|values| {
                    values
                        .iter()
                        .filter_map(MetaValue::to_u64)
                        .find(|&value| value > 0)
                })
                .unwrap_or(0) as usize
        } else if arch == "granite" {
            // Granite stores head_count_kv as a per-layer array (all values
            // are identical for the dense variant). Read the first entry.
            let kv_key = format!("{prefix}.attention.head_count_kv");
            match source.metadata(&kv_key).and_then(MetaValue::to_u64) {
                Some(v) => usize::try_from(v).unwrap_or(0),
                None => match source.metadata(&kv_key).and_then(MetaValue::to_arr) {
                    Some(arr) => arr
                        .first()
                        .and_then(MetaValue::to_u64)
                        .map(|v| v as usize)
                        .unwrap_or(0),
                    None => 0,
                },
            }
        } else if arch == "bert"
            || arch == "jina-bert-v2"
            || arch == "nomic-bert"
            || arch == "nomic-bert-moe"
        {
            // Standard BERT is plain multi-head attention with no GQA, so the
            // converted GGUF omits `attention.head_count_kv` entirely
            // (`references/llama.cpp/src/models/bert.cpp` reads n_embd_gqa as
            // n_embd). Fall back to head_count when the key is absent.
            as_usize(format!("{prefix}.attention.head_count_kv")).unwrap_or_else(|_| n_head)
        } else {
            as_usize(format!("{prefix}.attention.head_count_kv"))?
        },
        n_embd_head,
        // A MoE tower has no dense FFN, so `feed_forward_length` is absent and
        // the width lives in `expert_feed_forward_length` instead. Fall back to
        // that so the shared config struct stays usable for the MoE arch; the
        // dense path never reads it.
        n_ff: match as_usize(format!("{prefix}.feed_forward_length")) {
            Ok(value) => value,
            Err(error) => match as_usize(format!("{prefix}.expert_feed_forward_length")) {
                Ok(value) => value,
                Err(_) => return Err(error),
            },
        },
        n_ctx: as_usize(format!("{prefix}.context_length"))?,
        vocab_size: match get_u64(&format!("{prefix}.vocab_size")) {
            Ok(value) => usize::try_from(value)
                .map_err(|_| format!("{prefix}.vocab_size does not fit usize"))?,
            Err(_) => source
                .metadata("tokenizer.ggml.tokens")
                .and_then(MetaValue::to_arr)
                .map(Vec::len)
                .unwrap_or(0),
        },
        rope_freq_base: {
            // Per-arch rope.freq_base defaults. The loader uses 1e6
            // as a fallback for any arch that omits the metadata,
            // but Gemma-2 actually trains with `freq_base = 10000.0`
            // (HF `google/gemma-2-2b` config) and ships no
            // `*.rope.freq_base` key in the GGUF — using 1e6 would
            // silently produce garbage rotations. Hardcode the
            // Gemma-2 default here; every other arch falls through
            // to 1e6 unchanged.
            let default = if prefix == "gemma2" {
                10_000.0
            } else {
                1_000_000.0
            };
            get_f64_opt(&format!("{prefix}.rope.freq_base"), default)? as f32
        },
        norm_eps: get_f64(&format!("{prefix}.attention.layer_norm_epsilon"))
            .or_else(|_| get_f64(&format!("{prefix}.attention.layer_norm_rms_epsilon")))
            .unwrap_or(1e-12) as f32,
    })
}

impl TensorSource for GGUFLoader {
    fn mapped_file(&self) -> Option<std::sync::Arc<Mmap>> {
        Some(std::sync::Arc::clone(&self.mmap))
    }

    fn metadata(&self, key: &str) -> Option<&MetaValue> {
        GGUFLoader::metadata(self, key)
    }

    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        GGUFLoader::tensor_info(self, name)
    }

    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        GGUFLoader::tensor_slice(self, name)
    }
}

/// Architecture-specific knobs derived from `general.architecture` for the
/// Qwen3 model family (Qwen2/Qwen3/Qwen3-VL/Qwen3.5/LLaMA/Hunyuan-Dense).
///
/// Phase 4c: extracted from `models::qwen3::base::Qwen3Config::from_source` so that
/// architecture dispatch lives next to the GGUF metadata it interprets, rather
/// than inside a model implementation that historically knew too much about
/// other architectures.
pub struct Qwen3ArchKnobs {
    /// Canonical architecture name (`"qwen3"`, `"qwen3vl"`, ...).
    pub arch: String,
    /// Whether per-head Q/K RMSNorm is applied.
    pub has_qk_norm: bool,
    /// Whether the attention projections carry per-output Q/K/V bias rows.
    pub has_qkv_bias: bool,
    /// Multi-modal rope sections for Qwen3-VL. `None` means Neox rope.
    /// Callers using the Interleaved variant must combine these sections
    /// with the model's `n_embd_head_k` to build the final rope flavor.
    pub rope_sections: Option<[i32; 4]>,
    /// Optional whitelist of acceptable dimensional configurations per arch.
    /// `None` means any configuration derived from `model_config_from_source`
    /// is accepted (e.g. Qwen3 base).
    pub allowed_dimensions: Option<Qwen3AllowedDimensions>,
    /// Optional routed FFN configuration for MoE variants sharing this trunk.
    pub moe: Option<Qwen3MoeConfig>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen3MoeConfig {
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_ffn: usize,
    pub shared_expert_ffn: usize,
}

/// Concrete dimensional constraints for an architecture whose variants are
/// not yet enumerated individually. When present, configs that do not match
/// are rejected — this surfaces the fact that we only support a fixed set of
/// model sizes for that architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen3AllowedDimensions {
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_embd_head_k: usize,
    pub n_embd_head_v: usize,
    pub n_ff: usize,
    pub n_ctx: usize,
    /// f32 stored as bits to avoid float-equality noise on cross-platform
    /// builds.
    pub norm_eps_bits: u32,
    pub freq_base_bits: u32,
}

/// The original Qwen3-VL main-model configuration
/// (1024-dim, 28-layer, 65 k context, 1e-6 / 1e6 RoPE base).
const KNOWN_QWEN3VL_DIMENSIONS: Qwen3AllowedDimensions = Qwen3AllowedDimensions {
    n_embd: 1024,
    n_layer: 28,
    n_head: 16,
    n_head_kv: 8,
    n_embd_head_k: 128,
    n_embd_head_v: 128,
    n_ff: 3072,
    n_ctx: 65_536,
    norm_eps_bits: 1e-6_f32.to_bits(),
    freq_base_bits: 1_000_000_f32.to_bits(),
};

const KNOWN_QWEN3VL_2B_DIMENSIONS: Qwen3AllowedDimensions = Qwen3AllowedDimensions {
    n_embd: 2048,
    n_layer: 28,
    n_head: 16,
    n_head_kv: 8,
    n_embd_head_k: 128,
    n_embd_head_v: 128,
    n_ff: 6144,
    n_ctx: 262_144,
    norm_eps_bits: 1e-6_f32.to_bits(),
    freq_base_bits: 5_000_000_f32.to_bits(),
};

/// `qwen3vl`-arch GGUF for the Qwen3-ASR-1.7B text tower -- the backbone of
/// `dots-studio/dots.scribe-mini` (`n_embd=2048, n_layer=28, n_head=16,
/// n_head_kv=8, head_dim=128, n_ff=6144`). It differs from the 2 B entry
/// above in two places: the context is 81 920 tokens (the upstream's
/// `max_position_embeddings`, which the checkpoint's own card quotes) and
/// the RoPE base is 1e6, not 5e6 -- so it needs its own entry rather than
/// a widening of the 2 B one.
const KNOWN_QWEN3VL_1_7B_DIMENSIONS: Qwen3AllowedDimensions = Qwen3AllowedDimensions {
    n_embd: 2048,
    n_layer: 28,
    n_head: 16,
    n_head_kv: 8,
    n_embd_head_k: 128,
    n_embd_head_v: 128,
    n_ff: 6144,
    n_ctx: 81_920,
    norm_eps_bits: 1e-6_f32.to_bits(),
    freq_base_bits: 1_000_000_f32.to_bits(),
};

/// `qwen3vl`-arch GGUF for `Qwen3-VL-4B-Instruct` (Qwen/Qwen3-VL-4B-Instruct-GGUF
/// Q4_K_M, SHA-256 not yet pinned). LLM backbone is the Qwen3-4B dense trunk
/// (`n_embd=2560, n_layer=36, n_head=32, n_head_kv=8, head_dim=128, n_ff=9728`),
/// frequency base `5_000_000.0`, norm epsilon `1e-6`, M-RoPE sections
/// `[24, 20, 20, 0]`. Note: Qwen3 deliberately has `n_embd_head != n_embd /
/// n_head` (here `32 * 128 = 4096 != 2560`) — there is an explicit output
/// projection that compresses back. Verified end-to-end 2026-10-01 (see
/// `tests/qwen3_vl_4b.rs`).
const KNOWN_QWEN3VL_4B_DIMENSIONS: Qwen3AllowedDimensions = Qwen3AllowedDimensions {
    n_embd: 2560,
    n_layer: 36,
    n_head: 32,
    n_head_kv: 8,
    n_embd_head_k: 128,
    n_embd_head_v: 128,
    n_ff: 9728,
    n_ctx: 262_144,
    norm_eps_bits: 1e-6_f32.to_bits(),
    freq_base_bits: 5_000_000_f32.to_bits(),
};

/// Released Qwen3-VL-8B text backbone used by Qwen-Image-2.1.
const KNOWN_QWEN3VL_8B_DIMENSIONS: Qwen3AllowedDimensions = Qwen3AllowedDimensions {
    n_embd: 4096,
    n_layer: 36,
    n_head: 32,
    n_head_kv: 8,
    n_embd_head_k: 128,
    n_embd_head_v: 128,
    n_ff: 12288,
    n_ctx: 262_144,
    norm_eps_bits: 1e-6_f32.to_bits(),
    freq_base_bits: 5_000_000_f32.to_bits(),
};

const KNOWN_QWEN3VL_32B_DIMENSIONS: Qwen3AllowedDimensions = Qwen3AllowedDimensions {
    n_embd: 5120,
    n_layer: 64,
    n_head: 64,
    n_head_kv: 8,
    n_embd_head_k: 128,
    n_embd_head_v: 128,
    n_ff: 25600,
    n_ctx: 262_144,
    norm_eps_bits: 1e-6_f32.to_bits(),
    freq_base_bits: 5_000_000_f32.to_bits(),
};

/// Resolve the Qwen3-family knobs from `general.architecture`.
///
/// This is the **single** place where architecture dispatch happens. It is
/// called by `models::qwen3::base::Qwen3Config::from_source` after
/// `model_config_from_source` has produced the dimension set; together they
/// replace the older `Qwen3Config::from_source` that hardcoded the arch list
/// inside the model file.
pub fn qwen3_arch_knobs<S: TensorSource + ?Sized>(source: &S) -> Result<Qwen3ArchKnobs, String> {
    let arch = source
        .metadata("general.architecture")
        .and_then(MetaValue::to_string_val)
        .ok_or_else(|| "Missing metadata: general.architecture".to_string())?
        .to_string();
    if !matches!(
        arch.as_str(),
        "qwen2"
            | "mage_vl"
            | "qwen2vl"
            | "qwen3"
            | "qwen3moe"
            | "minimind2moe"
            | "qwen3vl"
            | "qwen3vlmoe"
            | "qwen35"
            | "qwen35moe"
            | "qwen3tts"
            | "llama"
            | "hunyuan-dense"
            | "lfm2"
    ) {
        return Err(format!("Unsupported Qwen3-family architecture: {arch}"));
    }

    let has_qk_norm = matches!(
        arch.as_str(),
        "qwen3" | "qwen3moe" | "mage_vl" | "qwen3vl" | "qwen3vlmoe" | "hunyuan-dense" | "lfm2"
    );
    let has_qkv_bias = arch == "qwen2vl";

    let rope_sections = if matches!(arch.as_str(), "qwen2vl" | "qwen3vl" | "qwen3vlmoe") {
        let key = format!("{arch}.rope.dimension_sections");
        let sections = read_i32_array(source, &key)?;
        let expected = if arch == "qwen2vl" {
            [16, 24, 24, 0]
        } else {
            [24, 20, 20, 0]
        };
        if sections != expected {
            return Err(format!("Unsupported {key}: {sections:?}"));
        }
        Some(sections)
    } else {
        None
    };

    let allowed_dimensions = if arch == "qwen3vl" {
        Some(KNOWN_QWEN3VL_DIMENSIONS)
    } else if arch == "mage_vl" {
        Some(KNOWN_QWEN3VL_4B_DIMENSIONS)
    } else {
        None
    };

    let moe = if matches!(arch.as_str(), "qwen3moe" | "minimind2moe" | "qwen3vlmoe") {
        let get = |name: &str| -> Result<usize, String> {
            let key = format!("{arch}.{name}");
            source
                .metadata(&key)
                .and_then(MetaValue::to_u64)
                .and_then(|value| usize::try_from(value).ok())
                .filter(|value| *value > 0)
                .ok_or_else(|| format!("Missing or invalid metadata: {key}"))
        };
        Some(Qwen3MoeConfig {
            expert_count: get("expert_count")?,
            expert_used_count: get("expert_used_count")?,
            expert_ffn: get("expert_feed_forward_length")?,
            shared_expert_ffn: source
                .metadata(&format!("{arch}.expert_shared_feed_forward_length"))
                .and_then(MetaValue::to_u64)
                .and_then(|value| usize::try_from(value).ok())
                .unwrap_or(0),
        })
    } else {
        None
    };

    Ok(Qwen3ArchKnobs {
        arch,
        has_qk_norm,
        has_qkv_bias,
        rope_sections,
        allowed_dimensions,
        moe,
    })
}

/// Read an `[i32; 4]` array from a GGUF metadata key.
pub(crate) fn read_i32_array<S: TensorSource + ?Sized>(
    source: &S,
    key: &str,
) -> Result<[i32; 4], String> {
    let value = source
        .metadata(key)
        .ok_or_else(|| format!("Missing metadata: {key}"))?;
    let MetaValue::Array(_, items) = value else {
        return Err(format!("{key} is not an array"));
    };
    if items.len() != 4 {
        return Err(format!("{key} expected 4 entries, got {}", items.len()));
    }
    let mut out = [0i32; 4];
    for (i, item) in items.iter().enumerate() {
        out[i] = item
            .to_u64()
            .ok_or_else(|| format!("{key}[{i}] is not an integer"))? as i32;
    }
    Ok(out)
}

/// Load a quantized weight tensor as a `Weight<'static>` by extending
/// the tensor's byte slice lifetime via `unsafe transmute`.
///
/// **Safety contract**: the caller must guarantee that `source` (or the
/// underlying `Arc<dyn TensorSource>` that owns the GGUF bytes) outlives
/// every `Weight<'static>` returned by this function. In practice this
/// is enforced by `Arc`-keeping model objects: `Qwen3Model`,
/// `LlamaModel`-like structs, and `SparkModel` all hold an
/// `Arc<dyn TensorSource>` for their full lifetime, so the bytes can
/// never be unmapped underneath the weight slice.
///
/// F32 is the one format with an ownership escape hatch: when
/// [`TensorSource::borrowed_static_f32_weights`] is false (the default),
/// the tensor is decoded into an owned buffer and the returned weight may
/// outlive `source`. Every other format always borrows, so the contract
/// above applies to them unconditionally.
///
/// Panics if the tensor is missing — this indicates a malformed GGUF,
/// not a recoverable runtime condition.
pub fn load_static_weight(
    source: &dyn TensorSource,
    name: &str,
    rows: usize,
    cols: usize,
) -> Weight<'static> {
    let bytes = source
        .tensor_slice(name)
        .unwrap_or_else(|| panic!("tensor {name} not found"));
    let info = source
        .tensor_info(name)
        .unwrap_or_else(|| panic!("tensor info {name} not found"));
    let ggml_type = info.ggml_type;
    if ggml_type == GGMLType::F32 {
        if source.borrowed_static_f32_weights() {
            // SAFETY: the source opts into keeping this payload alive for the
            // weight's lifetime (`borrowed_static_f32_weights`).
            let bytes_static: &'static [u8] = unsafe { std::mem::transmute(bytes) };
            // The bytes-only kernel borrows the payload and reads it as
            // `f32`, so the source has to keep it 4-byte aligned.
            if bytes_static.as_ptr() as usize % 4 != 0 {
                panic!("invalid F32 matrix {name}: tensor data is not 4-byte aligned");
            }
            return Weight::from_f32_bytes(bytes_static, rows, cols)
                .unwrap_or_else(|| panic!("invalid F32 matrix {name}: {rows}x{cols}"));
        }
        // The source does not promise to outlive the weight, so extending the
        // slice lifetime would be unsound. Decode into owned storage; the
        // bytes-only kernel borrows its payload and would otherwise read freed
        // memory once the source is dropped.
        let expected = rows
            .checked_mul(cols)
            .and_then(|elements| elements.checked_mul(4));
        if expected != Some(bytes.len()) {
            panic!("invalid F32 matrix {name}: {rows}x{cols}");
        }
        let data: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        return Weight::from_quantized(QuantizedTensor::F32 {
            data,
            n_in: rows,
            n_out: cols,
        });
    }
    // SAFETY: see the function-level docstring. The caller (a model struct
    // holding an Arc to the TensorSource) guarantees the source outlives
    // every returned weight.
    let bytes_static: &'static [u8] = unsafe { std::mem::transmute(bytes) };
    Weight::from_quantized(QuantizedTensor::from_bytes(
        bytes_static,
        ggml_type,
        rows,
        cols,
    ))
}

/// Check that the supplied dimensions match the allowed whitelist. Returns
/// `Ok(())` if `allowed` is `None` or if the values all match.
pub(crate) fn check_qwen3_allowed_dimensions(
    allowed: Qwen3AllowedDimensions,
    config: &crate::core::traits::ModelConfig,
    n_embd_head_k: usize,
    n_embd_head_v: usize,
) -> Result<(), String> {
    let matches = |allowed: Qwen3AllowedDimensions| {
        config.n_embd == allowed.n_embd
            && config.n_layer == allowed.n_layer
            && config.n_head == allowed.n_head
            && config.n_head_kv == allowed.n_head_kv
            && n_embd_head_k == allowed.n_embd_head_k
            && n_embd_head_v == allowed.n_embd_head_v
            && config.n_ff == allowed.n_ff
            && config.n_ctx == allowed.n_ctx
            && config.norm_eps.to_bits() == allowed.norm_eps_bits
            && config.rope_freq_base.to_bits() == allowed.freq_base_bits
    };
    if matches(allowed)
        || (allowed == KNOWN_QWEN3VL_DIMENSIONS && matches(KNOWN_QWEN3VL_2B_DIMENSIONS))
        || (allowed == KNOWN_QWEN3VL_DIMENSIONS && matches(KNOWN_QWEN3VL_4B_DIMENSIONS))
        || (allowed == KNOWN_QWEN3VL_2B_DIMENSIONS && matches(KNOWN_QWEN3VL_4B_DIMENSIONS))
        || (allowed == KNOWN_QWEN3VL_DIMENSIONS && matches(KNOWN_QWEN3VL_8B_DIMENSIONS))
        || (allowed == KNOWN_QWEN3VL_DIMENSIONS && matches(KNOWN_QWEN3VL_32B_DIMENSIONS))
        || (allowed == KNOWN_QWEN3VL_DIMENSIONS && matches(KNOWN_QWEN3VL_1_7B_DIMENSIONS))
        || (allowed == KNOWN_QWEN3VL_2B_DIMENSIONS && matches(KNOWN_QWEN3VL_1_7B_DIMENSIONS))
    {
        Ok(())
    } else {
        Err(format!(
            "Unsupported main-model configuration: expected {:?}, got n_embd={} n_layer={} n_head={} n_head_kv={} n_embd_head_k={} n_embd_head_v={} n_ff={} n_ctx={} norm_eps={} freq_base={}",
            allowed,
            config.n_embd,
            config.n_layer,
            config.n_head,
            config.n_head_kv,
            n_embd_head_k,
            n_embd_head_v,
            config.n_ff,
            config.n_ctx,
            config.norm_eps,
            config.rope_freq_base
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_f32_weight_borrows_aligned_source_and_preserves_matmul() {
        struct FloatSource {
            info: TensorInfo,
            values: Vec<f32>,
            borrow: bool,
        }
        impl TensorSource for FloatSource {
            fn metadata(&self, _: &str) -> Option<&MetaValue> {
                None
            }
            fn tensor_info(&self, _: &str) -> Option<&TensorInfo> {
                Some(&self.info)
            }
            fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
                Some(bytemuck::cast_slice(&self.values))
            }
            fn borrowed_static_f32_weights(&self) -> bool {
                self.borrow
            }
        }
        let mut source = FloatSource {
            info: TensorInfo {
                name: "weight".into(),
                dims: vec![3, 2],
                ggml_type: GGMLType::F32,
                offset: 0,
            },
            values: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            borrow: true,
        };
        let weight = load_static_weight(&source, "weight", 3, 2);
        if cfg!(target_endian = "little") {
            assert_eq!(
                weight.kernel.weight_bytes().unwrap().as_ptr(),
                source.values.as_ptr().cast::<u8>()
            );
        }
        assert_eq!(weight.matmul(&[1.0, 2.0, 3.0]), [14.0, 32.0]);
        drop(weight);
        source.borrow = false;
        let owned = load_static_weight(&source, "weight", 3, 2);
        assert_ne!(
            owned.kernel.weight_bytes().unwrap().as_ptr(),
            source.values.as_ptr().cast::<u8>()
        );
        drop(source);
        assert_eq!(owned.matmul(&[1.0, 2.0, 3.0]), [14.0, 32.0]);
    }

    /// The owned path validates the payload length before decoding, matching
    /// `Weight::from_f32_bytes` on the borrow path.
    #[test]
    #[should_panic(expected = "invalid F32 matrix weight: 3x2")]
    fn static_f32_weight_rejects_a_payload_that_does_not_match_the_shape() {
        struct ShortSource {
            info: TensorInfo,
            values: Vec<f32>,
        }
        impl TensorSource for ShortSource {
            fn metadata(&self, _: &str) -> Option<&MetaValue> {
                None
            }
            fn tensor_info(&self, _: &str) -> Option<&TensorInfo> {
                Some(&self.info)
            }
            fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
                Some(bytemuck::cast_slice(&self.values))
            }
        }
        let source = ShortSource {
            info: TensorInfo {
                name: "weight".into(),
                dims: vec![3, 2],
                ggml_type: GGMLType::F32,
                offset: 0,
            },
            values: vec![1.0; 5],
        };
        let _ = load_static_weight(&source, "weight", 3, 2);
    }
    use crate::core::tensor::{GGMLType, MetaValueType, TensorInfo, TensorSource};

    fn push_u8(buf: &mut Vec<u8>, v: u8) {
        buf.push(v);
    }
    fn push_u16(buf: &mut Vec<u8>, v: u16) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_i16(buf: &mut Vec<u8>, v: i16) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_i32(buf: &mut Vec<u8>, v: i32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_u64(buf: &mut Vec<u8>, v: u64) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_i64(buf: &mut Vec<u8>, v: i64) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_f32(buf: &mut Vec<u8>, v: f32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_f64(buf: &mut Vec<u8>, v: f64) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        push_u64(buf, s.len() as u64);
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv(
        buf: &mut Vec<u8>,
        key: &str,
        vtype: MetaValueType,
        write_val: impl FnOnce(&mut Vec<u8>),
    ) {
        push_str(buf, key);
        push_i32(buf, vtype as i32);
        write_val(buf);
    }

    fn build_minimal_gguf() -> Vec<u8> {
        let mut b = Vec::new();
        push_u32(&mut b, u32::from_le_bytes(*b"GGUF"));
        push_u32(&mut b, 3);
        push_u64(&mut b, 2);
        push_u64(&mut b, 11);

        push_kv(&mut b, "general.architecture", MetaValueType::String, |b| {
            push_str(b, "qwen2")
        });
        push_kv(
            &mut b,
            "qwen2.embedding_length",
            MetaValueType::Uint32,
            |b| push_u32(b, 1024),
        );
        push_kv(&mut b, "qwen2.block_count", MetaValueType::Uint32, |b| {
            push_u32(b, 24)
        });
        push_kv(
            &mut b,
            "qwen2.attention.head_count",
            MetaValueType::Uint32,
            |b| push_u32(b, 16),
        );
        push_kv(&mut b, "general.alignment", MetaValueType::Uint64, |b| {
            push_u64(b, 32)
        });
        push_kv(
            &mut b,
            "qwen2.attention.head_count_kv",
            MetaValueType::Uint32,
            |b| push_u32(b, 16),
        );
        push_kv(
            &mut b,
            "qwen2.feed_forward_length",
            MetaValueType::Uint32,
            |b| push_u32(b, 2816),
        );
        push_kv(&mut b, "qwen2.context_length", MetaValueType::Uint32, |b| {
            push_u32(b, 4096)
        });
        push_kv(&mut b, "qwen2.vocab_size", MetaValueType::Uint32, |b| {
            push_u32(b, 151936)
        });
        push_kv(
            &mut b,
            "qwen2.rope.freq_base",
            MetaValueType::Float32,
            |b| push_f32(b, 1_000_000.0),
        );
        push_kv(
            &mut b,
            "qwen2.attention.layer_norm_rms_epsilon",
            MetaValueType::Float32,
            |b| push_f32(b, 1e-6),
        );

        push_str(&mut b, "token_embd.weight");
        push_u32(&mut b, 2);
        push_u64(&mut b, 1024);
        push_u64(&mut b, 151936);
        push_i32(&mut b, GGMLType::Q4K as i32);
        push_u64(&mut b, 0);

        push_str(&mut b, "blk.0.attn_q.weight");
        push_u32(&mut b, 2);
        push_u64(&mut b, 1024);
        push_u64(&mut b, 1024);
        push_i32(&mut b, GGMLType::Q4K as i32);
        let embd_nbytes = GGMLType::Q4K.nbytes(1024 * 151936);
        let padded = ((embd_nbytes as u64 + 31) / 32 * 32) as u64;
        push_u64(&mut b, padded);

        while b.len() % 32 != 0 {
            b.push(0);
        }
        let data_start = b.len();
        let total_data = padded as usize + GGMLType::Q4K.nbytes(1024 * 1024);
        b.resize(data_start + total_data, 0xAB);
        b
    }

    fn build_all_meta_types_gguf() -> Vec<u8> {
        let mut b = Vec::new();
        push_u32(&mut b, u32::from_le_bytes(*b"GGUF"));
        push_u32(&mut b, 3);
        push_u64(&mut b, 0);
        push_u64(&mut b, 13);

        push_kv(&mut b, "test.uint8", MetaValueType::Uint8, |b| {
            push_u8(b, 42)
        });
        push_kv(&mut b, "test.int8", MetaValueType::Int8, |b| {
            push_u8(b, (-1i8) as u8)
        });
        push_kv(&mut b, "test.uint16", MetaValueType::Uint16, |b| {
            push_u16(b, 1000)
        });
        push_kv(&mut b, "test.int16", MetaValueType::Int16, |b| {
            push_i16(b, -100)
        });
        push_kv(&mut b, "test.uint32", MetaValueType::Uint32, |b| {
            push_u32(b, 1024)
        });
        push_kv(&mut b, "test.int32", MetaValueType::Int32, |b| {
            push_i32(b, -24)
        });
        push_kv(&mut b, "test.float32", MetaValueType::Float32, |b| {
            push_f32(b, 3.14)
        });
        push_kv(&mut b, "test.bool", MetaValueType::Bool, |b| push_u8(b, 1));
        push_kv(&mut b, "test.string", MetaValueType::String, |b| {
            push_str(b, "hello")
        });
        push_kv(&mut b, "test.uint64", MetaValueType::Uint64, |b| {
            push_u64(b, 999999)
        });
        push_kv(&mut b, "test.int64", MetaValueType::Int64, |b| {
            push_i64(b, -123456)
        });
        push_kv(&mut b, "test.float64", MetaValueType::Float64, |b| {
            push_f64(b, 2.71828)
        });
        push_kv(&mut b, "test.array", MetaValueType::Array, |b| {
            push_i32(b, MetaValueType::Uint32 as i32);
            push_u64(b, 3);
            push_u32(b, 10);
            push_u32(b, 20);
            push_u32(b, 30);
        });

        while b.len() % 32 != 0 {
            b.push(0);
        }
        b
    }

    static COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    fn parse_temp(data: &[u8]) -> Result<GGUFLoader, String> {
        let dir = std::env::temp_dir().join("rust_model_inference_test");
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = dir.join(format!("test_{}_{}.gguf", std::process::id(), id));
        std::fs::write(&path, data).map_err(|e| e.to_string())?;
        GGUFLoader::from_file(path.to_str().unwrap())
    }

    #[test]
    fn audiocpp_logical_names_preserve_tensor_offsets_and_reject_bad_maps() {
        let encoded = |names: &[&str]| {
            let mut b = Vec::new();
            push_u32(&mut b, u32::from_le_bytes(*b"GGUF"));
            push_u32(&mut b, 3);
            push_u64(&mut b, 2);
            push_u64(&mut b, 1);
            push_kv(&mut b, "audiocpp.tensor_names", MetaValueType::Array, |b| {
                push_i32(b, MetaValueType::String as i32);
                push_u64(b, names.len() as u64);
                for name in names {
                    push_str(b, name);
                }
            });
            for (name, offset) in [("_audiocpp.0", 0), ("short", 4)] {
                push_str(&mut b, name);
                push_u32(&mut b, 1);
                push_u64(&mut b, 1);
                push_i32(&mut b, GGMLType::F32 as i32);
                push_u64(&mut b, offset);
            }
            while b.len() % 32 != 0 {
                b.push(0);
            }
            push_f32(&mut b, 1.25);
            push_f32(&mut b, -2.5);
            b
        };
        let long = "transformer.single_transformer_blocks.19.attn_norm.linear.weight";
        let loader = parse_temp(&encoded(&[long, "short"])).unwrap();
        assert_eq!(loader.tensor_info(long).unwrap().offset, 0);
        assert_eq!(loader.tensor_info("short").unwrap().offset, 4);
        assert_eq!(loader.tensor_slice(long).unwrap(), &1.25f32.to_le_bytes());
        assert_eq!(
            loader.tensor_slice("short").unwrap(),
            &(-2.5f32).to_le_bytes()
        );
        assert_eq!(loader.tensor_slice(long).unwrap().as_ptr(), unsafe {
            loader.mmap.as_ptr().add(loader.data_offset)
        });
        for names in [&["short"][..], &["short", "short"][..], &["", "short"][..]] {
            assert!(parse_temp(&encoded(names))
                .unwrap_err()
                .contains("audiocpp.tensor_names"));
        }
    }

    #[test]
    fn trellis_type_ids_require_the_forks_version_marker() {
        let encoded = |version: Option<(MetaValueType, u32)>| {
            let mut b = Vec::new();
            b.extend_from_slice(b"GGUF");
            push_u32(&mut b, 3);
            push_u64(&mut b, 1);
            push_u64(&mut b, u64::from(version.is_some()));
            if let Some((ty, value)) = version {
                push_kv(&mut b, "trellis.version", ty, |b| push_u32(b, value));
            }
            push_str(&mut b, "w.weight");
            push_u32(&mut b, 2);
            push_u64(&mut b, 16);
            push_u64(&mut b, 16);
            push_i32(&mut b, 45);
            push_u64(&mut b, 0);
            b.resize(b.len().next_multiple_of(32) + 64, 0);
            b
        };
        for marker in [
            None,
            Some((MetaValueType::Int32, 1)),
            Some((MetaValueType::Uint32, 2)),
        ] {
            assert!(parse_temp(&encoded(marker))
                .unwrap_err()
                .contains("trellis.version"));
        }
        let loader = parse_temp(&encoded(Some((MetaValueType::Uint32, 1)))).unwrap();
        assert_eq!(loader.tensor_slice("w.weight").unwrap().len(), 64);
    }

    #[test]
    fn test_gguf_parse_minimal() {
        let data = build_minimal_gguf();
        let loader = parse_temp(&data).expect("parse minimal GGUF");

        assert_eq!(loader.version, 3);
        assert_eq!(loader.alignment, 32);
        assert_eq!(loader.n_tensors(), 2);
        assert_eq!(loader.n_kv(), 11);

        let arch = loader
            .metadata("general.architecture")
            .and_then(|v| v.to_string_val())
            .unwrap();
        assert_eq!(arch, "qwen2");
        assert_eq!(
            loader
                .metadata("qwen2.embedding_length")
                .and_then(|v| v.to_u64()),
            Some(1024)
        );
        assert_eq!(
            loader
                .metadata("qwen2.block_count")
                .and_then(|v| v.to_u64()),
            Some(24)
        );

        let ti0 = loader.tensor_info("token_embd.weight").expect("tensor 0");
        assert_eq!(ti0.dims, vec![1024, 151936]);
        assert_eq!(ti0.ggml_type, GGMLType::Q4K);
        assert_eq!(ti0.offset, 0);

        let ti1 = loader.tensor_info("blk.0.attn_q.weight").expect("tensor 1");
        assert_eq!(ti1.dims, vec![1024, 1024]);

        let s0 = loader.tensor_slice("token_embd.weight").expect("slice 0");
        assert_eq!(s0.len(), ti0.nbytes());
        let s1 = loader.tensor_slice("blk.0.attn_q.weight").expect("slice 1");
        assert_eq!(s1.len(), ti1.nbytes());
    }

    struct DelegatingSource<'a>(&'a GGUFLoader);

    impl TensorSource for DelegatingSource<'_> {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            self.0.metadata(key)
        }

        fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
            self.0.tensor_info(name)
        }

        fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
            self.0.tensor_slice(name)
        }
    }

    #[test]
    fn model_config_and_linear_accept_a_tensor_source() {
        let loader = parse_temp(&build_minimal_gguf()).unwrap();
        let source = DelegatingSource(&loader);
        assert_eq!(source.model_config().unwrap().n_embd, 1024);
        assert!(crate::ops::linear::QuantizedLinear::from_source(
            &source,
            "blk.0.attn_q.weight",
            None,
            1024,
            1024,
            "attn_q",
        )
        .is_some());
    }

    #[derive(Default)]
    struct MapTensorSource {
        metadata: std::collections::HashMap<String, MetaValue>,
        tensors: std::collections::HashMap<String, TensorInfo>,
    }

    impl TensorSource for MapTensorSource {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            self.metadata.get(key)
        }

        fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
            self.tensors.get(name)
        }

        fn tensor_slice(&self, _name: &str) -> Option<&[u8]> {
            None
        }
    }

    #[test]
    fn k2_horizon_uses_its_metadata_prefix() {
        let metadata = std::collections::HashMap::from([
            (
                "general.architecture".into(),
                MetaValue::String("k2-horizon".into()),
            ),
            (
                "k2-horizon.embedding_length".into(),
                MetaValue::Uint32(4096),
            ),
            ("k2-horizon.block_count".into(), MetaValue::Uint32(36)),
            (
                "k2-horizon.attention.head_count".into(),
                MetaValue::Uint32(32),
            ),
            (
                "k2-horizon.attention.head_count_kv".into(),
                MetaValue::Uint32(8),
            ),
            (
                "k2-horizon.feed_forward_length".into(),
                MetaValue::Uint32(12288),
            ),
            (
                "k2-horizon.context_length".into(),
                MetaValue::Uint32(524288),
            ),
            (
                "k2-horizon.rope.freq_base".into(),
                MetaValue::Float32(10_000_000.0),
            ),
            (
                "k2-horizon.attention.layer_norm_rms_epsilon".into(),
                MetaValue::Float32(1e-6),
            ),
            ("k2-horizon.vocab_size".into(), MetaValue::Uint32(250624)),
        ]);

        let config = model_config_from_source(&MapTensorSource {
            metadata,
            tensors: std::collections::HashMap::new(),
        })
        .unwrap();

        assert_eq!(
            (
                config.n_embd,
                config.n_layer,
                config.n_head,
                config.n_head_kv,
                config.n_ff,
                config.n_ctx,
                config.vocab_size,
            ),
            (4096, 36, 32, 8, 12288, 524288, 250624)
        );
        assert_eq!(config.rope_freq_base, 10_000_000.0);
        assert_eq!(config.norm_eps, 1e-6);
    }

    #[test]
    fn qwen3vl_uses_its_own_metadata_prefix() {
        let metadata = std::collections::HashMap::from([
            (
                "general.architecture".into(),
                MetaValue::String("qwen3vl".into()),
            ),
            ("qwen3vl.embedding_length".into(), MetaValue::Uint32(1024)),
            ("qwen3vl.block_count".into(), MetaValue::Uint32(28)),
            ("qwen3vl.attention.head_count".into(), MetaValue::Uint32(16)),
            (
                "qwen3vl.attention.head_count_kv".into(),
                MetaValue::Uint32(8),
            ),
            (
                "qwen3vl.feed_forward_length".into(),
                MetaValue::Uint32(3072),
            ),
            ("qwen3vl.context_length".into(), MetaValue::Uint32(65536)),
            (
                "qwen3vl.rope.freq_base".into(),
                MetaValue::Float32(1_000_000.0),
            ),
            (
                "qwen3vl.attention.layer_norm_rms_epsilon".into(),
                MetaValue::Float32(1e-6),
            ),
            ("qwen3vl.vocab_size".into(), MetaValue::Uint32(151_936)),
        ]);
        let config = model_config_from_source(&MapTensorSource {
            metadata,
            tensors: std::collections::HashMap::new(),
        })
        .unwrap();
        assert_eq!(
            (
                config.n_embd,
                config.n_layer,
                config.n_head,
                config.n_head_kv
            ),
            (1024, 28, 16, 8)
        );
        assert_eq!((config.n_ff, config.n_ctx), (3072, 65536));
        assert_eq!(config.rope_freq_base, 1_000_000.0);
        assert_eq!(config.norm_eps, 1e-6);
    }

    #[test]
    fn qwen35_uses_explicit_head_width() {
        let metadata = std::collections::HashMap::from([
            (
                "general.architecture".into(),
                MetaValue::String("qwen35".into()),
            ),
            ("qwen35.embedding_length".into(), MetaValue::Uint32(5120)),
            ("qwen35.block_count".into(), MetaValue::Uint32(65)),
            ("qwen35.attention.head_count".into(), MetaValue::Uint32(24)),
            (
                "qwen35.attention.head_count_kv".into(),
                MetaValue::Uint32(4),
            ),
            ("qwen35.attention.key_length".into(), MetaValue::Uint32(256)),
            (
                "qwen35.feed_forward_length".into(),
                MetaValue::Uint32(17408),
            ),
            ("qwen35.context_length".into(), MetaValue::Uint32(262144)),
            (
                "qwen35.attention.layer_norm_rms_epsilon".into(),
                MetaValue::Float32(1e-6),
            ),
            ("qwen35.vocab_size".into(), MetaValue::Uint32(248320)),
        ]);
        let config = model_config_from_source(&MapTensorSource {
            metadata,
            tensors: std::collections::HashMap::new(),
        })
        .unwrap();

        assert_eq!(
            (config.n_embd, config.n_head, config.n_embd_head),
            (5120, 24, 256)
        );
    }

    #[test]
    fn qwen_omni_architectures_use_their_metadata_prefixes() {
        let qwen2vl = MapTensorSource {
            metadata: std::collections::HashMap::from([
                (
                    "general.architecture".into(),
                    MetaValue::String("qwen2vl".into()),
                ),
                ("qwen2vl.embedding_length".into(), MetaValue::Uint32(2048)),
                ("qwen2vl.block_count".into(), MetaValue::Uint32(36)),
                ("qwen2vl.attention.head_count".into(), MetaValue::Uint32(16)),
                (
                    "qwen2vl.attention.head_count_kv".into(),
                    MetaValue::Uint32(2),
                ),
                (
                    "qwen2vl.feed_forward_length".into(),
                    MetaValue::Uint32(11008),
                ),
                ("qwen2vl.context_length".into(), MetaValue::Uint32(32768)),
                (
                    "qwen2vl.rope.freq_base".into(),
                    MetaValue::Float32(1_000_000.0),
                ),
                (
                    "qwen2vl.attention.layer_norm_rms_epsilon".into(),
                    MetaValue::Float32(1e-6),
                ),
                (
                    "qwen2vl.rope.dimension_sections".into(),
                    MetaValue::Array(
                        MetaValueType::Int32,
                        vec![
                            MetaValue::Int32(16),
                            MetaValue::Int32(24),
                            MetaValue::Int32(24),
                            MetaValue::Int32(0),
                        ],
                    ),
                ),
            ]),
            tensors: std::collections::HashMap::new(),
        };
        let config = model_config_from_source(&qwen2vl).unwrap();
        assert_eq!(
            (
                config.n_embd,
                config.n_layer,
                config.n_head,
                config.n_head_kv
            ),
            (2048, 36, 16, 2)
        );
        assert_eq!(qwen3_arch_knobs(&qwen2vl).unwrap().arch, "qwen2vl");

        let qwen3moe = MapTensorSource {
            metadata: std::collections::HashMap::from([
                (
                    "general.architecture".into(),
                    MetaValue::String("qwen3vlmoe".into()),
                ),
                (
                    "qwen3vlmoe.embedding_length".into(),
                    MetaValue::Uint32(2048),
                ),
                ("qwen3vlmoe.block_count".into(), MetaValue::Uint32(48)),
                (
                    "qwen3vlmoe.attention.head_count".into(),
                    MetaValue::Uint32(32),
                ),
                (
                    "qwen3vlmoe.attention.head_count_kv".into(),
                    MetaValue::Uint32(4),
                ),
                (
                    "qwen3vlmoe.feed_forward_length".into(),
                    MetaValue::Uint32(768),
                ),
                ("qwen3vlmoe.context_length".into(), MetaValue::Uint32(65536)),
                (
                    "qwen3vlmoe.rope.freq_base".into(),
                    MetaValue::Float32(1_000_000.0),
                ),
                (
                    "qwen3vlmoe.attention.layer_norm_rms_epsilon".into(),
                    MetaValue::Float32(1e-6),
                ),
                (
                    "qwen3vlmoe.rope.dimension_sections".into(),
                    MetaValue::Array(
                        MetaValueType::Int32,
                        vec![
                            MetaValue::Int32(24),
                            MetaValue::Int32(20),
                            MetaValue::Int32(20),
                            MetaValue::Int32(0),
                        ],
                    ),
                ),
                ("qwen3vlmoe.expert_count".into(), MetaValue::Uint32(128)),
                ("qwen3vlmoe.expert_used_count".into(), MetaValue::Uint32(8)),
                (
                    "qwen3vlmoe.expert_feed_forward_length".into(),
                    MetaValue::Uint32(768),
                ),
            ]),
            tensors: std::collections::HashMap::new(),
        };
        let config = model_config_from_source(&qwen3moe).unwrap();
        assert_eq!(
            (
                config.n_embd,
                config.n_layer,
                config.n_head,
                config.n_head_kv
            ),
            (2048, 48, 32, 4)
        );
        assert_eq!(qwen3_arch_knobs(&qwen3moe).unwrap().arch, "qwen3vlmoe");
    }

    #[test]
    fn qwen3moe_text_arch_reads_its_own_metadata_prefix() {
        let source = MapTensorSource {
            metadata: std::collections::HashMap::from([
                (
                    "general.architecture".into(),
                    MetaValue::String("qwen3moe".into()),
                ),
                ("qwen3moe.embedding_length".into(), MetaValue::Uint32(768)),
                ("qwen3moe.block_count".into(), MetaValue::Uint32(8)),
                ("qwen3moe.attention.head_count".into(), MetaValue::Uint32(8)),
                (
                    "qwen3moe.attention.head_count_kv".into(),
                    MetaValue::Uint32(4),
                ),
                (
                    "qwen3moe.attention.key_length".into(),
                    MetaValue::Uint32(96),
                ),
                (
                    "qwen3moe.feed_forward_length".into(),
                    MetaValue::Uint32(2432),
                ),
                ("qwen3moe.context_length".into(), MetaValue::Uint32(32768)),
                (
                    "qwen3moe.rope.freq_base".into(),
                    MetaValue::Float32(1_000_000.0),
                ),
                (
                    "qwen3moe.attention.layer_norm_rms_epsilon".into(),
                    MetaValue::Float32(1e-6),
                ),
                ("qwen3moe.expert_count".into(), MetaValue::Uint32(4)),
                ("qwen3moe.expert_used_count".into(), MetaValue::Uint32(1)),
                (
                    "qwen3moe.expert_feed_forward_length".into(),
                    MetaValue::Uint32(2432),
                ),
            ]),
            tensors: std::collections::HashMap::new(),
        };
        let config = model_config_from_source(&source).unwrap();
        assert_eq!(
            (
                config.n_embd,
                config.n_layer,
                config.n_head,
                config.n_head_kv
            ),
            (768, 8, 8, 4)
        );
        let knobs = qwen3_arch_knobs(&source).unwrap();
        assert_eq!(knobs.arch, "qwen3moe");
        assert!(knobs.has_qk_norm);
        assert_eq!(
            knobs.moe,
            Some(Qwen3MoeConfig {
                expert_count: 4,
                expert_used_count: 1,
                expert_ffn: 2432,
                shared_expert_ffn: 0,
            })
        );
    }

    #[test]
    fn minimind2moe_reads_ungated_shared_expert_metadata() {
        let source = MapTensorSource {
            metadata: std::collections::HashMap::from([
                (
                    "general.architecture".into(),
                    MetaValue::String("minimind2moe".into()),
                ),
                (
                    "minimind2moe.embedding_length".into(),
                    MetaValue::Uint32(640),
                ),
                ("minimind2moe.block_count".into(), MetaValue::Uint32(8)),
                (
                    "minimind2moe.attention.head_count".into(),
                    MetaValue::Uint32(8),
                ),
                (
                    "minimind2moe.attention.head_count_kv".into(),
                    MetaValue::Uint32(2),
                ),
                (
                    "minimind2moe.attention.key_length".into(),
                    MetaValue::Uint32(80),
                ),
                (
                    "minimind2moe.attention.value_length".into(),
                    MetaValue::Uint32(80),
                ),
                (
                    "minimind2moe.feed_forward_length".into(),
                    MetaValue::Uint32(1728),
                ),
                (
                    "minimind2moe.context_length".into(),
                    MetaValue::Uint32(32768),
                ),
                (
                    "minimind2moe.rope.freq_base".into(),
                    MetaValue::Float32(1_000_000.0),
                ),
                (
                    "minimind2moe.attention.layer_norm_rms_epsilon".into(),
                    MetaValue::Float32(1e-5),
                ),
                ("minimind2moe.expert_count".into(), MetaValue::Uint32(4)),
                (
                    "minimind2moe.expert_used_count".into(),
                    MetaValue::Uint32(2),
                ),
                (
                    "minimind2moe.expert_feed_forward_length".into(),
                    MetaValue::Uint32(1728),
                ),
                (
                    "minimind2moe.expert_shared_feed_forward_length".into(),
                    MetaValue::Uint32(1728),
                ),
            ]),
            tensors: std::collections::HashMap::new(),
        };
        let config = model_config_from_source(&source).unwrap();
        assert_eq!(
            (
                config.n_embd,
                config.n_layer,
                config.n_head,
                config.n_head_kv
            ),
            (640, 8, 8, 2)
        );
        let knobs = qwen3_arch_knobs(&source).unwrap();
        assert_eq!(knobs.arch, "minimind2moe");
        assert!(!knobs.has_qk_norm);
        assert_eq!(
            knobs.moe,
            Some(Qwen3MoeConfig {
                expert_count: 4,
                expert_used_count: 2,
                expert_ffn: 1728,
                shared_expert_ffn: 1728,
            })
        );
    }

    #[test]
    fn qwen_omni_architecture_rejects_unknown_rope_sections() {
        let source = MapTensorSource {
            metadata: std::collections::HashMap::from([
                (
                    "general.architecture".into(),
                    MetaValue::String("qwen2vl".into()),
                ),
                ("qwen2vl.embedding_length".into(), MetaValue::Uint32(2048)),
                ("qwen2vl.block_count".into(), MetaValue::Uint32(36)),
                ("qwen2vl.attention.head_count".into(), MetaValue::Uint32(16)),
                (
                    "qwen2vl.attention.head_count_kv".into(),
                    MetaValue::Uint32(2),
                ),
                (
                    "qwen2vl.feed_forward_length".into(),
                    MetaValue::Uint32(11008),
                ),
                ("qwen2vl.context_length".into(), MetaValue::Uint32(32768)),
                (
                    "qwen2vl.attention.layer_norm_rms_epsilon".into(),
                    MetaValue::Float32(1e-6),
                ),
                (
                    "qwen2vl.rope.dimension_sections".into(),
                    MetaValue::Array(
                        MetaValueType::Int32,
                        vec![MetaValue::Int32(1), MetaValue::Int32(2)],
                    ),
                ),
            ]),
            tensors: std::collections::HashMap::new(),
        };
        assert!(qwen3_arch_knobs(&source).is_err());
    }

    #[test]
    fn test_gguf_all_meta_types() {
        let data = build_all_meta_types_gguf();
        let loader = parse_temp(&data).expect("parse all meta types");

        assert_eq!(
            loader.metadata("test.uint8").and_then(|v| v.to_u64()),
            Some(42)
        );
        assert_eq!(
            loader.metadata("test.int8").and_then(|v| v.to_u64()),
            Some((-1i8) as u64)
        );
        assert_eq!(
            loader.metadata("test.uint16").and_then(|v| v.to_u64()),
            Some(1000)
        );
        assert_eq!(
            loader.metadata("test.int16").and_then(|v| v.to_u64()),
            Some((-100i16) as u64)
        );
        assert_eq!(
            loader.metadata("test.uint32").and_then(|v| v.to_u64()),
            Some(1024)
        );
        assert_eq!(
            loader.metadata("test.int32").and_then(|v| v.to_u64()),
            Some((-24i32) as u64)
        );

        let f32v = loader
            .metadata("test.float32")
            .and_then(|v| v.to_f64())
            .unwrap();
        assert!((f32v - 3.14).abs() < 0.01);

        match loader.metadata("test.bool") {
            Some(MetaValue::Bool(true)) => {}
            other => panic!("expected Bool(true), got {:?}", other),
        }

        assert_eq!(
            loader
                .metadata("test.string")
                .and_then(|v| v.to_string_val()),
            Some("hello")
        );
        assert_eq!(
            loader.metadata("test.uint64").and_then(|v| v.to_u64()),
            Some(999999)
        );
        assert_eq!(
            loader.metadata("test.int64").and_then(|v| v.to_u64()),
            Some((-123456i64) as u64)
        );

        let f64v = loader
            .metadata("test.float64")
            .and_then(|v| v.to_f64())
            .unwrap();
        assert!((f64v - 2.71828).abs() < 0.001);

        match loader.metadata("test.array") {
            Some(MetaValue::Array(et, vals)) => {
                assert_eq!(*et, MetaValueType::Uint32);
                assert_eq!(vals.len(), 3);
                assert_eq!(vals[0].to_u64(), Some(10));
                assert_eq!(vals[1].to_u64(), Some(20));
                assert_eq!(vals[2].to_u64(), Some(30));
            }
            other => panic!("expected Array, got {:?}", other),
        }
    }

    #[test]
    fn malformed_bool_and_utf8_are_rejected() {
        let mut bad_bool = ByteReader::new(&[2]);
        assert!(bad_bool.read_meta_value(MetaValueType::Bool).is_err());

        let mut encoded = Vec::new();
        push_u64(&mut encoded, 1);
        encoded.push(0xFF);
        let mut bad_string = ByteReader::new(&encoded);
        assert!(bad_string.read_string().is_err());
    }

    #[test]
    fn metadata_array_count_must_fit_remaining_data() {
        let mut encoded = Vec::new();
        push_i32(&mut encoded, MetaValueType::Uint8 as i32);
        push_u64(&mut encoded, 2);
        let err = ByteReader::new(&encoded)
            .read_meta_value(MetaValueType::Array)
            .unwrap_err();
        assert!(err.contains("array count exceeds remaining bytes"), "{err}");
    }

    #[test]
    fn nested_metadata_arrays_are_rejected_before_recursive_decode() {
        let mut encoded = Vec::new();
        push_u32(&mut encoded, u32::from_le_bytes(*b"GGUF"));
        push_u32(&mut encoded, 3);
        push_u64(&mut encoded, 0);
        push_u64(&mut encoded, 1);
        push_kv(
            &mut encoded,
            "test.nested",
            MetaValueType::Array,
            |encoded| {
                push_i32(encoded, MetaValueType::Array as i32);
                push_u64(encoded, 1);
                push_i32(encoded, MetaValueType::Uint32 as i32);
                push_u64(encoded, 1);
                push_u32(encoded, 7);
            },
        );
        while encoded.len() % 32 != 0 {
            encoded.push(0);
        }

        assert_eq!(
            parse_temp(&encoded).unwrap_err(),
            "Nested metadata arrays are not supported"
        );
    }

    #[test]
    fn metadata_count_must_fit_remaining_data() {
        let mut encoded = Vec::new();
        push_u32(&mut encoded, u32::from_le_bytes(*b"GGUF"));
        push_u32(&mut encoded, 3);
        push_u64(&mut encoded, 0);
        push_u64(&mut encoded, 1);
        let err = parse_temp(&encoded).unwrap_err();
        assert!(
            err.contains("metadata count exceeds remaining bytes"),
            "{err}"
        );
    }

    #[test]
    fn tensor_count_must_fit_remaining_data() {
        let mut encoded = Vec::new();
        push_u32(&mut encoded, u32::from_le_bytes(*b"GGUF"));
        push_u32(&mut encoded, 3);
        push_u64(&mut encoded, 1);
        push_u64(&mut encoded, 0);
        let err = parse_temp(&encoded).unwrap_err();
        assert!(
            err.contains("tensor count exceeds remaining bytes"),
            "{err}"
        );
    }

    #[test]
    fn tensor_dimension_count_must_fit_remaining_data() {
        let mut encoded = Vec::new();
        push_u32(&mut encoded, u32::from_le_bytes(*b"GGUF"));
        push_u32(&mut encoded, 3);
        push_u64(&mut encoded, 1);
        push_u64(&mut encoded, 0);
        push_str(&mut encoded, "");
        push_u32(&mut encoded, 2);
        encoded.extend_from_slice(&[0; 12]);
        let err = parse_temp(&encoded).unwrap_err();
        assert!(
            err.contains("tensor dimension count exceeds remaining bytes"),
            "{err}"
        );
    }

    #[test]
    fn test_gguf_invalid_magic() {
        let mut b = Vec::new();
        push_u32(&mut b, u32::from_le_bytes(*b"GGML"));
        push_u32(&mut b, 3);
        push_u64(&mut b, 0);
        push_u64(&mut b, 0);
        let err = parse_temp(&b).unwrap_err();
        assert!(err.contains("Invalid GGUF magic"), "got: {}", err);
    }

    #[test]
    fn test_gguf_bad_version() {
        let mut b = Vec::new();
        push_u32(&mut b, u32::from_le_bytes(*b"GGUF"));
        push_u32(&mut b, 1);
        push_u64(&mut b, 0);
        push_u64(&mut b, 0);
        let err = parse_temp(&b).unwrap_err();
        assert!(err.contains("Unsupported GGUF version"), "got: {}", err);
    }
}

/// A llama.cpp split GGUF set with a single namespace for the tensors.
struct SplitGgufLoader {
    shards: Vec<GGUFLoader>,
    tensors: HashMap<String, (usize, usize)>,
}

impl SplitGgufLoader {
    fn open(first_path: &Path, first: GGUFLoader, count: u16) -> Result<Self, String> {
        let file_name = first_path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| "split GGUF path has no UTF-8 file name".to_string())?;
        let suffix = format!("-00001-of-{count:05}.gguf");
        let base = file_name.strip_suffix(&suffix).ok_or_else(|| {
            format!("split GGUF first shard name must end in {suffix}: {file_name}")
        })?;

        let mut shards = vec![first];
        for index in 1..count {
            // The file-name ordinal is 1-based; split.no is 0-based.
            let path =
                first_path.with_file_name(format!("{base}-{:05}-of-{count:05}.gguf", index + 1));
            let shard = GGUFLoader::from_file(&path)
                .and_then(|shard| {
                    check_split_u16(&shard, "split.no", index)?;
                    check_split_u16(&shard, "split.count", count)?;
                    Ok(shard)
                })
                .map_err(|error| {
                    format!("failed to open GGUF shard {}: {error}", path.display())
                })?;
            shards.push(shard);
        }

        let mut tensors = HashMap::new();
        for (shard_index, shard) in shards.iter().enumerate() {
            for (tensor_index, tensor) in shard.tensors().iter().enumerate() {
                if tensors
                    .insert(tensor.name.clone(), (shard_index, tensor_index))
                    .is_some()
                {
                    return Err(format!("duplicate tensor in GGUF shards: {}", tensor.name));
                }
            }
        }
        // llama.cpp declares an INT32 total, not a per-shard tensor count.
        for (shard_index, shard) in shards.iter().enumerate() {
            let expected = match split_metadata(shard, "split.tensors.count")? {
                None => continue,
                Some(MetaValue::Int32(expected)) if *expected >= 0 => *expected as usize,
                Some(_) => {
                    return Err(format!(
                        "GGUF shard {shard_index}: split.tensors.count must be a nonnegative INT32"
                    ));
                }
            };
            if expected != tensors.len() {
                return Err(format!(
                    "GGUF shard {shard_index} reports split.tensors.count={expected}, found {} tensors",
                    tensors.len()
                ));
            }
        }
        Ok(Self { shards, tensors })
    }

    fn resolve(&self, name: &str) -> Option<(&GGUFLoader, &TensorInfo)> {
        let &(shard_index, tensor_index) = self.tensors.get(name)?;
        let shard = &self.shards[shard_index];
        Some((shard, &shard.tensors()[tensor_index]))
    }
}

impl TensorSource for SplitGgufLoader {
    fn metadata(&self, key: &str) -> Option<&MetaValue> {
        self.shards[0].metadata(key)
    }

    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.resolve(name).map(|(_, info)| info)
    }

    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        let (shard, info) = self.resolve(name)?;
        shard.tensor_slice_for_info(info)
    }
}

fn split_metadata<'a>(shard: &'a GGUFLoader, key: &str) -> Result<Option<&'a MetaValue>, String> {
    let mut values = shard
        .metadata_entries()
        .iter()
        .filter_map(|(name, value)| (name == key).then_some(value));
    let value = values.next();
    if values.next().is_some() {
        return Err(format!("duplicate GGUF metadata key: {key}"));
    }
    Ok(value)
}

fn split_u16(shard: &GGUFLoader, key: &str) -> Result<Option<u16>, String> {
    match split_metadata(shard, key)? {
        None => Ok(None),
        Some(MetaValue::Uint16(value)) => Ok(Some(*value)),
        Some(_) => Err(format!("{key} must be UINT16")),
    }
}

fn check_split_u16(shard: &GGUFLoader, key: &str, expected: u16) -> Result<(), String> {
    let value = split_u16(shard, key)?.ok_or_else(|| format!("missing {key}"))?;
    if value != expected {
        return Err(format!("reports {key}={value}, expected {expected}"));
    }
    Ok(())
}
