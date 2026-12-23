use crate::core::tensor::{require_tensor_type, GGMLType, MetaValue, TensorSource};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, sync::OnceLock};

const CONTRACT: &str = include_str!("contract.json");
const TOKENIZER: &str = "google/umt5-xxl/tokenizer.json";
pub(super) const ARCH: &str = "wan21";

#[derive(Deserialize)]
struct Contract {
    source: Source,
    oracle: Oracle,
    schemas: BTreeMap<String, Schema>,
}

#[derive(Deserialize)]
struct Source {
    revision: String,
    files: BTreeMap<String, File>,
}

#[derive(Deserialize)]
struct File {
    sha256: String,
}

#[derive(Deserialize)]
struct Oracle {
    commit: String,
}

#[derive(Deserialize)]
struct Schema {
    tensors: BTreeMap<String, Shape>,
}

#[derive(Deserialize)]
struct Shape {
    shape: Vec<u64>,
    storage_shape: Option<Vec<u64>>,
}

pub(super) fn metadata<'a>(source: &'a dyn TensorSource, name: &str) -> Option<&'a str> {
    source.metadata(name).and_then(MetaValue::to_string_val)
}

fn contract_data() -> &'static (Contract, String) {
    static CONTRACT_DATA: OnceLock<(Contract, String)> = OnceLock::new();
    CONTRACT_DATA.get_or_init(|| {
        (
            serde_json::from_str(CONTRACT).expect("embedded Wan contract"),
            format!("{:x}", Sha256::digest(CONTRACT)),
        )
    })
}

pub(super) fn validate(source: &dyn TensorSource) -> Result<&str, String> {
    if metadata(source, "general.architecture") != Some(ARCH) {
        return Err("expected Wan2.1-T2V GGUF architecture wan21".into());
    }
    let (contract, digest) = contract_data();
    for (key, expected) in [
        ("wan21.source_revision", &contract.source.revision),
        ("wan21.oracle_commit", &contract.oracle.commit),
        ("wan21.contract_sha256", digest),
    ] {
        if metadata(source, key) != Some(expected.as_str()) {
            return Err(format!("invalid or missing {key}"));
        }
    }
    let storage = metadata(source, "wan21.storage_format").ok_or("missing wan21.storage_format")?;
    let (ggml, file_type) =
        format_type(storage).ok_or_else(|| format!("unsupported Wan format {storage}"))?;
    if !matches!(source.metadata("general.file_type"), Some(MetaValue::Uint32(t)) if *t == file_type)
    {
        return Err("Wan general.file_type disagrees with wan21.storage_format".into());
    }
    let tokenizer =
        metadata(source, "wan21.tokenizer_json").ok_or("missing wan21.tokenizer_json")?;
    if format!("{:x}", Sha256::digest(tokenizer.as_bytes()))
        != contract.source.files[TOKENIZER].sha256
    {
        return Err("Wan umT5 tokenizer SHA-256 mismatch".into());
    }
    validate_tensors(source, contract, ggml)?;
    Ok(tokenizer)
}

fn validate_tensors(
    source: &dyn TensorSource,
    contract: &Contract,
    ggml: GGMLType,
) -> Result<(), String> {
    for (component, schema) in &contract.schemas {
        for (name, spec) in &schema.tensors {
            let shape = spec.storage_shape.as_ref().unwrap_or(&spec.shape);
            let dims = shape.iter().copied().rev().collect::<Vec<_>>();
            let kind = matrix_type(component, name, &dims, ggml);
            require_tensor_type(source, &format!("{component}.{name}"), &dims, &[kind])?;
        }
    }
    Ok(())
}

fn matrix_type(component: &str, name: &str, dims: &[u64], packed: GGMLType) -> GGMLType {
    if dims.len() == 2
        && component != "vae"
        && !name.contains(".pos_embedding.")
        && dims[0].is_multiple_of(packed.type_traits().0 as u64)
    {
        packed
    } else {
        GGMLType::F32
    }
}

fn format_type(name: &str) -> Option<(GGMLType, u32)> {
    use GGMLType::*;
    Some(match name {
        "f32" => (F32, 0),
        "f16" => (F16, 1),
        "bf16" => (BF16, 32),
        "q8_0" => (Q8_0, 7),
        "q4_0" => (Q4_0, 2),
        "q4_1" => (Q4_1, 3),
        "q4_k" => (Q4K, 14),
        "q5_k" => (Q5K, 16),
        "q6_k" => (Q6K, 18),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::TensorInfo;

    #[derive(Default)]
    struct Source {
        metadata: BTreeMap<String, MetaValue>,
        info: Option<TensorInfo>,
        bytes: Vec<u8>,
    }

    impl TensorSource for Source {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            self.metadata.get(key)
        }

        fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
            self.info.as_ref().filter(|info| info.name == name)
        }

        fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
            self.tensor_info(name).map(|_| self.bytes.as_slice())
        }
    }

    #[test]
    fn rejects_wrong_arch_revision_format_and_tokenizer() {
        let (contract, digest) = contract_data();
        let mut source = Source::default();
        assert!(!super::super::matches_model(&source));
        assert!(validate(&source).unwrap_err().contains("architecture"));
        for (key, value) in [
            ("general.architecture", ARCH),
            ("wan21.source_revision", "wrong"),
            ("wan21.oracle_commit", &contract.oracle.commit),
            ("wan21.contract_sha256", digest),
            ("wan21.storage_format", "q5_k"),
            ("wan21.tokenizer_json", "{}"),
        ] {
            source
                .metadata
                .insert(key.into(), MetaValue::String(value.into()));
        }
        assert!(super::super::matches_model(&source));
        assert!(validate(&source)
            .unwrap_err()
            .contains("wan21.source_revision"));
        source.metadata.insert(
            "wan21.source_revision".into(),
            MetaValue::String(contract.source.revision.clone()),
        );
        assert!(validate(&source).unwrap_err().contains("general.file_type"));
        source
            .metadata
            .insert("general.file_type".into(), MetaValue::Uint32(16));
        assert!(validate(&source).unwrap_err().contains("tokenizer SHA-256"));
    }

    #[test]
    fn checks_component_shape_storage_and_payload_before_loading() {
        let (contract, _) = contract_data();
        let mut source = Source::default();
        let check =
            |source: &Source| validate_tensors(source, contract, GGMLType::Q5K).unwrap_err();
        let first = "dit.blocks.0.cross_attn.k.bias";
        assert!(check(&source).contains(&format!("Missing tensor: {first}")));
        source.info = Some(TensorInfo {
            name: first.into(),
            dims: vec![1535],
            ggml_type: GGMLType::F32,
            offset: 0,
        });
        assert!(check(&source).contains(&format!("Invalid tensor {first}")));
        source.info.as_mut().unwrap().dims[0] = 1536;
        source.info.as_mut().unwrap().ggml_type = GGMLType::F16;
        assert!(check(&source).contains("expected [1536] F32"));
        source.info.as_mut().unwrap().ggml_type = GGMLType::F32;
        assert!(check(&source).contains("Invalid tensor data length"));
        source.bytes.resize(1536 * 4, 0);
        assert!(check(&source).contains("Missing tensor: dit.blocks.0.cross_attn.k.weight"));
    }

    #[test]
    fn format_only_changes_eligible_matrices() {
        let manifest: serde_json::Value = serde_json::from_str(CONTRACT).unwrap();
        for name in manifest["formats"].as_array().unwrap() {
            let (kind, _) = format_type(name.as_str().unwrap()).unwrap();
            assert_eq!(
                matrix_type("text", "attn.q.weight", &[4096, 4096], kind),
                kind
            );
            assert_eq!(
                matrix_type("dit", "norm.weight", &[1536], kind),
                GGMLType::F32
            );
            assert_eq!(
                matrix_type(
                    "text",
                    "blocks.0.pos_embedding.embedding.weight",
                    &[64, 32],
                    kind
                ),
                GGMLType::F32
            );
            assert_eq!(
                matrix_type("vae", "conv.weight", &[3, 3, 3, 96], kind),
                GGMLType::F32
            );
        }
        assert_eq!(
            matrix_type("dit", "patch_embedding.weight", &[64, 1536], GGMLType::Q4K),
            GGMLType::F32
        );
        assert!(format_type("iq4_nl").is_none());
    }
}
