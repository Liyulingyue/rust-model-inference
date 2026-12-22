use rust_model_inference::core::tensor::{MetaValue, TensorInfo, TensorSource};
use rust_model_inference::models::hybrid::HybridTextModel;

struct Header(MetaValue);
impl TensorSource for Header {
    fn metadata(&self, key: &str) -> Option<&MetaValue> {
        (key == "general.architecture").then_some(&self.0)
    }
    fn tensor_info(&self, _: &str) -> Option<&TensorInfo> {
        None
    }
    fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
        None
    }
}

#[test]
fn registered_but_incomplete_thinker_is_rejected() {
    let header = Header(MetaValue::String("edgeinstant".into()));
    let err = HybridTextModel::from_source(&header).err().unwrap();
    assert!(err.contains("edgeinstant.revision"), "{err}");
}

#[test]
#[ignore = "requires a converted Thinker GGUF at EDGEINSTANT_GGUF"]
fn tokenizer_matches_pinned_processor() {
    use rust_model_inference::core::tokenizer::{BPETokenizer, EncodeOptions};
    use rust_model_inference::format::ggufrs::{open_model_source, ComponentRole};
    let path = std::env::var_os("EDGEINSTANT_GGUF").unwrap();
    let source = open_model_source(std::path::Path::new(&path), ComponentRole::Llm).unwrap();
    HybridTextModel::from_source(source.as_ref()).unwrap();
    let tokenizer = BPETokenizer::from_gguf_metadata(|k| source.metadata(k).cloned()).unwrap();
    assert_eq!(
        tokenizer.encode("上海  e\u{301}\t42!\nकिसान", EncodeOptions::default()),
        [98817, 220, 3825, 197, 19, 17, 0, 198, 62516, 152762, 149439]
    );
}

#[test]
#[ignore = "requires the converted projector beside EDGEINSTANT_GGUF"]
fn projector_has_its_own_media_family() {
    use rust_model_inference::app::{validate_mmproj_capabilities, MediaKind, ProjectorFamily};
    use rust_model_inference::format::ggufrs::{open_model_source, ComponentRole};
    let model = std::path::PathBuf::from(std::env::var_os("EDGEINSTANT_GGUF").unwrap());
    let path = model.with_file_name("edgeinstant-mmproj.gguf");
    let source = open_model_source(&path, ComponentRole::Mmproj).unwrap();
    for kind in [MediaKind::Image, MediaKind::Video, MediaKind::Audio] {
        assert_eq!(
            validate_mmproj_capabilities("edgeinstant", source.as_ref(), kind).unwrap(),
            ProjectorFamily::EdgeInstant
        );
        assert!(validate_mmproj_capabilities("qwen35", source.as_ref(), kind).is_err());
    }
}
