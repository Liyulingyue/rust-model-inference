import copy
import json
from pathlib import Path
import tempfile
import unittest

from tools.converter.kreflux_reward import convert


def source_config():
    return json.loads((Path(__file__).with_name("contract.json")).read_text())


class KrefluxRewardConverterTest(unittest.TestCase):
    def test_config_and_427_tensor_contract(self):
        config = source_config()
        convert.validate_config(config)
        shapes = convert.expected_tensor_shapes(config)
        self.assertEqual(len(shapes), 427)
        self.assertEqual(shapes["model.language_model.embed_tokens.weight"], (248320, 4096))
        self.assertEqual(shapes["model.language_model.norm.weight"], (4096,))
        self.assertEqual(shapes["score.weight"], (1, 4096))
        self.assertEqual(
            shapes["model.language_model.layers.0.linear_attn.conv1d.weight"],
            (8192, 1, 4),
        )
        self.assertEqual(
            shapes["model.language_model.layers.3.self_attn.q_proj.weight"],
            (8192, 4096),
        )

    def test_config_rejects_wrong_label_count_or_multimodal_fields(self):
        config = source_config()
        bad = copy.deepcopy(config)
        bad["id2label"] = {"0": "LABEL_0", "1": "LABEL_1"}
        with self.assertRaisesRegex(ValueError, "one scalar label"):
            convert.validate_config(bad)
        bad = copy.deepcopy(config)
        bad["vision_config"] = {}
        with self.assertRaisesRegex(ValueError, "multimodal"):
            convert.validate_config(bad)

    def test_inventory_requires_exact_bf16_contract(self):
        config = source_config()
        expected = convert.expected_tensor_shapes(config)
        inventory = {name: ("BF16", shape) for name, shape in expected.items()}
        convert.validate_tensor_inventory(inventory, expected)
        bad = dict(inventory)
        bad["score.weight"] = ("F32", (1, 4096))
        with self.assertRaisesRegex(ValueError, "score.weight.*dtype"):
            convert.validate_tensor_inventory(bad, expected)
        missing = dict(inventory)
        del missing["score.weight"]
        with self.assertRaisesRegex(ValueError, "missing tensor 'score.weight'"):
            convert.validate_tensor_inventory(missing, expected)

    def test_llama_wrapper_registers_reward_architecture_and_head(self):
        wrapper = convert._LLAMA_CONVERTER
        self.assertIn('@ModelBase.register("Qwen3_5ForSequenceClassification")', wrapper)
        self.assertIn("model_arch = gguf.MODEL_ARCH.QWEN35", wrapper)
        self.assertIn('conversion.TEXT_MODEL_MAP["Qwen3_5ForSequenceClassification"] = "qwen"', wrapper)
        self.assertIn("no_mtp = True", wrapper)
        self.assertIn('yield ("cls.output.weight", data_torch.contiguous())', wrapper)
        self.assertNotIn("data_torch.t()", wrapper)
        self.assertIn('"qwen35.classifier.task", "scalar_reward"', wrapper)
        self.assertIn('"tokenizer.ggml.normalizer.nfc", True', wrapper)
        self.assertEqual(convert.LLAMA_CPP_COMMIT, "b96806d96061049a5b574269b049bf6241d63d46")

    def test_safetensors_inventory_reader_ignores_metadata(self):
        header = {
            "__metadata__": {"format": "pt"},
            "score.weight": {"dtype": "BF16", "shape": [1, 4], "data_offsets": [0, 8]},
        }
        raw = json.dumps(header).encode()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            path.write_bytes(len(raw).to_bytes(8, "little") + raw)
            self.assertEqual(
                convert.read_safetensors_inventory(path),
                {"score.weight": ("BF16", (1, 4))},
            )

    def test_output_head_type_follows_float_export_precision(self):
        self.assertEqual(convert.expected_output_head_type("bf16"), convert.GGML_BF16)
        self.assertEqual(convert.expected_output_head_type("f16"), convert.GGML_F16)
        self.assertEqual(convert.expected_output_head_type("f32"), convert.GGML_F32)
        for quant in ("q8_0", "q4_k", "q5_k", "q6_k"):
            self.assertEqual(convert.expected_output_head_type(quant), convert.GGML_BF16)

        metadata = {
            "general.architecture": "qwen35",
            "qwen35.block_count": 32,
            "qwen35.embedding_length": 4096,
            "qwen35.context_length": 262144,
            "qwen35.classifier.task": "scalar_reward",
            "qwen35.classifier.prompt_format": "kreflux_reward_v1",
            "qwen35.classifier.num_labels": 1,
            "qwen35.pooling_type": 3,
            "qwen35.classifier.source_sha256": convert.MODEL_SHA256,
            "tokenizer.ggml.normalizer.nfc": True,
            "tokenizer.ggml.eos_token_id": 248046,
            "tokenizer.ggml.padding_token_id": 248044,
        }
        tensors = {
            f"tensor.{index}": (convert.GGML_BF16, (1,), 0)
            for index in range(426)
        }
        tensors["cls.output.weight"] = (convert.GGML_F16, (4096, 1), 0)
        convert.validate_output_contract(metadata, tensors, "f16")
        with self.assertRaisesRegex(ValueError, "not .* for bf16"):
            convert.validate_output_contract(metadata, tensors, "bf16")


if __name__ == "__main__":
    unittest.main()
