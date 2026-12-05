import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.converter.ming_image import convert_ming_image as ming
from tools.converter.utils import gguf
from tools.converter.utils.quantize_gguf import BLOCK_FORMATS, quantize_tensor


def write_shard(path, tensors):
    header, payload = {}, bytearray()
    for name, dtype, shape, raw in tensors:
        start = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(payload)]}
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


class MingConverterTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for path, config in ming.CONFIGS.items():
            path = self.root / path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(config), encoding="utf-8")
        self.tokenizer = json.dumps({
            "model": {"type": "BPE", "vocab": {"字": 0}, "merges": []},
            "added_tokens": [{"content": token, "id": index}
                             for token, index in ming.SPECIAL_TOKENS.items()],
        }, ensure_ascii=False)
        (self.root / "mllm/tokenizer.json").write_text(self.tokenizer, encoding="utf-8")
        self.values = (np.arange(3 * 256, dtype=np.float32) % 17 - 8).astype("<f4").tobytes()
        bf16 = gguf.f32_to_bf16(self.values)
        mllm = [
            ("model.model.layers.1.mlp.gate.weight", "BF16", [3, 256], bf16),
            ("model.model.layers.1.mlp.image_gate.weight", "BF16", [3, 256], bf16),
            ("model.model.layers.1.mlp.audio_gate.weight", "BF16", [3, 256], bf16),
            ("model.model.word_embeddings.weight", "BF16", [3, 256], bf16),
            ("model.lm_head.weight", "BF16", [3, 256], bf16),
            ("vision.blocks.0.attn.qkv.weight", "BF16", [3, 256], bf16),
        ]
        connector = [
            ("model.embed_tokens.weight", "F32", [3, 256], self.values),
            ("model.layers.0.self_attn.o_proj.weight", "F32", [3, 256], self.values),
            ("model.layers.0.self_attn.q_proj.bias", "F32", [3], self.values[:12]),
            ("unaligned.weight", "F32", [256, 3], self.values),
        ]
        mlp = [("query_tokens_dict.16x16", "F32", [3, 256], self.values)]
        dit_values = (np.frombuffer(self.values, dtype="<f4") * 0.5).tobytes()
        dit = [("layers.0.feed_forward.w1.weight", "BF16", [3, 256], gguf.f32_to_bf16(dit_values))]
        vae = [("decoder.conv.weight", "BF16", [2, 2, 2, 2, 2], bf16[:64])]
        fixtures = dict(zip((part[0] for part in ming.COMPONENTS), (mllm, connector, mlp, dit, vae)))
        self.kept = {
            f"{component}.{name}": raw
            for component, tensors in fixtures.items()
            for name, _, _, raw in tensors
            if (component, name) not in {
                ("mllm", "model.lm_head.weight"),
                ("mllm", "model.model.layers.1.mlp.audio_gate.weight"),
                ("connector", "model.embed_tokens.weight"),
            }
        }
        components = []
        for component, base, _, sharded in ming.COMPONENTS:
            tensors = fixtures[component]
            folder = self.root / component
            if sharded:
                groups = (tensors[:2], tensors[2:]) if component == "mllm" else (tensors,)
                index = {}
                for number, group in enumerate(groups, start=1):
                    filename = f"{base}-{number:05d}-of-{len(groups):05d}.safetensors"
                    write_shard(folder / filename, group)
                    index.update({tensor[0]: filename for tensor in group})
                (folder / f"{base}.safetensors.index.json").write_text(
                    json.dumps({"weight_map": index}), encoding="utf-8",
                )
            else:
                write_shard(folder / f"{base}.safetensors", tensors)
            components.append((component, base, len(tensors), sharded))
        self.enterContext(patch.object(ming, "COMPONENTS", components))

    def test_native_preserves_all_retained_payloads_and_metadata(self):
        output = self.root / "result.gguf"
        ming.convert(self.root, output)
        metadata, tensors = gguf.read_gguf_directory(output)
        self.assertEqual(metadata["general.architecture"], "ming_image")
        self.assertEqual(metadata["ming_image.contract"], 1)
        self.assertEqual(metadata["ming_image.tokenizer_json"], self.tokenizer)
        self.assertEqual(tensors["vae.decoder.conv.weight"], (gguf.GGML_BF16, (2, 2, 2, 2, 2), 64))
        self.assertEqual(tensors["mlp.query_tokens_dict.16x16"][:2], (gguf.GGML_F32, (256, 3)))
        self.assertEqual(tensors.keys(), self.kept.keys())
        for name, raw in self.kept.items():
            self.assertEqual(gguf.read_gguf_tensor_bytes(output, name), raw)
        with self.assertRaises(FileExistsError):
            ming.convert(self.root, output)

    def test_each_format_streams_aligned_blocks_and_preserves_sensitive_quant_tensors(self):
        projection = "connector.model.layers.0.self_attn.o_proj.weight"
        dit = "transformer.layers.0.feed_forward.w1.weight"
        pure = {"f32": gguf.GGML_F32, "f16": gguf.GGML_F16, "bf16": gguf.GGML_BF16}
        for target in (*pure, *(name for name in BLOCK_FORMATS if name not in pure)):
            with self.subTest(target=target), patch.object(ming, "CHUNK_BYTES", 1024):
                output = self.root / f"{target}.gguf"
                ming.convert(self.root, output, target_format=target)
                _, tensors = gguf.read_gguf_directory(output)
                if target in pure:
                    self.assertTrue(all(t[0] == pure[target] for t in tensors.values()))
                    continue
                _, kind = BLOCK_FORMATS[target]
                for name, source in ((projection, gguf.GGML_F32), (dit, gguf.GGML_BF16)):
                    _, expected = quantize_tensor(name, self.kept[name], source, (256, 3), target)
                    self.assertEqual(tensors[name], (kind, (256, 3), len(expected)))
                    self.assertEqual(gguf.read_gguf_tensor_bytes(output, name), expected)
                for name in self.kept.keys() - {projection, dit}:
                    self.assertEqual(gguf.read_gguf_tensor_bytes(output, name), self.kept[name])

    def test_rejects_wrong_config_and_index_without_publishing(self):
        config = self.root / "scheduler/scheduler_config.json"
        valid = config.read_text(encoding="utf-8")
        config.write_text(valid.replace('"shift": 6.0', '"shift": 5.0'), encoding="utf-8")
        output = self.root / "result.gguf"
        with self.assertRaisesRegex(ValueError, "scheduler_config.json.*shift"):
            ming.convert(self.root, output)
        config.write_text(valid, encoding="utf-8")
        index = self.root / "mllm/model.safetensors.index.json"
        index.write_text(index.read_text().replace("model.lm_head.weight", "missing.weight"))
        with self.assertRaisesRegex(ValueError, "index.*missing.weight"):
            ming.convert(self.root, output)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob("*.partial")), [])

    def test_parallel_k_exports_preserve_serial_payload_order(self):
        for target in ("q4_k", "q5_k", "q6_k"):
            with self.subTest(target=target), patch.object(ming, "CHUNK_BYTES", 1024):
                serial = self.root / f"{target}-serial.gguf"
                parallel = self.root / f"{target}-parallel.gguf"
                ming.convert(self.root, serial, target_format=target)
                ming.convert(self.root, parallel, target_format=target, workers=3)
                self.assertEqual(parallel.read_bytes(), serial.read_bytes())

    def test_parallel_worker_failure_does_not_publish(self):
        name = "connector.model.layers.0.self_attn.o_proj.weight"
        tensor = next(tensor for tensor in ming.read_source_tensors(self.root) if tensor.name == name)
        with tensor.path.open("r+b") as source:
            source.seek(tensor.offset)
            source.write(struct.pack("<f", 1e25))
        output = self.root / "result.gguf"
        with self.assertRaisesRegex(ValueError, "o_proj.weight.*overflow.*q4_k"):
            ming.convert(self.root, output, target_format="q4_k", workers=2)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob("*.partial")), [])

    def test_streaming_failure_removes_partial_file(self):
        name = "connector.model.layers.0.self_attn.o_proj.weight"
        tensor = next(tensor for tensor in ming.read_source_tensors(self.root) if tensor.name == name)
        with tensor.path.open("r+b") as source:
            source.seek(tensor.offset)
            source.write(struct.pack("<f", 1e10))

        output = self.root / "result.gguf"
        with self.assertRaisesRegex(ValueError, "o_proj.weight.*overflow.*f16"):
            ming.convert(self.root, output, target_format="f16")
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob("*.partial")), [])


if __name__ == "__main__":
    unittest.main()
