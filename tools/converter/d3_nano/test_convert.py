import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.converter.d3_nano.convert import main  # noqa: F401 - CLI module import
from tools.converter.d3_turbo.convert import CONFIG_FILES, convert
from tools.converter.utils.gguf import (
    GGML_BF16,
    GGML_F32,
    f32_to_bf16,
    read_gguf_directory,
)


def save(path, tensors):
    header, data = {}, bytearray()
    for name, shape, values, dtype in tensors:
        payload = values.astype("<f4").tobytes()
        if dtype == "BF16":
            payload = f32_to_bf16(payload)
        start = len(data)
        data.extend(payload)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [start, len(data)],
        }
    encoded = json.dumps(header).encode()
    path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + data)


class D3NanoConversion(unittest.TestCase):
    def test_single_file_contract_and_manifest_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in CONFIG_FILES:
                (root / name).write_text("{}")
            (root / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_5",
                        "text_config": {
                            "hidden_size": 2048,
                            "num_hidden_layers": 24,
                        },
                    }
                )
            )
            (root / "decision_config.json").write_text(
                json.dumps(
                    {
                        "format_id": "d3-code-readout-v1",
                        "attention_mode": "prefix_bidir",
                        "base_model": "Qwen/Qwen3.5-2B",
                    }
                )
            )
            matrix = np.linspace(-1, 1, 64, dtype=np.float32).reshape(1, 64)
            save(
                root / "model.safetensors",
                [("language_model.test.weight", [1, 64], matrix, "BF16")],
            )
            head = np.zeros((255, 2048), dtype=np.float32)
            save(
                root / "readout.safetensors",
                [("weight", list(head.shape), head, "F32")],
            )
            files = [*CONFIG_FILES, "model.safetensors", "readout.safetensors"]
            manifest = {
                "model_name": "d3.1-nano",
                "repo_id": "vllm-sr/d3.1-nano",
                "files_sha256": {
                    name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                    for name in files
                },
                "files_bytes": {name: (root / name).stat().st_size for name in files},
            }
            (root / "MODEL_MANIFEST.json").write_text(json.dumps(manifest))
            output = root / "nano.gguf"
            convert(root, output, "bf16", architecture="d3_nano")
            metadata, tensors = read_gguf_directory(output)
            self.assertEqual(metadata["general.architecture"], "d3_nano")
            self.assertEqual(metadata["general.name"], "vllm-sr/d3.1-nano")
            self.assertIn("d3_nano.config.json", metadata)
            self.assertEqual(tensors["language_model.test.weight"][0], GGML_BF16)
            self.assertEqual(tensors["weight"][0], GGML_F32)
            self.assertNotIn("d3_turbo.config.json", metadata)

            with self.assertRaisesRegex(ValueError, "selects d3_nano"):
                convert(root, root / "wrong-arch.gguf", "bf16", architecture="d3_turbo")

            manifest["files_sha256"]["model.safetensors"] = "0" * 64
            (root / "MODEL_MANIFEST.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "MODEL_MANIFEST"):
                convert(root, root / "bad.gguf", "bf16")


if __name__ == "__main__":
    unittest.main()
