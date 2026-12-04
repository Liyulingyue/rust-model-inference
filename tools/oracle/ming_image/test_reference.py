import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from tools.converter.utils import gguf
from tools.oracle.ming_image.reference import load_bailing_pack, trace_bailing_router
from tools.oracle.ming_image.same_weights import read_pack


class StableBailingRouterTests(unittest.TestCase):
    def test_stable_router_uses_bf16_logits_without_autocast(self):
        gate = torch.nn.Linear(2, 4, bias=False)
        torch.nn.init.zeros_(gate.weight)
        gate.expert_bias = torch.zeros(4, dtype=torch.bfloat16)
        gate.routed_scaling_factor = 2.5
        gate.forward = lambda hidden: (
            torch.tensor([[0, 1]]), torch.tensor([[1.25, 1.25]]),
            torch.nn.functional.linear(hidden.float(), gate.weight),
        )
        config = SimpleNamespace(n_group=2, topk_group=1, num_experts=4, num_experts_per_tok=2)
        mlp = SimpleNamespace(config=config, gate=gate, image_gate=gate, audio_gate=gate)
        out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        trace_bailing_router(out, SimpleNamespace(mlp=mlp), 0, stable=True)

        ids, weights, logits = gate(torch.ones((1, 2), dtype=torch.bfloat16))

        self.assertEqual(logits.dtype, torch.bfloat16)
        self.assertEqual(ids.tolist(), [[0, 1]])
        self.assertEqual(weights.dtype, torch.float32)
        torch.testing.assert_close(weights, torch.tensor([[1.25, 1.25]]))


class BailingPackTests(unittest.TestCase):
    def test_linear_keeps_dequantized_f32_weights_under_autocast(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "mllm").mkdir()
        (root / "mllm/tokenizer.json").write_text("{}")
        path = root / "bailing.gguf"
        prefix = "model.model.layers.0."
        writer = gguf.GgufWriter(path)
        writer.add_meta("general.architecture", "ming_image")
        writer.add_meta("ming_image.contract", gguf.model_metadata_value(1))
        writer.add_meta("ming_image.tokenizer_json", "{}")
        scale = struct.unpack("<e", struct.pack("<e", 0.37))[0]
        codes = [1, 3, *range(-15, 15)]
        writer.add_tensor(f"mllm.{prefix}0.weight", gguf.GGML_Q8_0, (32, 1),
                          struct.pack("<e32b", scale, *codes))
        writer.write()

        linear = torch.nn.Sequential(torch.nn.Linear(32, 1, bias=False, device="meta"))
        weights = read_pack(root, path)
        load_bailing_pack(linear, prefix, weights, torch.device("cpu"))
        expected = torch.tensor(codes, dtype=torch.float32).view(1, -1) * scale
        torch.testing.assert_close(linear[0].weight, expected, rtol=0, atol=0)
        inputs = torch.zeros((1, 32), dtype=torch.bfloat16)
        inputs[0, :2] = torch.tensor([-3, 1], dtype=inputs.dtype)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            output = linear(inputs)
        torch.testing.assert_close(output, (inputs.float() @ expected.T).bfloat16(), rtol=0, atol=1e-5)
