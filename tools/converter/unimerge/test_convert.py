import hashlib
import tempfile
import unittest
from pathlib import Path

from tools.converter.unimerge.convert import identify, load_manifest, quantize_args


class SourceTests(unittest.TestCase):
    def test_q2_k_preserves_attention_and_recurrent_projections(self):
        flag, override, up_flag, up_override = quantize_args("q2_k", "2B")
        pattern, dtype = override.split("=")
        self.assertEqual((flag, dtype), ("--tensor-type", "q4_k"))
        self.assertRegex("blk.0.attn_gate.weight", pattern)
        self.assertRegex("blk.0.ssm_out.weight", pattern)
        self.assertEqual((up_flag, up_override), ("--tensor-type", "ffn_up=q3_k"))
        self.assertNotRegex("blk.0.ffn_gate.weight", pattern)
        self.assertEqual(quantize_args("q4_k_m", "4B"), [])

    def test_q4_0_limits_q5_k_to_2b_qkv(self):
        self.assertEqual(quantize_args("q4_0", "2B"), ["--tensor-type", "attn_qkv=q5_k"])
        self.assertEqual(quantize_args("q4_0", "4B"), [])

    def test_q4_1_raises_sensitive_projections_on_2b(self):
        self.assertEqual(quantize_args("q4_1", "2B"), [
            "--tensor-type", "(ssm_out|ffn_up|ffn_down)=q5_k",
            "--tensor-type", "attn_qkv=q6_k",
        ])
        self.assertEqual(quantize_args("q4_1", "4B"), [])

    def test_9b_mixed_precision(self):
        base = quantize_args("q2_k", "2B")
        self.assertEqual(quantize_args("q2_k", "4B"), base)
        self.assertEqual(quantize_args("q2_k", "9B"), [
            "--tensor-type", "(attn_|ssm_)=q4_k",
            "--tensor-type", "(ffn_up|ffn_down)=q4_k",
            "--token-embedding-type", "q6_k",
        ])
        self.assertEqual(quantize_args("iq4_xs", "9B"), ["--token-embedding-type", "q6_k"])
        q8 = ["--token-embedding-type", "q8_0"]
        self.assertEqual(quantize_args("q3_k_m", "9B"), q8 + ["--tensor-type", "(attn_|ssm_)=q5_k"])
        self.assertEqual(quantize_args("q4_k_m", "9B"), q8 + ["--tensor-type", "(attn_qkv|ssm_)=q5_k"])
        self.assertEqual(quantize_args("q5_k_m", "9B"), q8)
        self.assertEqual(quantize_args("q6_k", "9B"), q8 + ["--tensor-type", "(attn_qkv|ssm_)=q8_0"])
        for fmt in ("q4_0", "q4_1", "iq4_nl"):
            self.assertEqual(quantize_args(fmt, "9B"), [])
        for size in ("2B", "4B"):
            for fmt in ("q3_k_m", "q4_k_m", "q5_k_m", "q6_k", "iq4_xs"):
                self.assertEqual(quantize_args(fmt, size), [])

    def test_collection(self):
        manifest = load_manifest()
        self.assertEqual(
            set(manifest["models"]),
            {
                f"UniMerge-Qwen3.5-{size}B-{variant}"
                for size in (2, 4, 9)
                for variant in ("DomainMix-16in1", "General-10in1")
            },
        )

    def test_matching_files_and_mixed_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
            files = ["config.json", "chat_template.jinja", "model.safetensors.index.json"]
            for name in shards + files:
                (source / name).write_text(name)
            hashes = {name: hashlib.sha256(name.encode()).hexdigest() for name in files + shards}
            manifest = {
                "common": {"chat_template.jinja": hashes["chat_template.jinja"]},
                "sizes": {"4B": {name: hashes[name] for name in files if name.endswith(".json")}},
                "models": {"test": {"size": "4B", "shards": {n: hashes[n] for n in shards}}},
            }
            self.assertEqual(identify(source, manifest), "test")
            manifest["models"]["test"]["readme"] = hashlib.sha256(b"pinned card").hexdigest()
            (source / "README.md").write_text("pinned card")
            self.assertEqual(identify(source, manifest), "test")
            for extra in ("processor_config.json", "hf_quant_config.json", "added_tokens.json",
                          "generation_config.json", "README.md"):
                with self.subTest(extra=extra):
                    (source / extra).write_text("{}")
                    with self.assertRaisesRegex(ValueError, extra):
                        identify(source, manifest)
                    (source / extra).unlink()
            index = "model.safetensors.index.json"
            expected = manifest["sizes"]["4B"].pop(index)
            with self.assertRaisesRegex(ValueError, index):
                identify(source, manifest)
            manifest["sizes"]["4B"][index] = expected
            for name in files + shards:
                with self.subTest(name=name):
                    (source / name).write_text("other checkpoint")
                    with self.assertRaises(ValueError):
                        identify(source, manifest)
                    (source / name).write_text(name)
            (source / shards[1]).unlink()
            with self.assertRaises(ValueError):
                identify(source, manifest)
