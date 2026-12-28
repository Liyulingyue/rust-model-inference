#!/usr/bin/env python3
"""Run with: uv run --with numpy python tools/converter/breeze/test_convert_breeze.py."""

import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from tools.converter.breeze import convert_breeze


def safetensors(path, tensors):
    header, payload = {}, bytearray()
    for name, dtype, shape, raw in tensors:
        start = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(payload)]}
    raw_header = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + payload)


def read_gguf(path):
    """Independent parser for the GGUF scalar metadata and unquantized test tensors."""
    with path.open("rb") as source:
        def number(fmt):
            return struct.unpack(fmt, source.read(struct.calcsize(fmt)))[0]

        def string():
            return source.read(number("<Q")).decode()

        assert source.read(4) == b"GGUF"
        assert number("<I") == 3
        count, metadata_count = number("<Q"), number("<Q")
        metadata = {}
        for _ in range(metadata_count):
            key, kind = string(), number("<I")
            metadata[key] = string() if kind == 8 else number({4: "<I", 10: "<Q"}[kind])
        directory = {}
        for _ in range(count):
            name = string()
            dims = tuple(number("<Q") for _ in range(number("<I")))
            directory[name] = (dims, number("<I"), number("<Q"))
        data_start = (source.tell() + 31) // 32 * 32
        tensors = {}
        for name, (dims, kind, offset) in directory.items():
            elements = 1
            for dim in dims:
                elements *= dim
            source.seek(data_start + offset)
            if kind == 2:  # Q4_0: 18 bytes per 32-element block
                bytes_len = (elements // 32) * 18
            elif kind == 8:  # Q8_0: 34 bytes per 32-element block
                bytes_len = (elements // 32) * 34
            elif kind == 12:  # Q4_K: 144 bytes per 256-element super-block
                bytes_len = (elements // 256) * 144
            elif kind == 14:  # Q6_K: 210 bytes per 256-element super-block
                bytes_len = (elements // 256) * 210
            else:
                bytes_len = elements * {0: 4, 1: 2, 30: 2}[kind]
            tensors[name] = (dims, kind, source.read(bytes_len))
    return metadata, tensors


class ConversionTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(convert_breeze, "Breeze converter has not been implemented")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model = Path(self.tmp.name) / "model"
        self.model.mkdir()
        (self.model / "audio_tokenizer").mkdir()
        self.out = Path(self.tmp.name) / "output"
        self.config = '{\n "model_type": "breeze", "architectures": ["BreezeForConditionalGeneration"]\n}\n'
        self.tokenizer = '{ "version": "1.0", "model": {"type":"BPE", "vocab":{"你":0}, "merges":[]} }\n'
        self.audio_config = '{ "model_type": "qwen3_tts_tokenizer_12hz", "architectures":["Qwen3TTSTokenizerV2Model"] }\n'
        (self.model / "config.json").write_text(self.config)
        (self.model / "tokenizer.json").write_text(self.tokenizer)
        (self.model / "audio_tokenizer/config.json").write_text(self.audio_config)
        # Includes signed zero and a NaN payload to detect accidental float conversion.
        safetensors(self.model / "first.safetensors", [
            ("backbone_model.layers.0.weight", "BF16", [2, 3], bytes.fromhex("0000803f0080817f7fff80bf")),
            ("codec_model.legacy.initialized", "F32", [1], bytes.fromhex("0000803f")),
        ])
        safetensors(self.model / "second.safetensors", [
            ("text_encoder.weight", "BF16", [1], bytes.fromhex("003f")),
        ])
        safetensors(self.model / "audio_tokenizer/model.safetensors", [
            ("decoder.conv.weight", "F32", [1, 2, 1], bytes.fromhex("0000803f0100c07f")),
        ])
        self.index = {
            "metadata": {"total_size": 18},
            "weight_map": {
                "backbone_model.layers.0.weight": "first.safetensors",
                "codec_model.legacy.initialized": "first.safetensors",
                "text_encoder.weight": "second.safetensors",
            },
        }
        self.write_index()

    def write_index(self):
        (self.model / "model.safetensors.index.json").write_text(json.dumps(self.index))

    def reject(self, pattern):
        with self.assertRaisesRegex((ValueError, FileNotFoundError), pattern):
            convert_breeze.convert(self.model, self.out)
        self.assertFalse(self.out.exists() and any(self.out.iterdir()))

    def test_roundtrip_preserves_metadata_names_dims_types_and_raw_bytes(self):
        main, codec = convert_breeze.convert(self.model, self.out)
        self.assertEqual((main.name, codec.name), ("breeze-tts-2-BF16.gguf", "breeze-tts-2-mmproj-F32.gguf"))
        metadata, tensors = read_gguf(main)
        self.assertEqual(metadata["general.architecture"], "breeze")
        self.assertEqual(metadata["breeze.config"], self.config)
        self.assertEqual(metadata["breeze.tokenizer_json"], self.tokenizer)
        self.assertEqual(tensors, {
            "backbone_model.layers.0.weight": ((3, 2), 30, bytes.fromhex("0000803f0080817f7fff80bf")),
            "codec_model.legacy.initialized": ((1,), 0, bytes.fromhex("0000803f")),
            "text_encoder.weight": ((1,), 30, bytes.fromhex("003f")),
        })
        metadata, tensors = read_gguf(codec)
        self.assertEqual(metadata["general.architecture"], "breeze_audio")
        self.assertEqual(metadata["breeze_audio.config"], self.audio_config)
        self.assertEqual(tensors, {"decoder.conv.weight": ((1, 2, 1), 0, bytes.fromhex("0000803f0100c07f"))})

    def test_q8_0_quantises_learned_2d_weights_and_keeps_codec_model_f32(self):
        main, codec = convert_breeze.convert(self.model, self.out, main_quant="q8_0")
        self.assertEqual((main.name, codec.name), ("breeze-tts-2-Q8_0.gguf", "breeze-tts-2-mmproj-F32.gguf"))
        metadata, tensors = read_gguf(main)
        self.assertEqual(metadata["general.architecture"], "breeze")
        # backbone_model.layers.0.weight is shape (2,3) BF16 learned -> Q8_0
        # gguf_dims reverses: (3, 2) and Q8_0 (kind=8) block size 32 -> nbytes 0
        # since 6 elements not a multiple of 32, the converter should reject.
        # Actually 6 < 32 so Q8_0 cannot apply; the tensor falls back to BF16.
        self.assertEqual(tensors["backbone_model.layers.0.weight"][0], (3, 2))
        self.assertEqual(tensors["backbone_model.layers.0.weight"][1], 30)
        # codec_model.* stays F32 even under main_quant=q8_0
        self.assertEqual(tensors["codec_model.legacy.initialized"], ((1,), 0, bytes.fromhex("0000803f")))
        # text_encoder.weight shape (1,) is not 2D learned, stays BF16
        self.assertEqual(tensors["text_encoder.weight"], ((1,), 30, bytes.fromhex("003f")))

    def _bf16_packed(self, f32_weight):
        """Take the top 16 bits of each F32 word to form a BF16 byte stream."""
        f32_bits = f32_weight.view(np.uint32)
        bf16_bits = (f32_bits >> np.uint32(16)).astype("<u2")
        return bf16_bits.tobytes()

    def test_q8_0_actually_quantises_wide_2d_weight(self):
        # Replace the shard with a learned 2D weight whose row width is a
        # multiple of 32 so it goes through the Q8_0 path.
        weight = np.arange(128, dtype=np.float32).reshape(2, 64) - 64
        bf16_packed = self._bf16_packed(weight)
        safetensors(self.model / "first.safetensors", [
            ("backbone_model.layers.0.weight", "BF16", [2, 64], bf16_packed),
            ("codec_model.legacy.initialized", "F32", [1], bytes.fromhex("0000803f")),
        ])
        self.index["metadata"]["total_size"] = len(bf16_packed) + 4 + 2
        self.index["weight_map"] = {
            "backbone_model.layers.0.weight": "first.safetensors",
            "codec_model.legacy.initialized": "first.safetensors",
            "text_encoder.weight": "second.safetensors",
        }
        self.write_index()
        main, _ = convert_breeze.convert(self.model, self.out, main_quant="q8_0")
        metadata, tensors = read_gguf(main)
        # 128-element (2,64) -> gguf dims (64, 2), Q8_0 kind=8, 128/32=4 blocks, 4*34=136 bytes
        self.assertEqual(tensors["backbone_model.layers.0.weight"][0], (64, 2))
        self.assertEqual(tensors["backbone_model.layers.0.weight"][1], 8)
        self.assertEqual(len(tensors["backbone_model.layers.0.weight"][2]), 136)

    def test_q4_0_uses_ggml_signed_scale_and_nibble_rounding(self):
        values = np.zeros(32, dtype=np.float32)
        values[:2] = [8.0, -7.0]
        payload = convert_breeze.quantize_q4_0(values)
        self.assertEqual(payload[:2], bytes.fromhex("00bc"))  # d = 8 / -8
        self.assertEqual(payload[2], 0x80)  # element 0=0, element 16=8
        self.assertEqual(payload[3], 0x8F)  # element 1=15, element 17=8

        halfway = np.zeros(32, dtype=np.float32)
        halfway[:2] = [8.0, 0.5]  # scaled second value is -0.5
        self.assertEqual(convert_breeze.quantize_q4_0(halfway)[3], 0x87)

        zero_payload = convert_breeze.quantize_q4_0(np.zeros(32, dtype=np.float32))
        self.assertEqual(zero_payload[:2], bytes.fromhex("0080"))
        self.assertEqual(zero_payload[2:], bytes([0x88]) * 16)

    def test_q4_0_quantises_wide_2d_weight(self):
        weight = np.arange(128, dtype=np.float32).reshape(2, 64) - 64
        bf16_packed = self._bf16_packed(weight)
        safetensors(self.model / "first.safetensors", [
            ("backbone_model.layers.0.weight", "BF16", [2, 64], bf16_packed),
            ("codec_model.legacy.initialized", "F32", [1], bytes.fromhex("0000803f")),
        ])
        self.index["metadata"]["total_size"] = len(bf16_packed) + 4 + 2
        self.index["weight_map"] = {
            "backbone_model.layers.0.weight": "first.safetensors",
            "codec_model.legacy.initialized": "first.safetensors",
            "text_encoder.weight": "second.safetensors",
        }
        self.write_index()
        main, codec = convert_breeze.convert(self.model, self.out, main_quant="q4_0")
        self.assertEqual((main.name, codec.name), ("breeze-tts-2-Q4_0.gguf", "breeze-tts-2-mmproj-F32.gguf"))
        metadata, tensors = read_gguf(main)
        # Q4_0 kind=2, 128/32=4 blocks * 18 = 72 bytes
        self.assertEqual(tensors["backbone_model.layers.0.weight"][0], (64, 2))
        self.assertEqual(tensors["backbone_model.layers.0.weight"][1], 2)
        self.assertEqual(len(tensors["backbone_model.layers.0.weight"][2]), 72)
        # codec_model.* still F32
        self.assertEqual(tensors["codec_model.legacy.initialized"], ((1,), 0, bytes.fromhex("0000803f")))

    def test_codec_q8_0_quantises_learned_2d_weights(self):
        # audio codec F32 source, learned 2D weight goes to Q8_0
        weight = np.arange(64, dtype=np.float32).reshape(2, 32)
        safetensors(self.model / "audio_tokenizer" / "model.safetensors", [
            ("decoder.conv.weight", "F32", [2, 32], weight.tobytes()),
        ])
        _, codec = convert_breeze.convert(self.model, self.out, codec_quant="q8_0")
        self.assertEqual(codec.name, "breeze-tts-2-mmproj-Q8_0.gguf")
        metadata, tensors = read_gguf(codec)
        # learned 2D weight row_width=32 -> Q8_0, kind=8, 64/32=2 blocks, 68 bytes
        self.assertEqual(tensors["decoder.conv.weight"][0], (32, 2))
        self.assertEqual(tensors["decoder.conv.weight"][1], 8)
        self.assertEqual(len(tensors["decoder.conv.weight"][2]), 68)

    def test_q4_mixed_keeps_floor_layers_and_quantises_the_rest(self):
        # q4_mixed protects embeddings/lm_head and the first few layers
        # of text_encoder, depth_decoder and backbone_model; the rest of
        # the learned 2D weights go to Q4_0.  codec_model.* stays F32.
        bf16_bytes = lambda n: (b"\x00\x3f" * n)
        # Q4_0 row width has to be a multiple of 32 — pick a [4, 32] / [32, 4]
        # width so the 2D weight is eligible for block quantisation.
        safetensors(self.model / "first.safetensors", [
            ("codec_model.legacy.initialized", "F32", [1], bytes.fromhex("0000803f")),
            # backbone_model.layers.0 (floor): BF16 retained
            ("backbone_model.layers.0.weight", "BF16", [2, 3], bf16_bytes(6)),
            # backbone_model.layers.5 (above floor): Q4_0
            ("backbone_model.layers.5.weight", "BF16", [4, 32], bf16_bytes(128)),
        ])
        safetensors(self.model / "second.safetensors", [
            ("text_encoder.weight", "BF16", [1], bf16_bytes(1)),
            # text_encoder.layers.2 (floor): BF16 retained
            ("text_encoder.layers.2.attn_q.weight", "BF16", [4, 4], bf16_bytes(16)),
            # text_encoder.layers.10 (above floor): Q4_0
            ("text_encoder.layers.10.attn_q.weight", "BF16", [4, 32], bf16_bytes(128)),
            # lm_head anchored: BF16
            ("lm_head.weight", "BF16", [2, 2], bf16_bytes(4)),
        ])
        self.index["weight_map"] = {
            "backbone_model.layers.0.weight": "first.safetensors",
            "backbone_model.layers.5.weight": "first.safetensors",
            "codec_model.legacy.initialized": "first.safetensors",
            "text_encoder.weight": "second.safetensors",
            "text_encoder.layers.2.attn_q.weight": "second.safetensors",
            "text_encoder.layers.10.attn_q.weight": "second.safetensors",
            "lm_head.weight": "second.safetensors",
        }
        # total_size = sum of all safetensor tensors (BF16 = 2 bytes/elem,
        # F32 = 4 bytes/elem).
        first_size = 12 + (4 * 32 * 2) + 4  # backbone_model.layers.0 + .5 + codec_model
        second_size = 2 + (4 * 4 * 2) + (4 * 32 * 2) + (2 * 2 * 2)
        self.index["metadata"]["total_size"] = first_size + second_size
        self.write_index()
        main, codec = convert_breeze.convert(self.model, self.out, main_quant="q4_mixed")
        self.assertEqual((main.name, codec.name), ("breeze-tts-2-Q4_MIXED.gguf", "breeze-tts-2-mmproj-F32.gguf"))
        metadata, tensors = read_gguf(main)
        # floor layers: kind=30 (BF16), bytes verbatim
        self.assertEqual(tensors["backbone_model.layers.0.weight"], ((3, 2), 30, bf16_bytes(6)))
        self.assertEqual(tensors["text_encoder.layers.2.attn_q.weight"], ((4, 4), 30, bf16_bytes(16)))
        # lm_head anchored: BF16
        self.assertEqual(tensors["lm_head.weight"], ((2, 2), 30, bf16_bytes(4)))
        # above floor: kind=2 (Q4_0)
        q4_kind = 2
        for above in ("backbone_model.layers.5.weight", "text_encoder.layers.10.attn_q.weight"):
            entry = tensors[above]
            self.assertEqual(entry[1], q4_kind, f"{above}: expected Q4_0 kind, got {entry[1]}")
            self.assertGreater(len(entry[2]), 0)
        # codec model still F32
        self.assertEqual(tensors["codec_model.legacy.initialized"], ((1,), 0, bytes.fromhex("0000803f")))

    def test_q8_mixed_floors_layers_to_q8_0_and_quantises_the_rest_to_q4_0(self):
        # q8_mixed shares the q4_mixed floor selection but quantises floor
        # layers to Q8_0 instead of keeping BF16; above-floor layers still
        # go to Q4_0.  codec_model.* stays F32.
        bf16_bytes = lambda n: (b"\x00\x3f" * n)
        safetensors(self.model / "first.safetensors", [
            ("codec_model.legacy.initialized", "F32", [1], bytes.fromhex("0000803f")),
            # backbone_model.layers.0 (floor): Q8_0 this time
            ("backbone_model.layers.0.weight", "BF16", [4, 32], bf16_bytes(128)),
            # backbone_model.layers.5 (above floor): Q4_0
            ("backbone_model.layers.5.weight", "BF16", [4, 32], bf16_bytes(128)),
        ])
        safetensors(self.model / "second.safetensors", [
            ("text_encoder.weight", "BF16", [1], bf16_bytes(1)),
            # text_encoder.layers.10 (above floor): Q4_0
            ("text_encoder.layers.10.attn_q.weight", "BF16", [4, 32], bf16_bytes(128)),
            # lm_head anchored: Q8_0 (floor) under q8_mixed
            ("lm_head.weight", "BF16", [4, 32], bf16_bytes(128)),
        ])
        self.index["weight_map"] = {
            "backbone_model.layers.0.weight": "first.safetensors",
            "backbone_model.layers.5.weight": "first.safetensors",
            "codec_model.legacy.initialized": "first.safetensors",
            "text_encoder.weight": "second.safetensors",
            "text_encoder.layers.10.attn_q.weight": "second.safetensors",
            "lm_head.weight": "second.safetensors",
        }
        first_size = (4 * 32 * 2) + (4 * 32 * 2) + 4
        second_size = 2 + (4 * 32 * 2) + (4 * 32 * 2)
        self.index["metadata"]["total_size"] = first_size + second_size
        self.write_index()
        main, codec = convert_breeze.convert(self.model, self.out, main_quant="q8_mixed")
        self.assertEqual((main.name, codec.name), ("breeze-tts-2-Q8_MIXED.gguf", "breeze-tts-2-mmproj-F32.gguf"))
        metadata, tensors = read_gguf(main)
        q8_kind = 8
        q4_kind = 2
        # floor layers quantise to Q8_0 (kind=8), payload is block-encoded
        for floor in ("backbone_model.layers.0.weight", "lm_head.weight"):
            entry = tensors[floor]
            self.assertEqual(entry[1], q8_kind, f"{floor}: expected Q8_0 kind, got {entry[1]}")
            # Q8_0: 4 rows x 1 block/row x 34 bytes/block (2 f16 scale + 32 quants)
            self.assertEqual(len(entry[2]), 4 * 34)
        # above floor: kind=2 (Q4_0)
        for above in ("backbone_model.layers.5.weight", "text_encoder.layers.10.attn_q.weight"):
            entry = tensors[above]
            self.assertEqual(entry[1], q4_kind, f"{above}: expected Q4_0 kind, got {entry[1]}")
            self.assertGreater(len(entry[2]), 0)
        # codec model still F32
        self.assertEqual(tensors["codec_model.legacy.initialized"], ((1,), 0, bytes.fromhex("0000803f")))

    def test_qk_mixed_hidden_to_q4_k_floors_to_q8_0_narrow_falls_back(self):
        # qk_mixed: above-floor hidden matrices with 256-multiple row width
        # go to Q4_K (kind=12); floor layers go to Q8_0; above-floor
        # tensors too narrow for a super-block fall back to Q8_0.
        bf16_bytes = lambda n: (b"\x00\x3f" * n)
        safetensors(self.model / "first.safetensors", [
            ("codec_model.legacy.initialized", "F32", [1], bytes.fromhex("0000803f")),
            # backbone_model.layers.0 (floor): Q8_0
            ("backbone_model.layers.0.weight", "BF16", [4, 32], bf16_bytes(128)),
            # backbone_model.layers.5 (above floor, width 256): Q4_K
            ("backbone_model.layers.5.weight", "BF16", [4, 256], bf16_bytes(1024)),
        ])
        safetensors(self.model / "second.safetensors", [
            ("text_encoder.weight", "BF16", [1], bf16_bytes(1)),
            # text_encoder.layers.10 (above floor, width 32 -- no super-block):
            # falls back to Q8_0
            ("text_encoder.layers.10.attn_q.weight", "BF16", [4, 32], bf16_bytes(128)),
            # lm_head anchored (floor): Q8_0
            ("lm_head.weight", "BF16", [4, 32], bf16_bytes(128)),
        ])
        self.index["weight_map"] = {
            "backbone_model.layers.0.weight": "first.safetensors",
            "backbone_model.layers.5.weight": "first.safetensors",
            "codec_model.legacy.initialized": "first.safetensors",
            "text_encoder.weight": "second.safetensors",
            "text_encoder.layers.10.attn_q.weight": "second.safetensors",
            "lm_head.weight": "second.safetensors",
        }
        first_size = (4 * 32 * 2) + (4 * 256 * 2) + 4
        second_size = 2 + (4 * 32 * 2) + (4 * 32 * 2)
        self.index["metadata"]["total_size"] = first_size + second_size
        self.write_index()
        main, codec = convert_breeze.convert(self.model, self.out, main_quant="qk_mixed")
        self.assertEqual((main.name, codec.name), ("breeze-tts-2-QK_MIXED.gguf", "breeze-tts-2-mmproj-F32.gguf"))
        metadata, tensors = read_gguf(main)
        # above floor, super-block width: kind=12 (Q4_K); 4 rows x 144 B/super-block
        wide = tensors["backbone_model.layers.5.weight"]
        self.assertEqual(wide[1], 12)
        self.assertEqual(len(wide[2]), 4 * 144)
        # floor layers: kind=8 (Q8_0), 4 rows x 34 B/block
        for floor in ("backbone_model.layers.0.weight", "lm_head.weight"):
            entry = tensors[floor]
            self.assertEqual(entry[1], 8, f"{floor}: expected Q8_0 kind, got {entry[1]}")
            self.assertEqual(len(entry[2]), 4 * 34)
        # above floor but too narrow for Q4_K: falls back to Q8_0
        narrow = tensors["text_encoder.layers.10.attn_q.weight"]
        self.assertEqual(narrow[1], 8)
        self.assertEqual(len(narrow[2]), 4 * 34)
        # codec model still F32
        self.assertEqual(tensors["codec_model.legacy.initialized"], ((1,), 0, bytes.fromhex("0000803f")))

    def test_q6_k_full_replacement_wide_q6_k_narrow_q8_0_no_floor_exempt(self):
        # q6_k full replacement: every quantisable learned 2D weight with
        # a 256-multiple row width goes to Q6_K (kind=14) -- floor layers
        # (layers.0, lm_head) are NOT exempt; narrow rows fall back to Q8_0.
        bf16_bytes = lambda n: (b"\x00\x3f" * n)
        safetensors(self.model / "first.safetensors", [
            ("codec_model.legacy.initialized", "F32", [1], bytes.fromhex("0000803f")),
            # backbone_model.layers.0 (floor, but full replacement): Q6_K
            ("backbone_model.layers.0.weight", "BF16", [4, 256], bf16_bytes(1024)),
        ])
        safetensors(self.model / "second.safetensors", [
            ("text_encoder.weight", "BF16", [1], bf16_bytes(1)),
            # text_encoder.layers.10 (width 32 -- no super-block): Q8_0
            ("text_encoder.layers.10.attn_q.weight", "BF16", [4, 32], bf16_bytes(128)),
            # lm_head anchored (floor, but full replacement): Q6_K
            ("lm_head.weight", "BF16", [4, 256], bf16_bytes(1024)),
        ])
        self.index["weight_map"] = {
            "backbone_model.layers.0.weight": "first.safetensors",
            "codec_model.legacy.initialized": "first.safetensors",
            "text_encoder.weight": "second.safetensors",
            "text_encoder.layers.10.attn_q.weight": "second.safetensors",
            "lm_head.weight": "second.safetensors",
        }
        first_size = (4 * 256 * 2) + 4
        second_size = 2 + (4 * 32 * 2) + (4 * 256 * 2)
        self.index["metadata"]["total_size"] = first_size + second_size
        self.write_index()
        main, codec = convert_breeze.convert(self.model, self.out, main_quant="q6_k")
        self.assertEqual((main.name, codec.name), ("breeze-tts-2-Q6_K.gguf", "breeze-tts-2-mmproj-F32.gguf"))
        metadata, tensors = read_gguf(main)
        # floor-or-not, super-block width: kind=14 (Q6_K); 4 rows x 210 B/super-block
        for wide in ("backbone_model.layers.0.weight", "lm_head.weight"):
            entry = tensors[wide]
            self.assertEqual(entry[1], 14, f"{wide}: expected Q6_K kind, got {entry[1]}")
            self.assertEqual(len(entry[2]), 4 * 210)
        # too narrow for a super-block: falls back to Q8_0 (kind=8, 4 x 34 B)
        narrow = tensors["text_encoder.layers.10.attn_q.weight"]
        self.assertEqual(narrow[1], 8)
        self.assertEqual(len(narrow[2]), 4 * 34)
        # codec model still F32
        self.assertEqual(tensors["codec_model.legacy.initialized"], ((1,), 0, bytes.fromhex("0000803f")))

    def test_f16_target_re_encodes_bf16_sources(self):
        main, _ = convert_breeze.convert(self.model, self.out, main_quant="f16")
        self.assertEqual(main.name, "breeze-tts-2-F16.gguf")
        metadata, tensors = read_gguf(main)
        # BF16 source -> F16 (kind=1) for non-codec tensors
        self.assertEqual(tensors["backbone_model.layers.0.weight"][1], 1)
        # 6 BF16 elements -> 6 F16 elements = 12 bytes
        self.assertEqual(len(tensors["backbone_model.layers.0.weight"][2]), 12)
        # codec_model stays F32
        self.assertEqual(tensors["codec_model.legacy.initialized"][1], 0)
        # text_encoder stays F16
        self.assertEqual(tensors["text_encoder.weight"][1], 1)

    def test_f32_target_re_encodes_bf16_sources(self):
        main, _ = convert_breeze.convert(self.model, self.out, main_quant="f32")
        self.assertEqual(main.name, "breeze-tts-2-F32.gguf")
        metadata, tensors = read_gguf(main)
        self.assertEqual(tensors["backbone_model.layers.0.weight"][1], 0)
        # 6 BF16 elements -> 6 F32 elements = 24 bytes
        self.assertEqual(len(tensors["backbone_model.layers.0.weight"][2]), 24)

    def test_rejects_unknown_quant(self):
        with self.assertRaisesRegex(ValueError, "unsupported --quant"):
            convert_breeze.convert(self.model, self.out, main_quant="bogus")
        with self.assertRaisesRegex(ValueError, "unsupported --codec-quant"):
            convert_breeze.convert(self.model, self.out, codec_quant="bogus")

    def test_rejects_missing_or_wrong_shard_membership_and_total_size(self):
        self.index["weight_map"]["text_encoder.weight"] = "first.safetensors"
        self.write_index()
        self.reject("index|shard")
        self.index["weight_map"]["text_encoder.weight"] = "second.safetensors"
        self.index["metadata"]["total_size"] = 20
        self.write_index()
        self.reject("total_size")

    def test_rejects_swapped_shard_mapping_and_external_metadata_symlink(self):
        self.index["weight_map"]["text_encoder.weight"] = "first.safetensors"
        self.index["weight_map"]["backbone_model.layers.0.weight"] = "second.safetensors"
        self.write_index()
        self.reject("index|shard")
        self.index["weight_map"]["text_encoder.weight"] = "second.safetensors"
        self.index["weight_map"]["backbone_model.layers.0.weight"] = "first.safetensors"
        self.write_index()
        config = self.model / "config.json"
        outside = Path(self.tmp.name) / "outside-config.json"
        outside.write_bytes(config.read_bytes())
        config.unlink()
        config.symlink_to(outside)
        self.reject("escape|outside")

    def test_rejects_nonfinite_metadata_and_noncontiguous_tensor_ranges(self):
        (self.model / "config.json").write_text('{"model_type":"breeze","rms_norm_eps":NaN}')
        self.reject("JSON")
        (self.model / "config.json").write_text(self.config)
        shard = self.model / "second.safetensors"
        header = json.dumps({"text_encoder.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [2, 4]}}).encode()
        shard.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 4)
        self.reject("range|offset|gap")

    def test_rejects_traversal_absolute_and_symlink_input_paths(self):
        outside = Path(self.tmp.name) / "outside.safetensors"
        outside.write_bytes((self.model / "second.safetensors").read_bytes())
        (self.model / "link.safetensors").symlink_to(outside)
        for shard in ("../outside.safetensors", str(outside), "link.safetensors"):
            with self.subTest(shard=shard):
                self.index["weight_map"]["text_encoder.weight"] = shard
                self.write_index()
                self.reject("escape|relative|outside")

    def test_rejects_inconsistent_shape_truncated_data_and_codec_dtype(self):
        shard = self.model / "second.safetensors"
        safetensors(shard, [("text_encoder.weight", "BF16", [2], b"\x00\x00")])
        self.reject("byte|shape")
        safetensors(shard, [("text_encoder.weight", "BF16", [1], b"\x00\x00")])
        shard.write_bytes(shard.read_bytes()[:-1])
        self.reject("byte|offset|truncated|exceeds")
        safetensors(shard, [("text_encoder.weight", "BF16", [1], b"\x00\x00")])
        safetensors(self.model / "audio_tokenizer/model.safetensors", [("decoder.weight", "BF16", [1], b"\x00\x00")])
        self.reject("dtype")

    def test_rejects_unknown_architecture_and_invalid_metadata(self):
        config_path = self.model / "config.json"
        for config in ('{"model_type":"qwen3"}', '{"model_type":"breeze","model_type":"qwen3"}', '[]', '{"model_type":NaN}'):
            with self.subTest(config=config):
                config_path.write_text(config)
                self.reject("model_type|duplicate|object|JSON")

    def test_existing_output_is_unchanged_and_other_output_is_not_created(self):
        self.out.mkdir()
        existing = self.out / "breeze-tts-2-mmproj-F32.gguf"
        existing.write_bytes(b"user-owned")
        with self.assertRaises(FileExistsError):
            convert_breeze.convert(self.model, self.out)
        self.assertEqual(list(self.out.iterdir()), [existing])
        self.assertEqual(existing.read_bytes(), b"user-owned")


if __name__ == "__main__":
    unittest.main()
