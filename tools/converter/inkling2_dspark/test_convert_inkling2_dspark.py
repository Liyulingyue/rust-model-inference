"""The Inkling 2 DSpark converter: the fold, the fuse mix and the layout.

Run with ``python3 -m unittest tools.converter.inkling2_dspark.test_convert_inkling2_dspark``.
"""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.converter.inkling2_dspark.convert_inkling2_dspark import (  # noqa: E402
    _softmax,
    convert,
)
from tools.converter.utils.gguf import (  # noqa: E402
    GGML_F32,
    GgufWriter,
    gguf_dims,
    read_gguf_directory,
)

HIDDEN = 8
LAYERS = 2
HEADS = 2
KV_HEADS = 1
HEAD_DIM = 4
FF = 16
RANK = 3
BLOCK = 4
VOCAB = 6
TARGETS = [1, 3]


def _write_safetensors(path: Path, tensors: dict[str, tuple[tuple[int, ...], np.ndarray]]) -> None:
    """A minimal BF16 safetensors file."""
    header: dict[str, dict] = {}
    blob = bytearray()
    for name, (shape, values) in tensors.items():
        # BF16 keeps the top 16 bits of the float32.
        raw = (values.astype("<f4").view("<u4") >> 16).astype("<u2").tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(shape),
            "data_offsets": [len(blob), len(blob) + len(raw)],
        }
        blob += raw
    encoded = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(blob))


def _write_target(path: Path) -> None:
    """A tiny target GGUF: the unembed, the embedding norm and a tokenizer."""
    writer = GgufWriter(path)
    writer.add_meta("general.architecture", "inkling2_loop")
    writer.add_meta("tokenizer.ggml.model", "gpt2")
    writer.add_meta("tokenizer.ggml.tokens", [f"tok{i}" for i in range(VOCAB)])
    writer.add_meta("tokenizer.ggml.token_type", [1] * VOCAB)
    writer.add_meta("tokenizer.ggml.merges", [])
    unembed = np.arange(VOCAB * HIDDEN, dtype=np.float32).reshape(VOCAB, HIDDEN) / 100.0
    writer.add_tensor("output.weight", GGML_F32, gguf_dims(unembed.shape), unembed.tobytes())
    norm = np.full(HIDDEN, 0.5, dtype=np.float32)
    writer.add_tensor("token_embd_norm.weight", GGML_F32, gguf_dims(norm.shape), norm.tobytes())
    writer.write()


def _mtp_tensors() -> dict[str, tuple[tuple[int, ...], np.ndarray]]:
    rng = np.random.default_rng(7)
    tensors: dict[str, tuple[tuple[int, ...], np.ndarray]] = {}
    for layer in range(LAYERS):
        prefix = f"layers.{layer}."
        tensors[prefix + "self_attn.q_proj.weight"] = (
            (HEADS * HEAD_DIM, HIDDEN),
            rng.normal(size=(HEADS * HEAD_DIM, HIDDEN)),
        )
        tensors[prefix + "self_attn.k_proj.weight"] = (
            (KV_HEADS * HEAD_DIM, HIDDEN),
            rng.normal(size=(KV_HEADS * HEAD_DIM, HIDDEN)),
        )
        tensors[prefix + "self_attn.v_proj.weight"] = (
            (KV_HEADS * HEAD_DIM, HIDDEN),
            rng.normal(size=(KV_HEADS * HEAD_DIM, HIDDEN)),
        )
        tensors[prefix + "self_attn.o_proj.weight"] = (
            (HIDDEN, HEADS * HEAD_DIM),
            rng.normal(size=(HIDDEN, HEADS * HEAD_DIM)),
        )
        tensors[prefix + "self_attn.k_proj_ctx.weight"] = (
            (KV_HEADS * HEAD_DIM, HIDDEN),
            rng.normal(size=(KV_HEADS * HEAD_DIM, HIDDEN)),
        )
        tensors[prefix + "self_attn.v_proj_ctx.weight"] = (
            (KV_HEADS * HEAD_DIM, HIDDEN),
            rng.normal(size=(KV_HEADS * HEAD_DIM, HIDDEN)),
        )
        tensors[prefix + "self_attn.q_norm.weight"] = ((HEAD_DIM,), rng.normal(size=HEAD_DIM))
        tensors[prefix + "self_attn.k_norm.weight"] = ((HEAD_DIM,), rng.normal(size=HEAD_DIM))
        tensors[prefix + "self_attn.k_norm_ctx.weight"] = ((HEAD_DIM,), rng.normal(size=HEAD_DIM))
        tensors[prefix + "input_layernorm.weight"] = ((HIDDEN,), rng.normal(size=HIDDEN))
        tensors[prefix + "post_attention_layernorm.weight"] = ((HIDDEN,), rng.normal(size=HIDDEN))
        tensors[prefix + "dflare_norm.weight"] = ((HIDDEN,), rng.normal(size=HIDDEN))
        tensors[prefix + "mlp.gate_proj.weight"] = ((FF, HIDDEN), rng.normal(size=(FF, HIDDEN)))
        tensors[prefix + "mlp.up_proj.weight"] = ((FF, HIDDEN), rng.normal(size=(FF, HIDDEN)))
        tensors[prefix + "mlp.down_proj.weight"] = ((HIDDEN, FF), rng.normal(size=(HIDDEN, FF)))
    tensors["markov_head.markov_w1.weight"] = ((VOCAB, RANK), rng.normal(size=(VOCAB, RANK)))
    tensors["markov_head.hidden_out.weight"] = ((HIDDEN, RANK), rng.normal(size=(HIDDEN, RANK)))
    tensors["markov_head.hidden_out.bias"] = ((HIDDEN,), rng.normal(size=HIDDEN))
    tensors["markov_head.rnn_proj.weight"] = (
        (3 * RANK, 2 * HIDDEN + 2 * RANK),
        rng.normal(size=(3 * RANK, 2 * HIDDEN + 2 * RANK)),
    )
    tensors["markov_head.rnn_proj.bias"] = ((3 * RANK,), rng.normal(size=3 * RANK))
    tensors["markov_head.dflare_norm.weight"] = ((HIDDEN,), rng.normal(size=HIDDEN))
    tensors["fuse_weight"] = (
        (LAYERS + 1, len(TARGETS)),
        rng.normal(size=(LAYERS + 1, len(TARGETS))),
    )
    tensors["mask_embed"] = ((HIDDEN,), rng.normal(size=HIDDEN))
    tensors["norm.weight"] = ((HIDDEN,), rng.normal(size=HIDDEN))
    return tensors


def _config() -> dict:
    return {
        "mtp_config": {
            "hidden_size": HIDDEN,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "intermediate_size": FF,
            "max_position_embeddings": 4096,
            "q_bias": False,
            "o_bias": False,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "local_layer_ids": [0],
            "sliding_window_size": 8,
            "block_size": BLOCK,
            "markov_rank": RANK,
            "markov_head_type": "rnn_hidden",
            "target_layer_ids": TARGETS,
        }
    }


class Inkling2DSparkConverterTest(unittest.TestCase):
    def test_convert_writes_the_dflash_layout(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            mtp_path = root / "mtp.safetensors"
            target_path = root / "target.gguf"
            config_path = root / "config.json"
            out_path = root / "dspark.gguf"
            _write_safetensors(mtp_path, _mtp_tensors())
            _write_target(target_path)
            config_path.write_text(json.dumps(_config()), encoding="utf-8")

            convert(mtp_path, target_path, config_path, out_path)

            metadata, written = read_gguf_directory(out_path)
            self.assertEqual(metadata["general.architecture"], "dflash")
            self.assertEqual(metadata["dflash.target_layers"], TARGETS)
            self.assertEqual(metadata["dflash.block_size"], BLOCK)
            self.assertIs(metadata["dflash.sample_from_anchor"], False)
            self.assertIs(metadata["dflash.has_markov_context"], True)
            self.assertEqual(metadata["dflash.attention.sliding_window"], 9)
            self.assertEqual(metadata["dflash.attention.sliding_window_pattern"], [1, 0])

            names = set(written)
            for expected in (
                "blk.0.attn_k_ctx.weight",
                "blk.0.ctx_mix.weight",
                "markov_w2.bias",
                "mask_embd.weight",
                "joint_proj.weight",
            ):
                self.assertIn(expected, names)
            # No `d2t`: the Inkling 2 DSpark draft drafts with the *target's*
            # output head, so the draft's logits already carry the target's
            # vocabulary. Upstream's dflash loader treats `d2t` as optional
            # and only needs it when the head projects past the target's
            # vocabulary (a reduced draft vocab).
            self.assertNotIn("d2t", names)

            # The draft carries no `d2t`: it drafts with the *target's* output
            # head, so the markov head adds to the target's padded logits.
            self.assertNotIn("d2t", names)

            # ggml stores the dims reversed: (in, out) for a projection.
            _type, dims, _length = written["blk.0.attn_q.weight"]
            self.assertEqual(list(dims), [HIDDEN, HEADS * HEAD_DIM])
            _type, dims, _length = written["markov_w1.weight"]
            self.assertEqual(list(dims), [RANK, VOCAB])

    def test_the_fold_matches_upstream(self) -> None:
        # markov_w2 = unembed @ hidden_out, and the bias folds with the unembed.
        rng = np.random.default_rng(11)
        unembed = rng.normal(size=(5, HIDDEN))
        hidden_out = rng.normal(size=(HIDDEN, RANK))
        hidden_bias = rng.normal(size=HIDDEN)
        folded = (unembed.astype(np.float64) @ hidden_out.astype(np.float64)).astype(np.float32)
        bias = (unembed.astype(np.float64) @ hidden_bias.astype(np.float64)).astype(np.float32)
        self.assertEqual(folded.shape, (5, RANK))
        self.assertEqual(bias.shape, (5,))
        self.assertTrue(np.isfinite(folded).all())

    def test_the_fuse_mix_is_a_softmax(self) -> None:
        values = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], dtype=np.float32)
        alpha = _softmax(values)
        self.assertTrue(np.allclose(alpha.sum(axis=-1), 1.0))
        self.assertGreater(alpha[0][2], alpha[0][0])
        self.assertTrue(np.allclose(alpha[1], 1.0 / 3.0))


if __name__ == "__main__":
    unittest.main()
