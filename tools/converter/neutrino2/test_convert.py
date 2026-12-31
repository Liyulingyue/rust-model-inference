from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.converter.neutrino2 import fv51
from tools.converter.neutrino2.convert import _type_for
from tools.converter.neutrino2.verify import expected_tensors
from tools.converter.utils.gguf import GGML_Q4K, GGML_Q8_0


def dense_sylvester(order: int) -> np.ndarray:
    matrix = np.asarray([[1.0]])
    while matrix.shape[0] < order:
        matrix = np.block([[matrix, matrix], [matrix, -matrix]])
    return matrix / math.sqrt(order)


def pack_mac_tiles(server: np.ndarray, rows: int, row_tiles: int, rate: int) -> np.ndarray:
    blocks = (
        server.reshape(rows // 32, 32, row_tiles, 9, 2 * rate)
        .transpose(0, 2, 3, 1, 4)
    )
    streams = fv51.TRELLIS_STREAMS[rate]
    parts = []
    position = 0
    for width in streams:
        segment = blocks[..., position : position + width]
        position += width
        if width >= 4:
            segment = segment.reshape(rows // 32, row_tiles, 9, 32, width // 4, 4)[..., ::-1]
        else:
            segment = segment[..., ::-1]
        parts.append(segment.reshape(rows // 32, row_tiles, 9, 32 * width))
    return np.concatenate(parts, axis=-1).reshape(-1)


class Fv51Tests(unittest.TestCase):
    def test_rotation_matches_dense_sylvester(self) -> None:
        rng = np.random.default_rng(7)
        for blocks, width in ((9, 256), (3, 1024), (9, 128)):
            columns = blocks * width
            signs = rng.choice([-1.0, 1.0], size=columns)
            ortho, _ = np.linalg.qr(rng.standard_normal((blocks, blocks)))
            values = rng.standard_normal((4, columns))
            dense = dense_sylvester(width)
            expected = np.einsum(
                "ij,rjk,lk->ril",
                ortho.T,
                values.reshape(4, blocks, width),
                dense.T,
            ).reshape(4, columns) * signs[None, :]
            np.testing.assert_allclose(
                fv51.rot_inv(values, signs, ortho), expected, rtol=1e-12, atol=1e-12
            )

    def test_trellis_mix_and_table_are_pinned(self) -> None:
        self.assertEqual(int(fv51.mix16_bijective(np.asarray([0]))[0]), 0)
        self.assertEqual(int(fv51.mix16_bijective(np.asarray([1]))[0]), 0x7DEA)
        lut = np.arange(4096, dtype=np.int16).reshape(1024, 4).astype(np.int8)
        table = fv51.expand_trellis_table(lut)
        mixed = fv51.mix16_bijective(np.arange(65536, dtype=np.uint32))
        for index in (0, 1, 17, 1023, 65535):
            m = int(mixed[index])
            signs = (m >> 10) & 0xF
            rotation = (m >> 14) & 0x3
            for lane in range(4):
                expected = (
                    (-1.0 if (signs >> lane) & 1 else 1.0)
                    * int(lut[m & 1023, (lane + rotation) & 3])
                    / 36.0
                )
                self.assertEqual(float(table[index, lane]), expected)

    def test_trellis_unpack_matches_reference_definition(self) -> None:
        rng = np.random.default_rng(11)
        for rate in range(4, 9):
            raw = rng.integers(0, 256, size=(3, 18 * rate), dtype=np.uint8)
            got = fv51.unpack_trellis(raw, rate)
            bits = np.unpackbits(raw, axis=1, bitorder="big")
            symbols = np.zeros((3, 144), dtype=np.int32)
            for step in range(144):
                value = 0
                for bit in range(rate):
                    value = (value << 1) | int(bits[0, step * rate + bit])
                symbols[0, step] = value
            expected = np.zeros(144, dtype=np.int32)
            for step in range(144):
                state = 0
                shift = 0
                k = 0
                while k * rate < 16:
                    state |= int(symbols[0, (step - k) % 144]) << shift
                    shift += rate
                    k += 1
                expected[step] = state & 0xFFFF
            np.testing.assert_array_equal(got[0], expected)

    def test_mac_trellis_tiling_roundtrip(self) -> None:
        rng = np.random.default_rng(13)
        for rate in range(4, 9):
            rows = 64
            row_tiles = 3
            server = rng.integers(0, 256, size=(rows, row_tiles, 18 * rate), dtype=np.uint8)
            mac = pack_mac_tiles(server, rows, row_tiles, rate)
            np.testing.assert_array_equal(
                fv51.untile_trellis_mac(mac, rows, row_tiles, rate), server
            )

    def test_4bit_and_5bit_mac_decoders(self) -> None:
        rng = np.random.default_rng(17)
        rows, cols = 32, 128
        codes = rng.integers(0, 16, size=(rows, cols), dtype=np.uint8)
        packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
        mac = (
            packed.reshape(rows // 32, 32, cols // 32, 16)
            .transpose(0, 2, 1, 3)
            .reshape(-1)
        )
        scales = np.ones((rows // 32, cols // 128, 32), dtype="<f2")
        np.testing.assert_allclose(
            fv51.decode_4bit_rot(mac, scales, rows, cols),
            fv51.NF4[codes],
            rtol=0,
            atol=1e-12,
        )

        rows, cols = 32, 64
        codes5 = rng.integers(0, 32, size=(rows, cols), dtype=np.uint8)
        tiled = codes5.reshape(rows // 32, 32, cols // 64, 64).transpose(0, 2, 1, 3)
        low = tiled & 0xF
        low_bytes = (low[..., 0::2] | (low[..., 1::2] << 4)).astype(np.uint8)
        low0 = low_bytes[..., :16].reshape(rows // 32, cols // 64, 512)
        low1 = low_bytes[..., 16:].reshape(rows // 32, cols // 64, 512)
        high = np.packbits(
            (tiled >> 4).astype(np.uint8), axis=-1, bitorder="little"
        ).reshape(rows // 32, cols // 64, 256)
        block = np.concatenate([low0, low1, high], axis=-1)
        scales5 = np.ones((1, 1, 32), dtype="<f2")
        np.testing.assert_allclose(
            fv51.decode_5bit_rot(block.reshape(-1), scales5, rows, cols),
            fv51.NF5[codes5],
            rtol=0,
            atol=1e-12,
        )

    def test_3bit_mac_decoder(self) -> None:
        rng = np.random.default_rng(23)
        rows, cols = 32, 128
        codes = rng.integers(0, 8, size=(rows, cols), dtype=np.uint8)
        tiled = codes.reshape(rows // 32, 32, cols // 128, 128).transpose(0, 2, 1, 3)
        low = tiled & 3
        low_bytes = (
            low[..., 0::4]
            | (low[..., 1::4] << 2)
            | (low[..., 2::4] << 4)
            | (low[..., 3::4] << 6)
        ).astype(np.uint8)
        low0 = low_bytes[..., :16].reshape(rows // 32, cols // 128, 512)
        low1 = low_bytes[..., 16:].reshape(rows // 32, cols // 128, 512)
        high = np.packbits(
            (tiled >> 2).astype(np.uint8), axis=-1, bitorder="little"
        ).reshape(rows // 32, cols // 128, 512)
        block = np.concatenate([low0, low1, high], axis=-1)
        scales = np.ones((1, 1, 32), dtype="<f2")
        np.testing.assert_allclose(
            fv51.decode_3bit_rot(block.reshape(-1), scales, rows, cols),
            fv51.NF3[codes],
            rtol=0,
            atol=1e-12,
        )

    def test_q4k_falls_back_to_q8_for_unaligned_widths(self) -> None:
        self.assertEqual(_type_for("q4_k", 2304), GGML_Q4K)
        self.assertEqual(_type_for("q4_k", 3072), GGML_Q4K)
        self.assertEqual(_type_for("q4_k", 1152), GGML_Q8_0)
        self.assertEqual(_type_for("q4_k", 2304, force_q8=True), GGML_Q8_0)
        self.assertEqual(_type_for("q8_0", 1152), GGML_Q8_0)

    def test_expected_tensor_contract(self) -> None:
        f16 = expected_tensors("f16")
        self.assertEqual(len(f16), 704)
        self.assertEqual(
            f16["blk.0.ffn_down_exps.weight"],
            (1, (1152, 2304, 128), 1152 * 2304 * 128 * 2),
        )
        q4 = expected_tensors("q4_k")
        self.assertEqual(q4["blk.0.ffn_gate_inp.weight"][0], GGML_Q8_0)
        self.assertEqual(q4["blk.0.ffn_down_exps.weight"][0], GGML_Q8_0)
        self.assertEqual(q4["blk.0.ffn_gate_up_exps.weight"][0], GGML_Q4K)
        self.assertEqual(
            q4["blk.0.ffn_gate_up_exps.weight"][1], (2304, 2304, 128)
        )

    def test_container_rejects_wrong_magic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrong.weights"
            path.write_bytes(b"FERMV510" + b"\0" * 64)
            with self.assertRaisesRegex(fv51.FormatError, "FV51MAC1"):
                fv51.Container(path)

    def test_unpack_nbits_rows_matches_scalar_definition(self) -> None:
        rng = np.random.default_rng(19)
        codes = rng.integers(0, 8, size=(2, 24), dtype=np.uint8)
        packed = bytearray()
        for row in codes:
            accumulator = 0
            used = 0
            for code in row:
                accumulator |= int(code) << used
                used += 3
                while used >= 8:
                    packed.append(accumulator & 0xFF)
                    accumulator >>= 8
                    used -= 8
        raw = np.frombuffer(bytes(packed), dtype=np.uint8).reshape(2, 9)
        np.testing.assert_array_equal(fv51.unpack_nbits_rows(raw, 24, 3), codes)


if __name__ == "__main__":
    unittest.main()
