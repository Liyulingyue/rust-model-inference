"""Exercise converter publication with a real vocabulary-only llama.cpp probe."""

import errno
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from tools.converter.minicpm5_moe import convert as converter


ORACLE = (Path(os.environ.get("MINICPM5_ORACLE_WORK", "target/minicpm5-oracle"))
          / "cpu-build/bin/minicpm5-llama-oracle").resolve()


def gguf_string(value):
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def fixture(file_type, *, vocab_only=False, truncate=False,
            tensors=("output.weight",)):
    # GGUF v3 with two BPE tokens and tiny F32 tensors. The probe needs no
    # architecture-wide tensor payload or model download for this test.
    strings = {"general.architecture": "minicpm5_moe", "tokenizer.ggml.model": "gpt2",
               "tokenizer.ggml.pre": "minicpm5"}
    arrays = {"tokenizer.ggml.tokens": ("A", "Ċ"), "tokenizer.ggml.merges": ("A A",)}
    metadata = gguf_string("general.file_type") + struct.pack("<II", 4, file_type)
    for key, value in strings.items():
        metadata += gguf_string(key) + struct.pack("<I", 8) + gguf_string(value)
    for key, values in arrays.items():
        metadata += gguf_string(key) + struct.pack("<IIQ", 9, 8, len(values))
        metadata += b"".join(gguf_string(value) for value in values)
    tensor_names = () if vocab_only else tensors
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensor_names), 1 + len(strings) + len(arrays))
    directory = b"".join(
        gguf_string(name) + struct.pack("<IQIQ", 1, 2, 0, index * 32)
        for index, name in enumerate(tensor_names)
    )
    prefix = header + metadata + directory
    payload_size = 0 if not tensor_names else 32 * (len(tensor_names) - 1) + 8
    data = b"" if vocab_only else bytes(4 if truncate else payload_size)
    return prefix + bytes(-len(prefix) % 32) + data


class AtomicPublishTests(unittest.TestCase):
    def test_publish_does_not_replace_an_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.gguf"
            destination = root / "destination.gguf"
            source.write_bytes(b"new")
            destination.write_bytes(b"old")
            with self.assertRaises(FileExistsError):
                converter.publish_no_replace(source, destination)
            self.assertEqual(destination.read_bytes(), b"old")

    def test_falls_back_to_rename_when_hardlinks_are_unsupported(self):
        unsupported = {
            getattr(errno, name)
            for name in ("EOPNOTSUPP", "ENOTSUP", "EPERM")
            if hasattr(errno, name)
        }
        for error_number in sorted(unsupported):
            with self.subTest(error_number=error_number), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "source.gguf"
                destination = root / "destination.gguf"
                source.write_bytes(b"new")
                unsupported_link = OSError(error_number, os.strerror(error_number))
                with mock.patch.object(converter.os, "link", side_effect=unsupported_link):
                    converter.publish_no_replace(source, destination)
                self.assertEqual(destination.read_bytes(), b"new")
                self.assertFalse(source.exists())

    def test_fallback_still_rejects_an_existing_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.gguf"
            destination = root / "destination.gguf"
            source.write_bytes(b"new")
            destination.write_bytes(b"old")
            unsupported_link = OSError(errno.EOPNOTSUPP, os.strerror(errno.EOPNOTSUPP))
            with mock.patch.object(converter.os, "link", side_effect=unsupported_link):
                with self.assertRaises(FileExistsError):
                    converter.publish_no_replace(source, destination)
            self.assertEqual(destination.read_bytes(), b"old")
            self.assertEqual(source.read_bytes(), b"new")


class FormatTests(unittest.TestCase):
    def test_q1_0_file_type_and_cli_choice_are_declared(self):
        self.assertEqual(converter.FILE_TYPES["Q1_0"], 40)
        self.assertIn("Q1_0", converter.PACKED_FORMATS)


class ManifestComparisonTests(unittest.TestCase):
    def test_rejects_a_changed_tensor_shape(self):
        source = {"file_type": 32, "gguf": {
            "tensor_count": 1,
            "tensors": {"output.weight": {"shape": [2], "type": "f32"}},
        }}
        output = {"file_type": 17, "gguf": {
            "tensor_count": 1,
            "tensors": {"output.weight": {"shape": [3], "type": "f32"}},
        }}
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            converter.compare_manifests(source, output)


@unittest.skipUnless(ORACLE.is_file(), "build the pinned MiniCPM5 oracle or set MINICPM5_ORACLE_WORK")
class PublishTests(unittest.TestCase):
    def run_converter(self, produced, *, source=None, format_name="Q5_K_M"):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        work = Path(directory.name)
        bin_dir = work / "cpu-build/bin"
        bin_dir.mkdir(parents=True)
        (bin_dir / ORACLE.name).symlink_to(ORACLE)
        (work / "source.gguf").write_bytes(source or fixture(32))
        (work / "produced.gguf").write_bytes(produced)
        # Replace the expensive quantizer, while keeping the CLI, GGUF probe
        # and publish operation identical to the normal path.
        quantizer = bin_dir / "llama-quantize"
        quantizer.write_text('#!/bin/sh\ncp "$MINICPM5_TEST_GGUF" "$4"\n', encoding="utf-8")
        quantizer.chmod(0o700)
        output = work / "export.gguf"
        result = subprocess.run([sys.executable, "-m", "tools.converter.minicpm5_moe.convert", work / "source.gguf",
                                 "--work", work, "--format", format_name, "--outfile", output],
                                env={**os.environ, "MINICPM5_TEST_GGUF": str(work / "produced.gguf")},
                                capture_output=True, text=True, timeout=30)
        return result, output

    def test_publishes_matching_file_type(self):
        produced = fixture(17)  # Q5_K_M per llama.h.
        result, output = self.run_converter(produced)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(output.read_bytes(), produced)

    def test_rejects_a_different_file_type(self):
        result, output = self.run_converter(fixture(16))  # Q5_K_S.
        self.assertNotEqual(result.returncode, 0, result.stderr)
        self.assertIn("general.file_type", result.stderr)
        self.assertFalse(output.exists())

    def test_rejects_a_vocabulary_only_output(self):
        result, output = self.run_converter(fixture(17, vocab_only=True))
        self.assertNotEqual(result.returncode, 0, result.stderr)
        self.assertIn("no tensors", result.stderr)
        self.assertFalse(output.exists())

    def test_rejects_an_output_missing_a_source_tensor(self):
        source = fixture(32, tensors=("output.weight", "token_embd.weight"))
        produced = fixture(17, tensors=("output.weight",))
        result, output = self.run_converter(produced, source=source)
        self.assertNotEqual(result.returncode, 0, result.stderr)
        self.assertIn("tensor count", result.stderr)
        self.assertFalse(output.exists())

    def test_accepts_q1_0_through_the_cli(self):
        produced = fixture(40)
        result, output = self.run_converter(produced, format_name="Q1_0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(output.read_bytes(), produced)

    def test_rejects_a_truncated_tensor_payload(self):
        result, output = self.run_converter(fixture(17, truncate=True))
        self.assertNotEqual(result.returncode, 0, result.stderr)
        self.assertIn("output.weight", result.stderr)
        self.assertFalse(output.exists())
