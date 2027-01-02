import fcntl
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tools.converter.majorana_1.convert import (
    LLAMA_CPP,
    _acquire_lock,
    export,
    quantize_command,
    verify_quantizer,
    verify_quantizer_sources,
)


def _lock_is_free(path: Path) -> bool:
    """Whether the publish lock can be taken right now."""
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    finally:
        os.close(fd)
    return True


class QuantizeTest(unittest.TestCase):
    def test_q4_k_uses_q8_0_for_incompatible_expert_down_rows(self):
        command = quantize_command(Path("llama-quantize"), Path("base.gguf"), Path("out.gguf"), "q4_k", 4)
        self.assertIn("--pure", command)
        self.assertIn(r"^blk\.[0-9]+\.ffn_down_exps\.weight$=Q8_0", command)
        self.assertEqual(command[-4:], ["base.gguf", "out.gguf", "Q4_K_S", "4"])

    def test_iq4_nl_keeps_byte_aligned_32_value_blocks(self):
        command = quantize_command(Path("llama-quantize"), Path("base.gguf"), Path("out.gguf"), "iq4_nl", 1)
        self.assertIn("--pure", command)
        self.assertEqual(command[-4:], ["base.gguf", "out.gguf", "IQ4_NL", "1"])

    def test_unknown_quant_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            quantize_command(Path("quant"), Path("base.gguf"), Path("out.gguf"), "q5_k", 4)


class QuantizerTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.binary = self.root / "llama-quantize"
        self.binary.write_bytes(b"#!/bin/sh\n")
        os.chmod(self.binary, 0o755)

    @patch("tools.converter.majorana_1.convert.verify_quantizer_sources")
    @patch("tools.converter.majorana_1.convert.subprocess.run")
    def test_quantizer_accepts_matching_source_and_embedded_commit(self, run, sources):
        run.return_value = Mock(
            stdout="", stderr=f"version: 1 (build 123, commit {LLAMA_CPP[:7]})\n"
        )
        verify_quantizer(self.binary, self.root)
        sources.assert_called_once_with(self.root)

    @patch("tools.converter.majorana_1.convert.verify_quantizer_sources")
    @patch("tools.converter.majorana_1.convert.subprocess.run")
    def test_quantizer_rejects_a_binary_from_another_commit(self, run, sources):
        run.return_value = Mock(stdout="", stderr="version: 1 (build 123, commit deadbeef)\n")
        with self.assertRaisesRegex(ValueError, "reports commit deadbeef"):
            verify_quantizer(self.binary, self.root)

    @patch("tools.converter.majorana_1.convert.verify_quantizer_sources")
    @patch("tools.converter.majorana_1.convert.subprocess.run")
    def test_quantizer_rejects_a_binary_without_a_commit(self, run, sources):
        run.return_value = Mock(stdout="", stderr="version: 1 (build 0, commit unknown)\n")
        with self.assertRaisesRegex(ValueError, "Could not read"):
            verify_quantizer(self.binary, self.root)

    def test_quantizer_sources_reject_a_missing_pinned_file(self):
        with self.assertRaisesRegex(ValueError, "quantizer sources"):
            verify_quantizer_sources(self.root)


@patch("tools.converter.majorana_1.convert.verify_exporter")
@patch("tools.converter.majorana_1.convert.verify_checkpoint")
class PublicationTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "chat_template.jinja").write_text("template")
        (self.root / "config.json").write_text("{}")
        self.output = self.root / "model.gguf"
        self.staging = self.root / ".model.gguf.staging"
        self.lock = self.root / ".model.gguf.lock"

    def test_existing_staging_is_preserved(self, checkpoint, exporter):
        self.staging.mkdir()
        previous = self.staging / "export.gguf"
        previous.write_bytes(b"previous")
        with self.assertRaisesRegex(ValueError, "staging path"):
            export(self.root, self.output, self.root, "bf16", 1, None)
        self.assertEqual(previous.read_bytes(), b"previous")
        self.assertTrue(_lock_is_free(self.lock))

    @patch("tools.converter.majorana_1.convert.subprocess.run")
    @patch("tools.converter.majorana_1.convert.check_export")
    def test_competing_output_is_preserved(self, check, run, checkpoint, exporter):
        def publish_other_file(*args):
            (self.staging / "export.gguf").write_bytes(b"candidate")
            self.output.write_bytes(b"other")

        check.side_effect = publish_other_file
        with self.assertRaises(FileExistsError):
            export(self.root, self.output, self.root, "bf16", 1, None)
        self.assertEqual(self.output.read_bytes(), b"other")
        self.assertFalse(self.staging.exists())
        self.assertTrue(_lock_is_free(self.lock))

    @patch("tools.converter.majorana_1.convert.subprocess.run")
    @patch("tools.converter.majorana_1.convert.check_export")
    def test_validated_payload_is_published(self, check, run, checkpoint, exporter):
        candidate = self.staging / "export.gguf"
        run.side_effect = lambda *args, **kwargs: candidate.write_bytes(b"gguf")
        export(self.root, self.output, self.root, "bf16", 1, None)
        check.assert_called_once_with(candidate, "template", "bf16", {})
        self.assertEqual(self.output.read_bytes(), b"gguf")
        self.assertFalse(self.staging.exists())
        self.assertTrue(_lock_is_free(self.lock))

    @patch("tools.converter.majorana_1.convert.subprocess.run")
    @patch("tools.converter.majorana_1.convert.check_export")
    def test_a_lock_file_left_by_a_killed_export_does_not_block(self, check, run, checkpoint, exporter):
        # The advisory lock is what blocks a second export. The file itself
        # survives a crash, so it must not be read as "an export is running".
        self.lock.write_text("999999")
        candidate = self.staging / "export.gguf"
        run.side_effect = lambda *args, **kwargs: candidate.write_bytes(b"gguf")
        export(self.root, self.output, self.root, "bf16", 1, None)
        self.assertEqual(self.output.read_bytes(), b"gguf")
        self.assertTrue(_lock_is_free(self.lock))

    def test_a_running_export_blocks_a_second_one(self, checkpoint, exporter):
        lock_fd = _acquire_lock(self.output)
        self.addCleanup(os.close, lock_fd)
        with self.assertRaisesRegex(ValueError, "already publishing"):
            export(self.root, self.output, self.root, "bf16", 1, None)
        self.assertFalse(self.staging.exists())
