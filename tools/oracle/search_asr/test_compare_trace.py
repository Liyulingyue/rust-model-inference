import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import numpy as np

from . import compare_trace


class CheckOutputTest(unittest.TestCase):
    def test_failed_check_names_checkpoint_on_stdout_and_stderr(self):
        sample = np.ones((1, 1), dtype=np.float32)
        oracle = {name.split(".")[-1]: sample for name in compare_trace.GATES}
        oracle.update(window_padded_frames=[1], after_conv=sample)
        trace = {name: [sample] for name in compare_trace.GATES}
        trace["asr.projected"] = [sample * 1.02]
        stdout, stderr = io.StringIO(), io.StringIO()
        args = ["compare_trace", "--trace", "trace", "--oracle", "oracle", "--check"]
        with patch("sys.argv", args), redirect_stdout(stdout), redirect_stderr(stderr):
            with patch.object(compare_trace, "load_trace", return_value=trace), patch.object(
                np, "load", return_value=oracle
            ):
                with self.assertRaises(SystemExit) as error:
                    compare_trace.main()
        self.assertEqual(error.exception.code, 1)
        for stream in (stdout, stderr):
            self.assertIn(
                "FAIL: 1/7 checkpoints missed the declared gate: asr.projected[0]",
                stream.getvalue(),
            )
