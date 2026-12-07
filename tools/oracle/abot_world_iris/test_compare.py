import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.oracle.abot_world_iris.compare import STRUCTURAL, STATEFUL, compare


def write_trace(directory, blocks, stateful, offset=0.0):
    """Write a synthetic trace with the checkpoint counts of a real rollout."""
    directory.mkdir(parents=True, exist_ok=True)
    counts = {name: rule(blocks) for name, rule in STRUCTURAL.items()}
    counts.update({name: stateful for name in STATEFUL})
    rows = []
    for name, count in counts.items():
        for occurrence in range(count):
            if name == "iris.global_ids":
                # The global prompt is recorded as token IDs, not as a tensor.
                rows.append({"name": name, "token_ids": [1, 2, 3]})
                continue
            shape = [4] if name != "iris.rgb" else [2, 2, 3]
            payload = directory / f"{name}.{occurrence}.f32"
            numbers = np.arange(int(np.prod(shape)), dtype="<f4") + offset
            np.asarray(numbers, dtype="<f4").tofile(payload)
            rows.append({"name": name, "occurrence": occurrence, "shape": shape,
                         "binary_path": str(payload)})
    with (directory / "trace.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    return directory / "trace.jsonl"


class CompareTests(unittest.TestCase):
    def test_matching_rollouts_compare_every_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference = write_trace(root / "ref", 2, 2)
            actual = write_trace(root / "actual", 2, 2)
            report = compare(reference, actual, "float")
            self.assertEqual(report["passed"], report["total"])
            self.assertEqual(report["blocks"], 2)
            self.assertEqual(report["skipped_stateful"], {})

    def test_repeated_control_states_keep_the_shared_checkpoints(self):
        # The reference records one checkpoint per block while the runtime
        # records one per state change, so the shared prefix still compares.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference = write_trace(root / "ref", 2, 2)
            actual = write_trace(root / "actual", 2, 1)
            report = compare(reference, actual, "float")
            self.assertEqual(report["passed"], report["total"])
            self.assertEqual(report["skipped_stateful"]["iris.action"],
                             {"reference": 2, "actual": 1})

    def test_a_truncated_rollout_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference = write_trace(root / "ref", 2, 2)
            actual = write_trace(root / "actual", 1, 1)
            with self.assertRaises(ValueError):
                compare(reference, actual, "float")

    def test_a_missing_structural_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference = write_trace(root / "ref", 2, 2)
            actual = write_trace(root / "actual", 2, 2)
            rows = [json.loads(line) for line in actual.read_text().splitlines()]
            kept = [row for row in rows if row["name"] != "iris.step.flow"]
            actual.write_text("\n".join(json.dumps(row) for row in kept) + "\n")
            with self.assertRaises(ValueError):
                compare(reference, actual, "float")

    def test_a_different_tensor_fails_the_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference = write_trace(root / "ref", 2, 2)
            actual = write_trace(root / "actual", 2, 2, offset=9.0)
            report = compare(reference, actual, "float")
            self.assertNotEqual(report["passed"], report["total"])


if __name__ == "__main__":
    unittest.main()
