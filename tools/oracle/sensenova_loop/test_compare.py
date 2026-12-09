import unittest
import json
import tempfile
from pathlib import Path
import numpy as np
from tools.oracle.sensenova_loop.compare import metrics, compare, token_topk


class ComparisonTests(unittest.TestCase):
    def test_token_rank_reports_the_reference_choice_in_the_native_ordering(self):
        # The reference picks the second entry, the native run the first: a
        # near tie that flips the argmax but keeps the choice in reach.
        result = token_topk([2.0, 1.9], [1.0, 2.0])
        self.assertFalse(result["top1"])
        self.assertEqual(result["rank"], 1)
        self.assertTrue(result["in_topk"])
        self.assertAlmostEqual(result["margin"], 0.1, places=6)
        # An exact match is rank 0 and carries the whole margin.
        result = token_topk([1.0, 2.0], [1.0, 2.0])
        self.assertTrue(result["top1"])
        self.assertEqual(result["rank"], 0)
        self.assertAlmostEqual(result["margin"], 1.0, places=6)

    def test_a_choice_outside_the_top_k_is_a_real_divergence(self):
        result = token_topk(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.1], [1.0, 0, 0, 0, 0, 0, 0, 0]
        )
        self.assertFalse(result["top1"])
        self.assertEqual(result["rank"], 6)
        self.assertFalse(result["in_topk"])

    def test_lossy_gate_accepts_a_near_tie_and_strict_gate_does_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = {"generated": [1], "steps": [{"rows": 1, "visits": [[1, 2]]}]}
            (root / "fixtures.json").write_text(json.dumps([fixture]))
            # The native run picks a different token than the reference.
            (root / "results.json").write_text(json.dumps([{"generated": [9]}]))
            records = []
            for name, values in (
                ("loop.visit.0", [1.0, 2.0]),
                ("loop.logits", [2.0, 1.9]),
            ):
                path = root / f"{len(records)}.f32"
                np.asarray(values, dtype="<f4").tofile(path)
                records.append({"name": name, "shape": [1, 2], "binary_path": str(path)})
            np.save(root / "case0.step0.visit0.npy", [[1.0, 2.0]])
            np.save(root / "case0.step0.logits.npy", [1.0, 2.0])
            (root / "case0.jsonl").write_text("\n".join(json.dumps(r) for r in records))
            strict = compare(root, root)
            self.assertFalse(strict["generated_exact"])
            self.assertFalse(strict["tokens_pass"])
            self.assertFalse(strict["pass"])
            lossy = compare(root, root, lossy=True)
            self.assertFalse(lossy["generated_exact"])
            self.assertTrue(lossy["tokens_pass"])
            self.assertEqual(lossy["token_topk"]["top1_matches"], 0)
            self.assertEqual(lossy["token_topk"]["topk_hits"], 1)
            self.assertEqual(lossy["token_topk"]["worst_rank"], 1)

    def test_lossy_gates_accept_small_error_and_reject_wrong_direction(self):
        self.assertFalse(metrics([1.01, 2.0], [1.0, 2.0])["pass"])
        self.assertTrue(metrics([1.01, 2.0], [1.0, 2.0], lossy=True)["pass"])
        self.assertFalse(metrics([-1.0, -2.0], [1.0, 2.0], lossy=True)["pass"])

    def test_accepts_roundoff_but_rejects_real_error(self):
        self.assertTrue(metrics([1.000001, 2.0], [1.0, 2.0])["pass"])
        self.assertFalse(metrics([1.1, 2.0], [1.0, 2.0])["pass"])

    def test_nonfinite_or_shape_changes_are_errors(self):
        for actual in ([float("nan")], [[1.0]]):
            with self.assertRaises(ValueError):
                metrics(actual, [1.0])

    def test_prefill_chunks_compare_only_the_final_position_logits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixtures = [
                {"generated": [1], "steps": [{"rows": 3, "visits": [[3, 2], [3, 2]]}]}
            ]
            (root / "fixtures.json").write_text(json.dumps(fixtures))
            (root / "results.json").write_text(json.dumps([{"generated": [1]}]))
            records = []

            def record(name, values):
                path = root / f"{len(records)}.f32"
                np.asarray(values, dtype="<f4").tofile(path)
                records.append(
                    {"name": name, "shape": [1, 2], "binary_path": str(path)}
                )

            for rows in (2, 1):
                for visit in range(2):
                    for _ in range(rows):
                        record(f"loop.visit.{visit}", [1.0, 2.0])
                record("loop.logits", [99.0, 99.0] if rows == 2 else [1.0, 2.0])
            for visit in range(2):
                np.save(root / f"case0.step0.visit{visit}.npy", [[1.0, 2.0]] * 3)
            np.save(root / "case0.step0.logits.npy", [1.0, 2.0])
            (root / "case0.jsonl").write_text("\n".join(json.dumps(r) for r in records))
            self.assertTrue(compare(root, root)["pass"])
            (root / "case0.jsonl").write_text(
                "\n".join(json.dumps(r) for r in records[:-1])
            )
            with self.assertRaisesRegex(ValueError, "missing final-position logits"):
                compare(root, root)

    def test_greedy_divergence_marks_later_inputs_without_hiding_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = {"generated": [1, 2], "steps": [
                {"rows": 1, "visits": [[1, 2]]},
                {"rows": 1, "visits": [[1, 2]]},
            ]}
            (root / "fixtures.json").write_text(json.dumps([fixture]))
            (root / "results.json").write_text(json.dumps([{"generated": [9, 2]}]))
            records = []
            for step in range(2):
                for name, suffix in [("loop.visit.0", "visit0"), ("loop.logits", "logits")]:
                    path = root / f"{len(records)}.f32"
                    np.asarray([1.0 + step, 2.0], dtype="<f4").tofile(path)
                    records.append({"name": name, "shape": [1, 2], "binary_path": str(path)})
                    values = [[1.0, 2.0]] if suffix == "visit0" else [1.0, 2.0]
                    np.save(root / f"case0.step{step}.{suffix}.npy", values)
            (root / "case0.jsonl").write_text("\n".join(json.dumps(r) for r in records))
            result = compare(root, root)
            self.assertFalse(result["pass"])
            self.assertFalse(result["generated_exact"])
            self.assertEqual([r["same_input_prefix"] for r in result["checks"]], [True, True, False, False])
            self.assertEqual(sum(not r["pass"] for r in result["checks"]), 2)
            self.assertEqual(result["same_input_prefix_checkpoints"], 2)
            self.assertEqual(result["same_input_prefix_failed"], 0)


if __name__ == "__main__":
    unittest.main()
