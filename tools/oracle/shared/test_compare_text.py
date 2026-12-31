import json
from pathlib import Path
import struct
import tempfile
import unittest

from tools.oracle.shared.compare_text import compare


def _fixture(root, oracle_logits, engine_logits, greedy):
    """One two-step fixture: the Oracle's logits, the engine's, the greedy ids.

    The engine's trace carries one row per prompt token plus one per decode
    step, so a two-token prompt with two steps has three `result_output`
    rows; the comparator drops the prefill rows but the last one.
    """
    log = root / 'oracle.log'
    log.write_text('RMI_PROMPT [1,2]\n' + ''.join(f'RMI_GREEDY {t}\n' for t in greedy))
    (root / 'index.tsv').write_text(
        ''.join(f'{index:04}\tresult_output\t{len(oracle_logits[index])}, 1, 1, 1\n'
                for index in range(len(oracle_logits))))
    for index, values in enumerate(oracle_logits):
        (root / f'{index:04}.f32').write_bytes(struct.pack('<' + 'f' * len(values), *values))
    payloads = []
    for index, values in enumerate(engine_logits):
        payload = root / f'engine-{index:04}.f32'
        payload.write_bytes(struct.pack('<' + 'f' * len(values), *values))
        payloads.append(str(payload))
    rows = [dict(name='prompt_ids', token_ids=[1, 2])]
    for payload in [payloads[0]] + payloads:
        rows.append(dict(name='result_output', shape=[len(engine_logits[0])],
                         len=len(engine_logits[0]), binary_path=payload))
    trace = root / 'rust.jsonl'
    trace.write_text('\n'.join(map(json.dumps, rows)))
    return trace, log


class CompareTests(unittest.TestCase):
    def test_complete_trace_and_reject_missing_corrupt_or_divergent_records(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace, log = root / 'rust.jsonl', root / 'oracle.log'
            log.write_text('RMI_PROMPT [1,2]\nRMI_GREEDY 1\nRMI_GREEDY 1\n')
            (root / 'index.tsv').write_text('0000\tresult_output\t2, 1, 1, 1\n0001\tresult_output\t2, 1, 1, 1\n')
            for index in range(2):
                (root / f'{index:04}.f32').write_bytes(struct.pack('<ff', 1.0, 2.0))
            rows = [dict(name='prompt_ids', token_ids=[1, 2])]
            rows += [dict(name='result_output', shape=[2], len=2,
                          binary_path=str(root / '0000.f32')) for _ in range(3)]
            trace.write_text('\n'.join(map(json.dumps, rows)))
            self.assertEqual(compare(trace, root, log)['generated_ids'], [1, 1])
            with self.assertRaisesRegex(AssertionError, 'teacher-forced history'):
                compare(trace, root, log, teacher_forced=True)
            forced = dict(name='teacher_forced_ids', token_ids=[1, 2, 1])
            trace.write_text('\n'.join(map(json.dumps, rows + [forced])))
            self.assertTrue(compare(trace, root, log, teacher_forced=True)['teacher_forced'])
            trace.write_text('\n'.join(map(json.dumps, rows[:-1])))
            with self.assertRaisesRegex(AssertionError, 'checkpoint count'):
                compare(trace, root, log)
            trace.write_text('\n'.join(map(json.dumps, rows)))
            for payload, message in [(b'', 'payload'), (struct.pack('<ff', float('nan'), 2.0), 'nonfinite'),
                                     (struct.pack('<ff', 3.0, 2.0), 'greedy')]:
                (root / '0001.f32').write_bytes(payload)
                with self.assertRaisesRegex(AssertionError, message):
                    compare(trace, root, log)
            (root / '0001.f32').write_bytes(struct.pack('<ff', 1.0, 3.0))
            with self.assertRaisesRegex(AssertionError, 'relative L2'):
                compare(trace, root, log)

    def test_a_swap_of_the_oracle_top_two_is_recorded_instead_of_failing(self):
        # The Oracle's top two are 0.02 logits apart, so the order between
        # them is not decided by the measurement. The engine picks the
        # runner-up; the step passes and says that is what happened.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            oracle = [[1.02, 1.0, 0.0], [1.02, 1.0, 0.0]]
            engine = [[0.995, 1.025, 0.0], [0.995, 1.025, 0.0]]
            trace, log = _fixture(root, oracle, engine, [0, 0])
            report = compare(trace, root, log)
            self.assertEqual(report['generated_ids'], [0, 0])
            self.assertEqual(report['rust_argmax_ids'], [1, 1])
            self.assertEqual([m['top1_match'] for m in report['logits']], [False, False])
            self.assertEqual([m['tie_flip'] for m in report['logits']], [True, True])
            self.assertEqual(report['logits'][0]['oracle_top1'], 0)
            self.assertEqual(report['logits'][0]['oracle_top2'], 1)
            self.assertEqual(report['logits'][0]['engine_top1'], 1)
            self.assertAlmostEqual(report['logits'][0]['oracle_top1_gap'], 0.02, places=6)
            self.assertEqual(report['logits'][0]['top_k_overlap'], 1.0)

    def test_a_flip_onto_a_token_outside_the_oracle_top_two_fails(self):
        # The engine picks a token the Oracle did not put on top at all:
        # that is not a near tie, it is a disagreement.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            oracle = [[1.0, 0.99, 0.0], [1.0, 0.99, 0.0]]
            engine = [[0.98, 0.97, 1.05], [0.98, 0.97, 1.05]]
            trace, log = _fixture(root, oracle, engine, [0, 0])
            with self.assertRaisesRegex(AssertionError, 'disagree about which tokens'):
                compare(trace, root, log)

    def test_the_oracle_top1_outside_the_engine_neighbourhood_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            oracle = [[0.0, 0.0, 5.0], [0.0, 0.0, 5.0]]
            engine = [[4.0, 3.0, 0.0], [4.0, 3.0, 0.0]]
            trace, log = _fixture(root, oracle, engine, [2, 2])
            with self.assertRaisesRegex(AssertionError, 'not in the engine top'):
                compare(trace, root, log, top_k=2)


if __name__ == '__main__':
    unittest.main()
