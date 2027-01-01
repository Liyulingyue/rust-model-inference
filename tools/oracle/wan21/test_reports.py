"""Check the committed Wan reports without needing a checkpoint or a GPU."""
import json
import math
from pathlib import Path
import statistics
import unittest


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding='utf-8'))


class WanReportTests(unittest.TestCase):
    def check_metrics(self, checks, summary):
        self.assertEqual(len(checks), summary['checkpoints'])
        self.assertTrue(all(row['passed'] for row in checks.values()))
        self.assertIsNone(summary['first_outside_threshold'])
        for key in ('token_ids.positive', 'token_ids.negative', 'timesteps', 'noise'):
            self.assertTrue(checks['wan21.' + key]['exact'])
        floating = [v for v in checks.values() if 'cosine' in v and 'normalized_rmse' not in v]
        metrics = {
            'max_relative_rmse': max(v['relative_rmse'] for v in floating),
            'min_cosine': min(v['cosine'] for v in floating),
            'final_latent_relative_rmse': checks['wan21.latent.3']['relative_rmse'],
            'rgb_normalized_rmse': checks['wan21.decoded']['normalized_rmse'],
            'mp4_normalized_rmse': checks['decoded_mp4']['normalized_rmse'],
        }
        # Matrix summaries round the full reports to eight significant digits.
        for key, value in metrics.items():
            self.assertTrue(math.isclose(summary[key], value, rel_tol=5e-8), key)

    def test_matrix_evidence_matches_each_entry(self):
        matrix = read('matrix.json')
        for row in matrix['rows']:
            for entry in ('cli', 'http'):
                path = row[entry]['evidence']
                with self.subTest(path=path, entry=entry):
                    report = read(path)
                    self.assertEqual(report['format'], row['format'])
                    self.assertEqual(report['backend'], row['requested'])
                    self.assertFalse(report['no_device'])
                    self.assertEqual(report[entry]['mp4_sha256'], row['cli_http_sha256'])
                    self.assertEqual(report['cli']['exit_code'], row['cli']['exit'])
                    self.assertEqual(report['http']['http'], row['http']['status'])
                    self.check_metrics(report['same_weight'], row['same_weight'])
                    if row['requested'] != 'cpu':
                        self.check_metrics(report['vs_cpu'], row['vs_cpu'])
        for row in matrix['additional']:
            with self.subTest(path=row['evidence'], entry=row['entry']):
                report = read(row['evidence'])
                self.assertEqual(report['format'], row['format'])
                self.assertEqual(report['backend'], row['requested_backend'])
                self.assertEqual(report['fixture'], row['fixture'])
                result = report[row['entry']]
                for key in ('exit_code', 'http', 'error'):
                    self.assertEqual(result.get(key), row.get(key))
                if row['validation'] == 'rejected as expected':
                    self.assertTrue(report['no_device'] and result['expected_rejection'])
                    self.assertNotIn('mp4_sha256', result)
                else:
                    self.check_metrics(report['same_weight'], row['same_weight'])

    def test_gpu_efficiency_record_is_internally_consistent(self):
        report = read('q4_k_tiled.json')
        efficiency = report['gpu_efficiency']
        for steps in ('steps_4', 'steps_12'):
            group = efficiency['measurements'][steps]
            for backend in ('cpu', 'auto', 'vulkan'):
                before = group['before'][backend]
                after = group['after'][backend]
                for case in (before, after):
                    self.assertTrue(case['seconds'])
                    self.assertAlmostEqual(
                        case['median_s'],
                        statistics.median(case['seconds']),
                        msg=f'{steps} {backend}')
                # The decoded pixels have to be the same before and after.
                self.assertEqual(before['mp4_sha256_prefix'], after['mp4_sha256_prefix'],
                                 f'{steps} {backend}')
        self.assertLess(efficiency['conv_checks']['after'], efficiency['conv_checks']['before'])
        self.assertLess(efficiency['conv_check_samples']['after'],
                        efficiency['conv_check_samples']['before'])

    def test_default_canvas_record_is_internally_consistent(self):
        report = read('q4_k_tiled.json')
        canvas = report['default_canvas']
        for run in canvas['runs']:
            self.assertGreater(run['wall_s'], 0)
            # The three stages plus the load have to fit in the wall clock.
            self.assertLess(run['dit_s'] + run['vae_s'], run['wall_s'])
            self.assertGreater(run['tokens'], 0)
            self.assertEqual(run['tokens'],
                             run['latent_frames'] * (480 // 8 // 2) * (832 // 8 // 2))
        extrapolation = canvas['extrapolation']
        default = [r for r in canvas['runs'] if r['latent_frames'] == 21]
        self.assertEqual(len(default), 1)
        self.assertAlmostEqual(
            extrapolation['default_50_steps_wall_s'],
            50 * default[0]['dit_s'] + default[0]['vae_s'],
            msg='the extrapolation has to follow from the measured step')
        # The run it predicted has to be close to the run that happened.
        run = canvas['default_50_steps']
        self.assertLess(
            abs(run['wall_s'] - extrapolation['default_50_steps_wall_s'])
            / extrapolation['default_50_steps_wall_s'],
            0.05,
            msg='the extrapolation has to land near the measured run')
        self.assertEqual(run['frames'], 81)
        self.assertEqual(len(run['sampled_frames']), len(run['sampled_frame_luma_mean']))
        self.assertEqual(len(run['sampled_frames']), len(run['sampled_frame_luma_stddev']))
        for mean in run['sampled_frame_luma_mean']:
            self.assertGreater(mean, 1.0, 'the frames carry content, not a flat field')
        for stddev in run['sampled_frame_luma_stddev']:
            self.assertGreater(stddev, 1.0, 'the frames carry content, not a flat field')

    def test_default_canvas_validation_is_internally_consistent(self):
        report = read('q4_k_tiled.json')
        entry = report['default_canvas_validation']
        checks = entry['checks']
        self.assertEqual(checks['passed'], checks['count'])
        # Every floating point checkpoint has to stay inside the thresholds
        # `compare.py` applies: the decoded pixels against a normalized
        # threshold, every other checkpoint against the relative one, and the
        # video against the normalized one over 255.
        for key, value in checks.items():
            if not isinstance(value, dict):
                continue
            if key == 'decoded':
                self.assertLessEqual(value['normalized_rmse'], 0.015, key)
                continue
            if key == 'decoded_mp4':
                # The video is compared over 255, so it carries its own
                # normalized threshold.
                self.assertLessEqual(value['normalized_rmse'], 0.03, key)
                continue
            self.assertGreaterEqual(value['relative_rmse'], 0.0, key)
            self.assertLessEqual(value['relative_rmse'], entry['thresholds']['relative_rmse'], key)
            self.assertGreaterEqual(value['cosine'], entry['thresholds']['cosine'], key)
        self.assertLessEqual(checks['decoded_mp4']['normalized_rmse'], 0.03)
        self.assertEqual(checks['noise'], 'exact')
        self.assertEqual(checks['patch']['relative_rmse'], 0.0)
        # The candidate and the reference start from the same latent: the
        # patch projection comes out bit for bit, so its cosine is one up to
        # the rounding of the sum.
        self.assertAlmostEqual(checks['patch']['cosine'], 1.0, places=12)
        other = entry['different_weights_comparison']
        self.assertGreater(other['text_positive_relative_rmse'],
                           checks['text_positive']['relative_rmse'],
                           'the quantization gap has to be larger than the same-weight gap')

    def test_default_canvas_gap_to_pytorch_is_recorded(self):
        report = read('q4_k_tiled.json')
        gap = report['default_canvas']['vs_pytorch_cuda']
        steps = gap['steps_4']
        # The ratio has to follow from the two seconds it was measured from.
        for stage in ('dit', 'vae'):
            case = steps[stage]
            self.assertAlmostEqual(case['slower_by'],
                                   case['candidate_s'] / case['reference_s'],
                                   places=2, msg=stage)
        total = steps['total']
        self.assertAlmostEqual(total['candidate_s'],
                               steps['dit']['candidate_s'] + steps['vae']['candidate_s'],
                               places=1)
        self.assertAlmostEqual(total['reference_s'],
                               steps['dit']['reference_s'] + steps['vae']['reference_s'],
                               places=1)
        self.assertGreater(total['slower_by'], 1.0)
        # The fifty step run is the one that was measured, not extrapolated.
        fifty = gap['steps_50']
        canvas = report['default_canvas']['default_50_steps']
        self.assertEqual(fifty['candidate_s'], canvas['wall_s'])
        self.assertLess(fifty['slower_by'], total['slower_by'],
                        'the reference needs no trace over fifty steps, so it is relatively faster')

    def test_tiled_comparisons_are_reproducible_from_recorded_values(self):
        report = read('q4_k_tiled.json')
        for run in ('4/auto', '4/vulkan', '12/auto'):
            self.assertEqual(report['validation'][run + '/cli'], report['validation'][run + '/http'])
        for name, case in report['validation'].items():
            if not name.endswith('-baseline'):
                self.assertGreater(case['tiled_q4_k'], 0)
                self.assertEqual(sum(case['trace_grid_counts'].values()), case['tiled_q4_k'], name)
        video = report['auto_vs_strict_vulkan_4_steps']
        errors = video['per_frame_rgb_sum_squared_difference']
        self.assertEqual(len(errors), video['rgb_shape'][0])
        self.assertEqual(math.prod(video['rgb_shape']), video['rgb_channel_values'])
        self.assertAlmostEqual(math.sqrt(sum(errors) / video['rgb_channel_values']) / 255,
                               video['rmse_over_255'])
        tiny = report['tiny_4_steps_auto']
        self.assertEqual(tiny['tensor_files_before'], tiny['tensor_files_after'])
        self.assertEqual(tiny['mp4_sha256_before'], tiny['mp4_sha256_after'])
        self.assertEqual(len(tiny['tensor_files_before']), tiny['tensor_file_count'])
        self.assertEqual(tiny['tensor_file_count'] + len(tiny['other_checks']), tiny['check_count'])
        original = read('reports/tiny/q4_k-auto.json')
        self.assertEqual(tiny['mp4_sha256_before'], original['cli']['mp4_sha256'])
        self.assertCountEqual([*tiny['tensor_files_before'], *tiny['other_checks']],
                              original['same_weight'])
