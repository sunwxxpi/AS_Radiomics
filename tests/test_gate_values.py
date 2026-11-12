"""fold 체크포인트에서 다시 낸 차원별 gate 값이 학습 때 남긴 held-out 출력과 같은 모델 · 같은 행의 것인지 검증한다."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gated_models.end_to_end import (DEVELOPMENT_GATE_OUTPUTS_CSV_NAME, DEVELOPMENT_PROBS_CSV_NAME,
                                     EndToEndGatedClassifier, build_stub_encoder)
from gated_models.gate_values import (GATE_VALUE_SUMMARY_CSV_NAME, GATE_VALUES_NPZ_NAME, association_rows,
                                      class_rows, dimension_association_rows, gate_components, gate_shift,
                                      image_share, summary_rows)

RADIOMICS_DIM, DL_DIM, FUSION_DIM, CLASSES = 6, 8, 5, 3


def run_script(script, output_dir, *args):
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'MPLCONFIGDIR': '/tmp/as-radiomics-mpl',
           'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}
    return subprocess.run([sys.executable, str(ROOT / script), '--smoke-test', *args], cwd=ROOT, env=env,
                          capture_output=True, text=True)


class GateComponentsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        backbone, dl_dim = build_stub_encoder(DL_DIM)
        self.model = EndToEndGatedClassifier(backbone, RADIOMICS_DIM, dl_dim, CLASSES, fusion_dim=FUSION_DIM,
                                             hidden_dims=(7,), dropout=0.0).eval()
        generator = torch.Generator().manual_seed(1)
        self.images = torch.randn(4, 1, 4, 6, 6, generator=generator)
        self.radiomics = torch.randn(4, RADIOMICS_DIM, generator=generator)

    def test_components_are_the_ones_the_fused_head_was_computed_from(self):
        with torch.no_grad():
            parts = self.model.parts(self.images, self.radiomics)
            components = gate_components(self.model, self.images, self.radiomics)
            z, h_r, h_d = (components[name] for name in ('gate', 'radiomics_projection', 'dl_projection'))
            torch.testing.assert_close(z, parts['gate'])
            torch.testing.assert_close(components['logits'], parts['logits'])
            torch.testing.assert_close(self.model.fusion.classifier(z * h_d + (1 - z) * h_r), parts['logits'])


class ImageShareTests(unittest.TestCase):
    def test_share_is_the_image_side_of_the_fused_magnitude(self):
        h_r, h_d = np.array([[0.5, -0.5], [1.0, 0.0]]), np.array([[-0.5, 0.5], [0.0, 0.2]])
        np.testing.assert_allclose(image_share(np.ones((2, 2)), h_r, h_d), [1.0, 1.0])
        np.testing.assert_allclose(image_share(np.zeros((2, 2)), h_r, h_d), [0.0, 0.0])
        np.testing.assert_allclose(image_share(np.full((2, 2), 0.5), h_r, h_d), [0.5, 0.2 / 1.2])

    def test_summary_measures_spread_within_each_fold(self):
        gate = np.array([[0.2, 0.8], [0.4, 0.8], [0.5, 0.5], [0.5, 0.5]])
        rows = pd.DataFrame(summary_rows(folds=np.array([1, 1, 2, 2]), labels=np.array(['normal', 'severe'] * 2),
                                         gate=gate, share=np.array([0.1, 0.3, 0.6, 0.6]))).set_index('fold')
        self.assertEqual(list(rows.index), [1, 2])
        self.assertAlmostEqual(rows.loc[1, 'gate_sd_between_patients'], 0.05)
        self.assertAlmostEqual(rows.loc[1, 'gate_sd_within_patient'], 0.25)
        self.assertAlmostEqual(rows.loc[2, 'gate_sd_between_patients'], 0.0)
        self.assertAlmostEqual(rows.loc[1, 'image_share_mean'], 0.2)
        self.assertAlmostEqual(rows.loc[1, 'image_share_severe'], 0.3)


class GateShiftTests(unittest.TestCase):
    def setUp(self):
        self.h_r, self.h_d = np.array([[0.5, -0.5], [1.0, 0.1]]), np.array([[-0.5, 0.5], [0.3, 0.2]])

    def test_a_gate_at_half_shifts_nothing(self):
        np.testing.assert_allclose(gate_shift(np.full((2, 2), 0.5), self.h_r, self.h_d), [0.0, 0.0], atol=1e-12)

    def test_shift_is_the_share_minus_the_share_of_an_even_mix(self):
        gate = np.array([[0.9, 0.9], [0.1, 0.1]])
        shift = gate_shift(gate, self.h_r, self.h_d)
        expected = image_share(gate, self.h_r, self.h_d) - image_share(np.full((2, 2), 0.5), self.h_r, self.h_d)
        np.testing.assert_allclose(shift, expected)
        self.assertGreater(shift[0], 0)
        self.assertLess(shift[1], 0)


class AssociationTests(unittest.TestCase):
    def test_rank_correlation_skips_rows_without_the_target(self):
        values = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        rows = pd.DataFrame(association_rows(values, {'rising': np.array([1.0, 2.0, np.nan, 4.0, 5.0]),
                                                      'falling': -values})).set_index('target')
        self.assertEqual(rows.loc['rising', 'n'], 4)
        self.assertAlmostEqual(rows.loc['rising', 'rho'], 1.0)
        self.assertAlmostEqual(rows.loc['falling', 'rho'], -1.0)

    def test_a_constant_value_has_no_correlation(self):
        row = association_rows(np.full(5, 0.5), {'target': np.arange(5.0)})[0]
        self.assertTrue(np.isnan(row['rho']))
        self.assertEqual(row['n'], 5)

    def test_dimensions_are_tested_within_each_fold(self):
        random = np.random.RandomState(0)
        target = np.concatenate([np.arange(30.0), np.arange(30.0)])
        gate = random.uniform(0.3, 0.7, size=(60, 4))
        gate[:30, 0] = np.linspace(0.2, 0.8, 30)
        rows = pd.DataFrame(dimension_association_rows(gate, np.repeat([1, 2], 30), {'target': target})).set_index('fold')
        self.assertEqual(list(rows.index), [1, 2])
        self.assertAlmostEqual(rows.loc[1, 'max_abs_rho'], 1.0)
        self.assertGreaterEqual(rows.loc[1, 'n_significant'], 1)
        self.assertLess(rows.loc[2, 'max_abs_rho'], 1.0)
        self.assertEqual(rows.loc[1, 'n_dimensions'], 4)

    def test_class_rows_give_the_mean_and_spread_per_class(self):
        labels = np.array(['normal', 'normal', 'severe', 'severe'])
        rows = pd.DataFrame(class_rows(labels, {'image_share': np.array([0.2, 0.4, 0.6, 0.6])})).set_index('class')
        self.assertEqual(list(rows.index), ['normal', 'nonsevere', 'severe'])
        self.assertAlmostEqual(rows.loc['normal', 'image_share_mean'], 0.3)
        self.assertAlmostEqual(rows.loc['severe', 'image_share_sd'], 0.0)
        self.assertEqual(rows.loc['nonsevere', 'n'], 0)


class ExtractGateValuesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.run_dir = cls.directory.name
        cls.trained = run_script('train_gated_end_to_end.py', cls.run_dir, '--output-dir', cls.run_dir,
                                 '--stage', 'folds')
        cls.extracted = run_script('extract_gate_values.py', cls.run_dir, '--run-dir', cls.run_dir)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_values_cover_every_held_out_case_and_match_the_recorded_gate_mean(self):
        self.assertEqual(self.trained.returncode, 0, self.trained.stdout[-2000:])
        self.assertEqual(self.extracted.returncode, 0, self.extracted.stdout[-2000:] + self.extracted.stderr[-2000:])
        values = np.load(os.path.join(self.run_dir, GATE_VALUES_NPZ_NAME))
        recorded = pd.read_csv(os.path.join(self.run_dir, DEVELOPMENT_GATE_OUTPUTS_CSV_NAME)).set_index('case_id')
        self.assertEqual(sorted(values['case_ids'].tolist()), sorted(recorded.index))
        self.assertEqual(values['gate'].shape, values['dl_projection'].shape)
        self.assertEqual(values['gate'].shape, values['radiomics_projection'].shape)
        np.testing.assert_allclose(values['gate'].mean(axis=1), recorded.loc[values['case_ids'], 'gate_mean'],
                                   atol=1e-5)
        self.assertEqual(values['folds'].tolist(), recorded.loc[values['case_ids'], 'fold'].tolist())

        summary = pd.read_csv(os.path.join(self.run_dir, GATE_VALUE_SUMMARY_CSV_NAME))
        self.assertEqual(summary['fold'].tolist(), [1, 2])
        self.assertTrue(summary['image_share_mean'].between(0, 1).all())

    def test_stops_when_the_checkpoint_does_not_reproduce_the_recorded_probabilities(self):
        with tempfile.TemporaryDirectory() as other:
            self.assertEqual(run_script('train_gated_end_to_end.py', other, '--output-dir', other,
                                        '--stage', 'folds').returncode, 0)
            path = os.path.join(other, DEVELOPMENT_PROBS_CSV_NAME)
            probabilities = pd.read_csv(path)
            columns = [column for column in probabilities.columns if '_proba_' in column]
            probabilities[columns] = probabilities[columns].to_numpy()[::-1]
            probabilities.to_csv(path, index=False)
            result = run_script('extract_gate_values.py', other, '--run-dir', other)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('held-out 확률', result.stdout + result.stderr)
            self.assertFalse(os.path.exists(os.path.join(other, GATE_VALUES_NPZ_NAME)))


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
