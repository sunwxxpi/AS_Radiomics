"""gated end-to-end 의 refit 이 test 를 열지 않고, test 추론이 따로 refit 가중치로만 도는지 가짜 데이터로 검증한다."""

import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gated_models.end_to_end import (DEVELOPMENT_GATE_OUTPUTS_CSV_NAME, DEVELOPMENT_PROBS_CSV_NAME,
                                     FOLD_EPOCHS_CSV_NAME, GATE_OUTPUT_VALUE_COLUMNS, TEST_GATE_OUTPUTS_CSV_NAME)
from train_gated_end_to_end import (GATE_DIAGNOSTICS_CSV_NAME, PREDICTIONS_CSV_NAME, RECORDS_LOCK_NAME,
                                    SUMMARY_CSV_NAME, parse_folds, record_lock)

REFIT_CHECKPOINT = 'refit_model.pth'
SMOKE_TEST_ROWS = 6


def run_smoke(output_dir, *args):
    """가짜 데이터로 한 단계를 CPU 에서 돌린다. 별도 프로세스라 `Config` 를 바꾼 것이 다른 테스트로 새지 않는다."""
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'MPLCONFIGDIR': '/tmp/as-radiomics-mpl',
           'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}
    return subprocess.run([sys.executable, str(ROOT / 'train_gated_end_to_end.py'), '--smoke-test',
                           '--output-dir', output_dir, *args],
                          cwd=ROOT, env=env, capture_output=True, text=True)


class SplitStagesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.output_dir = cls.tmp.name
        cls.all_run = run_smoke(cls.output_dir, '--stage', 'all')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def path(self, name):
        return os.path.join(self.output_dir, name)

    def test_all_trains_folds_and_refit_without_opening_test(self):
        self.assertEqual(self.all_run.returncode, 0, self.all_run.stdout[-2000:])
        self.assertTrue(os.path.exists(self.path(REFIT_CHECKPOINT)))
        self.assertFalse(os.path.exists(self.path(PREDICTIONS_CSV_NAME)))
        self.assertFalse(os.path.exists(self.path(SUMMARY_CSV_NAME)))

    def test_folds_record_the_gate_outputs_of_every_held_out_case(self):
        probabilities = pd.read_csv(self.path(DEVELOPMENT_PROBS_CSV_NAME))
        outputs = pd.read_csv(self.path(DEVELOPMENT_GATE_OUTPUTS_CSV_NAME))
        self.assertEqual(list(outputs.columns), ['case_id', 'fold', 'true_label', *GATE_OUTPUT_VALUE_COLUMNS])
        self.assertEqual(outputs[['case_id', 'fold']].values.tolist(), probabilities[['case_id', 'fold']].values.tolist())
        self.assertTrue(outputs['gate_mean'].between(0, 1).all())
        self.assertGreater(outputs['gate_mean'].nunique(), 1)

    def test_gate_diagnostics_cover_every_fold_and_the_refit(self):
        diagnostics = pd.read_csv(self.path(GATE_DIAGNOSTICS_CSV_NAME)).set_index('model')
        self.assertEqual(sorted(diagnostics.index), ['fold 1', 'fold 2', 'refit'])
        self.assertTrue((diagnostics[['gate_radiomics_change', 'gate_dl_change']] > 0).all().all())
        folds = diagnostics.loc[['fold 1', 'fold 2']]
        self.assertFalse(folds[['gate_mean', 'macro_auroc', 'macro_auroc_without_radiomics',
                                'macro_auroc_without_dl']].isna().any().any())

    def test_fold_records_carry_the_gate_settings(self):
        recorded = pd.read_csv(self.path(FOLD_EPOCHS_CSV_NAME))
        self.assertEqual(set(recorded['gate']), {'learned'})
        self.assertEqual(set(recorded['encoder_init']), {'coca'})
        self.assertEqual((recorded['modality_dropout'].iloc[0], recorded['aux_weight'].iloc[0]), (0.2, 0.5))

    def test_test_stage_infers_with_the_refit_weights(self):
        result = run_smoke(self.output_dir, '--stage', 'test')
        self.assertEqual(result.returncode, 0, result.stdout[-2000:])
        predictions = pd.read_csv(self.path(PREDICTIONS_CSV_NAME))
        self.assertEqual(len(predictions), SMOKE_TEST_ROWS)
        self.assertTrue(predictions['case_id'].str.startswith('val_').all())
        self.assertTrue(os.path.exists(self.path(SUMMARY_CSV_NAME)))
        outputs = pd.read_csv(self.path(TEST_GATE_OUTPUTS_CSV_NAME))
        self.assertEqual(list(outputs.columns), ['case_id', *GATE_OUTPUT_VALUE_COLUMNS])
        self.assertEqual(outputs['case_id'].tolist(), predictions['case_id'].tolist())

    def other_arm(self, root, relabel=None):
        """test 행의 radiomics 와 영상을 바꾼 다른 팔 한 벌. 케이스 이름은 fixture 의 test 행과 같다."""
        fixture = os.path.join(self.output_dir, 'fixture')
        features = pd.read_csv(os.path.join(fixture, 'features.csv'))
        features = features[features['data_source'] == 'val'].copy()
        radiomics = [column for column in features.columns if column.startswith('original_')]
        features[radiomics] = features[radiomics] + 1.0
        if relabel:
            features.loc[features['case_id'] == relabel, 'severity'] = 'severe'
        features_path = os.path.join(root, 'features.csv')
        features.to_csv(features_path, index=False)
        images = os.path.join(root, 'dataset', 'imagesVal')
        os.makedirs(images)
        for name in os.listdir(os.path.join(fixture, 'imagesVal')):
            volume = nib.load(os.path.join(fixture, 'imagesVal', name))
            nib.save(nib.Nifti1Image(np.asanyarray(volume.dataobj)[::-1].copy(), volume.affine),
                     os.path.join(images, name))
        return features_path, os.path.join(root, 'dataset')

    def test_test_stage_infers_another_arm_into_its_own_directory(self):
        with tempfile.TemporaryDirectory() as root:
            features_path, base_dir = self.other_arm(root)
            target = os.path.join(root, 'out')
            own = run_smoke(self.output_dir, '--stage', 'test')
            self.assertEqual(own.returncode, 0, own.stdout[-2000:])
            before = pd.read_csv(self.path(PREDICTIONS_CSV_NAME))

            result = run_smoke(self.output_dir, '--stage', 'test', '--test-features', features_path,
                               '--test-base-dir', base_dir, '--test-output-dir', target)
            self.assertEqual(result.returncode, 0, result.stdout[-2000:])
            other = pd.read_csv(os.path.join(target, PREDICTIONS_CSV_NAME))
            self.assertEqual(other['case_id'].tolist(), before['case_id'].tolist())
            self.assertEqual(other['actual_label'].tolist(), before['actual_label'].tolist())
            probability = [column for column in other.columns if column.endswith('_probability')]
            self.assertFalse(np.allclose(other[probability], before[probability]))
            self.assertTrue(os.path.exists(os.path.join(target, TEST_GATE_OUTPUTS_CSV_NAME)))
            self.assertTrue(os.path.exists(os.path.join(target, SUMMARY_CSV_NAME)))
            pd.testing.assert_frame_equal(pd.read_csv(self.path(PREDICTIONS_CSV_NAME)), before)

    def test_another_arm_with_a_different_label_stops(self):
        with tempfile.TemporaryDirectory() as root:
            features_path, base_dir = self.other_arm(root, relabel='val_normal_0')
            target = os.path.join(root, 'out')
            result = run_smoke(self.output_dir, '--stage', 'test', '--test-features', features_path,
                               '--test-base-dir', base_dir, '--test-output-dir', target)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('라벨', result.stdout)
            self.assertFalse(os.path.exists(os.path.join(target, PREDICTIONS_CSV_NAME)))

    def test_another_arm_needs_all_three_arguments_and_the_test_stage(self):
        for arguments in (('--stage', 'test', '--test-features', 'x.csv'),
                          ('--stage', 'refit', '--test-features', 'x.csv', '--test-base-dir', 'x',
                           '--test-output-dir', 'x')):
            with self.subTest(arguments=arguments):
                result = run_smoke(self.output_dir, *arguments)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('--test-features', result.stderr)

    def test_test_stage_rejects_refit_weights_from_another_end_epoch(self):
        with tempfile.TemporaryDirectory() as other:
            self.assertEqual(run_smoke(other, '--stage', 'all').returncode, 0)
            checkpoint = torch.load(os.path.join(other, REFIT_CHECKPOINT), map_location='cpu', weights_only=False)
            checkpoint['epoch'] += 1
            torch.save(checkpoint, os.path.join(other, REFIT_CHECKPOINT))
            result = run_smoke(other, '--stage', 'test')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('종료 epoch', result.stdout)
            self.assertFalse(os.path.exists(os.path.join(other, PREDICTIONS_CSV_NAME)))


class TestStageNeedsRefitTests(unittest.TestCase):
    def test_test_stage_without_refit_weights_stops(self):
        with tempfile.TemporaryDirectory() as output_dir:
            self.assertEqual(run_smoke(output_dir, '--stage', 'folds').returncode, 0)
            result = run_smoke(output_dir, '--stage', 'test')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('--stage refit', result.stdout)
            self.assertFalse(os.path.exists(os.path.join(output_dir, PREDICTIONS_CSV_NAME)))


class GateOffTests(unittest.TestCase):
    def test_fixed_gate_runs_with_a_constant_image_share_and_refuses_to_mix_with_a_learned_gate(self):
        with tempfile.TemporaryDirectory() as output_dir:
            result = run_smoke(output_dir, '--stage', 'folds', '--folds', '1', '--gate', 'fixed')
            self.assertEqual(result.returncode, 0, result.stdout[-2000:])
            outputs = pd.read_csv(os.path.join(output_dir, DEVELOPMENT_GATE_OUTPUTS_CSV_NAME))
            self.assertEqual(set(outputs['gate_mean']), {0.5})
            diagnostics = pd.read_csv(os.path.join(output_dir, GATE_DIAGNOSTICS_CSV_NAME))
            self.assertEqual(diagnostics['gate_radiomics_change'].tolist(), [0.0])

            mixed = run_smoke(output_dir, '--stage', 'folds', '--folds', '2')
            self.assertNotEqual(mixed.returncode, 0)
            self.assertIn('다른 설정', mixed.stdout)


class ParseFoldsTests(unittest.TestCase):
    def test_folds_are_refused_outside_fold_training(self):
        for stage in ('refit', 'test'):
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                parse_folds('1', stage)


class RecordLockTests(unittest.TestCase):
    def test_a_second_writer_waits_while_the_lock_is_held(self):
        with tempfile.TemporaryDirectory() as output_dir:
            with record_lock(output_dir):
                with open(os.path.join(output_dir, RECORDS_LOCK_NAME), 'w') as other:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with open(os.path.join(output_dir, RECORDS_LOCK_NAME), 'w') as other:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)


if __name__ == '__main__':
    unittest.main()
