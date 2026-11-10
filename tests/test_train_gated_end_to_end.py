"""gated end-to-end 의 refit 이 test 를 열지 않고, test 추론이 따로 refit 가중치로만 도는지 가짜 데이터로 검증한다."""

import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train_gated_end_to_end import (PREDICTIONS_CSV_NAME, RECORDS_LOCK_NAME, SUMMARY_CSV_NAME, parse_folds,
                                    record_lock)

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

    def test_test_stage_infers_with_the_refit_weights(self):
        result = run_smoke(self.output_dir, '--stage', 'test')
        self.assertEqual(result.returncode, 0, result.stdout[-2000:])
        predictions = pd.read_csv(self.path(PREDICTIONS_CSV_NAME))
        self.assertEqual(len(predictions), SMOKE_TEST_ROWS)
        self.assertTrue(predictions['case_id'].str.startswith('val_').all())
        self.assertTrue(os.path.exists(self.path(SUMMARY_CSV_NAME)))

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
