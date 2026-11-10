"""gated 탐색이 정한 설정 7개를 fold job 으로 돌리고, 기록이 맞는 설정만 견줘 stage 1 설정과 stage 2 `C` 를 고르는지 검증한다."""

import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate_end_to_end_stage2 import ANCHOR_C_GRID, STAGE1_HEAD_NAME, anchor_name, candidate_name
from evaluate_end_to_end_stage2 import FOLD_METRICS_CSV_NAME as STAGE2_FOLD_METRICS_CSV_NAME
from gated_models.end_to_end import FOLD_EPOCHS_CSV_NAME, MODEL_NAME
import search_gated
from search_gated import (ANCHOR_C_ORDER, SETTINGS, expected_settings, pending_jobs, run_jobs, select_anchor_c,
                          select_setting, setting_args)
from train_gated_end_to_end import FOLD_METRICS_CSV_NAME

FOLDS = (1, 2, 3, 4, 5)
SETTING_NAMES = [name for name, _ in SETTINGS]


def write_setting(root, name, aurocs, overrides=None, features_sha='a' * 64, folds=FOLDS, checkpoints=FOLDS):
    """설정 하나의 fold 기록. `overrides` 로 기록된 설정값을 일부러 어긋나게 만든다."""
    directory = os.path.join(root, name)
    os.makedirs(directory, exist_ok=True)
    pd.DataFrame([{'model': MODEL_NAME, 'fold': fold, 'n': 62, 'accuracy': 0.7, 'macro_f1': 0.7,
                   'macro_auroc': auroc} for fold, auroc in zip(folds, aurocs)]).to_csv(
        os.path.join(directory, FOLD_METRICS_CSV_NAME), index=False)
    recorded = {**expected_settings(name), 'features_sha256': features_sha, 'fold_assignment_sha256': 'b' * 64,
                **(overrides or {})}
    pd.DataFrame([{'fold': fold, 'best_epoch': 10 + fold, **recorded} for fold in folds]).to_csv(
        os.path.join(directory, FOLD_EPOCHS_CSV_NAME), index=False)
    for fold in checkpoints:
        Path(directory, f'fold_{fold}_best_model.pth').touch()


class SettingsTests(unittest.TestCase):
    def test_default_comes_first_and_every_other_setting_changes_one_axis(self):
        self.assertEqual(SETTINGS[0], ('default', {}))
        self.assertEqual(len(set(SETTING_NAMES)), 7)
        self.assertEqual({tuple(overrides.items())[0] for _, overrides in SETTINGS[1:]},
                         {('learning_rate', 5e-5), ('learning_rate', 2e-4), ('backbone_lr_ratio', 0.01),
                          ('backbone_lr_ratio', 1.0), ('dropout', 0.5), ('weight_decay', 0.1)})
        self.assertTrue(all(len(overrides) == 1 for _, overrides in SETTINGS[1:]))

    def test_default_matches_the_design(self):
        default = expected_settings('default')
        self.assertEqual((default['learning_rate'], default['backbone_lr_ratio'], default['dropout'],
                          default['weight_decay']), (1e-4, 0.1, 0.3, 0.01))
        self.assertEqual(default['encoder_init'], 'dl')

    def test_setting_args_pass_only_the_changed_axis(self):
        self.assertEqual(setting_args('default'), [])
        self.assertEqual(setting_args('lr5e-5'), ['--learning-rate', '5e-05'])
        self.assertEqual(setting_args('dropout0.5'), ['--dropout', '0.5'])

    def test_anchor_order_covers_the_grid_with_the_previous_value_first(self):
        self.assertEqual(sorted(ANCHOR_C_ORDER), sorted(ANCHOR_C_GRID))
        self.assertEqual(ANCHOR_C_ORDER[0], 1e-3)


class PendingJobsTests(unittest.TestCase):
    def test_skips_folds_with_both_a_record_and_weights(self):
        with tempfile.TemporaryDirectory() as root:
            write_setting(root, 'default', [0.8, 0.8], folds=(1, 2), checkpoints=(1,))
            pending = pending_jobs(root)
        self.assertNotIn(('default', 1), pending)
        self.assertIn(('default', 2), pending)
        self.assertEqual(len(pending), 7 * 5 - 1)
        self.assertEqual(pending[:4], [('default', 2), ('default', 3), ('default', 4), ('default', 5)])


class RunJobsTests(unittest.TestCase):
    def test_each_job_runs_once_and_failures_stop_the_search(self):
        calls, lock = [], threading.Lock()

        def runner(job, gpu):
            with lock:
                calls.append((job, gpu))
            return 1 if job == ('lr2e-4', 3) else 0

        jobs = [(name, fold) for name in SETTING_NAMES[:3] for fold in FOLDS]
        with self.assertRaises(RuntimeError) as raised:
            run_jobs(jobs, ['1', '0'], runner)
        self.assertIn('lr2e-4', str(raised.exception))
        self.assertEqual(sorted(job for job, _ in calls), sorted(jobs))

    def test_one_gpu_runs_jobs_in_order(self):
        calls = []
        run_jobs([('default', 1), ('default', 2)], ['1'], lambda job, gpu: calls.append((job, gpu)) or 0)
        self.assertEqual(calls, [(('default', 1), '1'), (('default', 2), '1')])


class SelectSettingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name

    def write_all(self, best='wd0.1', tie=None, **overrides):
        for name in SETTING_NAMES:
            score = 0.9 if name in (best, tie) else 0.8
            write_setting(self.root, name, [score] * 5, **overrides.get(name, {}))

    def test_selects_the_highest_mean(self):
        self.write_all()
        table, chosen = select_setting(self.root)
        self.assertEqual(chosen, 'wd0.1')
        self.assertEqual(table['setting'].tolist(), SETTING_NAMES)
        self.assertEqual(int(table['selected'].sum()), 1)
        self.assertEqual(table.loc[table['selected'], 'refit_end_epoch'].item(), 13)

    def test_tie_goes_to_the_earlier_setting(self):
        self.write_all(best='wd0.1', tie='lr5e-5')
        self.assertEqual(select_setting(self.root)[1], 'lr5e-5')

    def test_refuses_a_setting_recorded_with_other_values(self):
        self.write_all(**{'ratio1': {'overrides': {'backbone_lr_ratio': 0.1}}})
        with self.assertRaises(RuntimeError):
            select_setting(self.root)

    def test_refuses_settings_trained_on_different_features(self):
        self.write_all(**{'dropout0.5': {'features_sha': 'c' * 64}})
        with self.assertRaises(RuntimeError):
            select_setting(self.root)

    def test_refuses_a_setting_with_missing_folds(self):
        self.write_all(**{'lr2e-4': {'folds': (1, 2, 3, 4)}})
        with self.assertRaises(RuntimeError):
            select_setting(self.root)


class SelectAnchorTests(unittest.TestCase):
    def write_stage2(self, directory, anchored, others=0.95):
        rows = []
        for regularization, score in anchored.items():
            name = candidate_name('within', search_gated.STAGE2_INPUT, 'none', anchor_name(regularization))
            rows += [{'model': name, 'fold': fold, 'n': 62, 'accuracy': 0.7, 'macro_f1': 0.7, 'macro_auroc': score}
                     for fold in FOLDS]
        for name in (STAGE1_HEAD_NAME, candidate_name('within', search_gated.STAGE2_INPUT, 'none', 'MLP1')):
            rows += [{'model': name, 'fold': fold, 'n': 62, 'accuracy': 0.7, 'macro_f1': 0.7, 'macro_auroc': others}
                     for fold in FOLDS]
        pd.DataFrame(rows).to_csv(os.path.join(directory, STAGE2_FOLD_METRICS_CSV_NAME), index=False)

    def test_selects_among_anchored_candidates_only(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_stage2(directory, {1e-4: 0.85, 1e-3: 0.86, 1e-2: 0.87, 1e-1: 0.84, 1.0: 0.83})
            table, chosen = select_anchor_c(directory)
        self.assertEqual(chosen, 1e-2)
        self.assertEqual(sorted(table['C']), sorted(ANCHOR_C_GRID))

    def test_tie_goes_to_the_previous_value(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_stage2(directory, {1e-4: 0.86, 1e-3: 0.86, 1e-2: 0.85, 1e-1: 0.84, 1.0: 0.83})
            self.assertEqual(select_anchor_c(directory)[1], 1e-3)

    def test_refuses_a_grid_missing_a_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_stage2(directory, {1e-4: 0.86, 1e-3: 0.86, 1e-2: 0.85, 1e-1: 0.84})
            with self.assertRaises(RuntimeError):
                select_anchor_c(directory)


if __name__ == '__main__':
    unittest.main()
