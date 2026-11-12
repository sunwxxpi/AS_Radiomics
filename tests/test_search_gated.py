"""gated 탐색이 정한 설정 7개와 gate-off 대조를 fold job 으로 돌리고, 기록이 맞는 실행만 견줘 pilot 을 판정하고 stage 1 설정을 고르는지 검증한다."""

import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gated_models.end_to_end import FOLD_EPOCHS_CSV_NAME, MODEL_NAME
from search_gated import (PILOT_SETTING, SETTINGS, baseline_score, expected_settings, gate_comparison, gate_frozen,
                          gate_off, judge_gate_learning, judge_pilot, pending_jobs, run_args, run_jobs, select_setting,
                          setting_of, stage1_table)
from train_gated_end_to_end import FOLD_METRICS_CSV_NAME

FOLDS = (1, 2, 3, 4, 5)
SETTING_NAMES = [name for name, _ in SETTINGS]


def write_setting(root, name, aurocs, overrides=None, features_sha='a' * 64, folds=FOLDS, checkpoints=FOLDS):
    """실행 하나의 fold 기록. `overrides` 로 기록된 설정값을 일부러 어긋나게 만든다."""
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
                         {('learning_rate', 5e-5), ('learning_rate', 2e-4), ('modality_dropout', 0.0),
                          ('modality_dropout', 0.4), ('aux_weight', 0.25), ('aux_weight', 1.0)})
        self.assertTrue(all(len(overrides) == 1 for _, overrides in SETTINGS[1:]))

    def test_default_matches_the_design(self):
        default = expected_settings('default')
        self.assertEqual((default['learning_rate'], default['backbone_lr_ratio'], default['dropout'],
                          default['weight_decay'], default['modality_dropout'], default['aux_weight']),
                         (1e-4, 1.0, 0.3, 0.01, 0.2, 0.5))
        self.assertEqual((default['encoder_init'], default['gate'], default['epochs'], default['fusion_dim']),
                         ('coca', 'learned', 150, 128))

    def test_every_setting_trains_the_auxiliary_heads(self):
        self.assertTrue(all(expected_settings(name)['aux_weight'] > 0 for name in SETTING_NAMES))

    def test_run_args_pass_only_the_changed_axis(self):
        self.assertEqual(run_args('default'), [])
        self.assertEqual(run_args('lr5e-5'), ['--learning-rate', '5e-05'])
        self.assertEqual(run_args('md0'), ['--modality-dropout', '0'])

    def test_gate_off_differs_from_its_setting_only_in_the_gate(self):
        self.assertEqual(setting_of(gate_off('aux1')), 'aux1')
        self.assertEqual(run_args(gate_off('aux1')), ['--aux-weight', '1', '--gate', 'fixed'])
        gated, fixed = expected_settings('aux1'), expected_settings(gate_off('aux1'))
        self.assertEqual({key for key in gated if gated[key] != fixed[key]}, {'gate'})
        self.assertEqual(fixed['gate'], 'fixed')

    def test_frozen_gate_differs_from_its_setting_only_in_the_gate(self):
        self.assertEqual(gate_frozen('aux1'), 'aux1_gatefrozen')
        self.assertEqual(setting_of(gate_frozen('aux1')), 'aux1')
        self.assertEqual(run_args(gate_frozen('aux1')), ['--aux-weight', '1', '--gate', 'frozen'])
        gated, frozen = expected_settings('aux1'), expected_settings(gate_frozen('aux1'))
        self.assertEqual({key for key in gated if gated[key] != frozen[key]}, {'gate'})
        self.assertEqual(frozen['gate'], 'frozen')


class PendingJobsTests(unittest.TestCase):
    def test_skips_folds_with_both_a_record_and_weights(self):
        with tempfile.TemporaryDirectory() as root:
            write_setting(root, 'default', [0.8, 0.8], folds=(1, 2), checkpoints=(1,))
            pending = pending_jobs(root, SETTING_NAMES)
        self.assertNotIn(('default', 1), pending)
        self.assertIn(('default', 2), pending)
        self.assertEqual(len(pending), 7 * 5 - 1)

    def test_pilot_runs_pair_up_fold_by_fold(self):
        with tempfile.TemporaryDirectory() as root:
            pending = pending_jobs(root, [PILOT_SETTING, gate_off(PILOT_SETTING)])
        self.assertEqual(pending[:4], [('default', 1), ('default_gateoff', 1), ('default', 2), ('default_gateoff', 2)])
        self.assertEqual(len(pending), 10)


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


class PilotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name

    def compare(self, gated, fixed, **overrides):
        write_setting(self.root, 'default', gated)
        write_setting(self.root, 'default_gateoff', fixed, **overrides)
        return gate_comparison(self.root, 'default')

    def test_comparison_pairs_folds_and_ends_with_the_mean(self):
        table = self.compare([0.9, 0.8, 0.9, 0.8, 0.9], [0.8] * 5)
        self.assertEqual(table['fold'].tolist(), [1, 2, 3, 4, 5, 'mean'])
        self.assertAlmostEqual(table['delta'].iloc[0], 0.1)
        self.assertAlmostEqual(table['gated'].iloc[-1], 0.86)
        self.assertAlmostEqual(table['delta'].iloc[-1], 0.06)

    def test_g1_needs_the_gated_mean_above_both_references(self):
        table = self.compare([0.86] * 5, [0.85] * 5)
        self.assertTrue(judge_pilot(table, baseline=0.84))
        self.assertFalse(judge_pilot(table, baseline=0.86))
        self.assertFalse(judge_pilot(table, baseline=0.87))

    def test_g1_fails_on_a_tie_with_gate_off(self):
        self.assertFalse(judge_pilot(self.compare([0.86] * 5, [0.86] * 5), baseline=0.84))

    def test_refuses_a_gate_off_run_trained_on_different_features(self):
        with self.assertRaises(RuntimeError):
            self.compare([0.86] * 5, [0.85] * 5, features_sha='c' * 64)

    def test_refuses_a_gate_off_run_recorded_with_a_learned_gate(self):
        with self.assertRaises(RuntimeError):
            self.compare([0.86] * 5, [0.85] * 5, overrides={'gate': 'learned'})

    def compare_frozen(self, gated, frozen, **overrides):
        write_setting(self.root, 'default', gated)
        write_setting(self.root, 'default_gatefrozen', frozen, **overrides)
        return gate_comparison(self.root, 'default', 'gate_frozen')

    def test_frozen_comparison_pairs_the_learned_gate_with_the_frozen_one(self):
        table = self.compare_frozen([0.9, 0.8, 0.9, 0.8, 0.9], [0.8] * 5)
        self.assertEqual(list(table.columns), ['fold', 'gated', 'gate_frozen', 'delta'])
        self.assertAlmostEqual(table['gate_frozen'].iloc[-1], 0.8)
        self.assertAlmostEqual(table['delta'].iloc[-1], 0.06)

    def test_g3_needs_the_learned_gate_mean_above_the_frozen_gate(self):
        self.assertTrue(judge_gate_learning(self.compare_frozen([0.86] * 5, [0.85] * 5)))
        self.assertFalse(judge_gate_learning(self.compare_frozen([0.85] * 5, [0.86] * 5)))

    def test_g3_fails_on_a_tie(self):
        self.assertFalse(judge_gate_learning(self.compare_frozen([0.86] * 5, [0.86] * 5)))

    def test_refuses_a_frozen_run_recorded_with_a_fixed_gate(self):
        with self.assertRaises(RuntimeError):
            self.compare_frozen([0.86] * 5, [0.85] * 5, overrides={'gate': 'fixed'})

    def test_baseline_is_the_fold_mean_of_the_original_design(self):
        write_setting(self.root, 'default', [0.8, 0.9, 0.8, 0.9, 0.85])
        self.assertAlmostEqual(baseline_score(os.path.join(self.root, 'default')), 0.85)
        with self.assertRaises(FileNotFoundError):
            baseline_score(os.path.join(self.root, 'absent'))


def stage2_selection(auroc=0.86, accuracy=0.75, macro_f1=0.72):
    """한 설정의 stage 2 후보 표. 첫 행이 그 설정에서 고른 후보다."""
    return pd.DataFrame({'model': [f'Stacking[network](C={c:g})' for c in (1e-3, 1e-2, 1e-1)],
                         'accuracy_mean': [accuracy, 0.9, 0.9], 'macro_f1_mean': [macro_f1, 0.9, 0.9],
                         'macro_auroc_mean': [auroc, 0.85, 0.84], 'macro_auroc_sd': 0.03,
                         'selected': [True, False, False]})


class Stage1TableTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name

    def write_all(self, **overrides):
        for name in SETTING_NAMES:
            write_setting(self.root, name, [0.8] * 5, **overrides.get(name, {}))

    def test_lists_every_setting_with_its_refit_end_epoch(self):
        self.write_all()
        table = stage1_table(self.root)
        self.assertEqual(table['setting'].tolist(), SETTING_NAMES)
        self.assertEqual(set(table['refit_end_epoch']), {13})

    def test_refuses_a_setting_recorded_with_other_values(self):
        self.write_all(**{'md0.4': {'overrides': {'modality_dropout': 0.2}}})
        with self.assertRaises(RuntimeError):
            stage1_table(self.root)

    def test_refuses_settings_trained_on_different_features(self):
        self.write_all(**{'md0': {'features_sha': 'c' * 64}})
        with self.assertRaises(RuntimeError):
            stage1_table(self.root)

    def test_refuses_a_setting_with_missing_folds(self):
        self.write_all(**{'lr2e-4': {'folds': (1, 2, 3, 4)}})
        with self.assertRaises(RuntimeError):
            stage1_table(self.root)


class SelectSettingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # stage 1 헤드는 aux1 이 가장 높다. 고르는 기준은 그 위의 stage 2 다.
        for name in SETTING_NAMES:
            write_setting(tmp.name, name, [0.9 if name == 'aux1' else 0.8] * 5)
        self.stage1 = stage1_table(tmp.name)

    def select(self, **chosen):
        return select_setting(self.stage1, {name: stage2_selection(**chosen.get(name, {})) for name in SETTING_NAMES})

    def test_selects_by_the_stage2_metrics_not_by_the_best_stage1_head(self):
        table, chosen = self.select(md0={'auroc': 0.88})
        self.assertEqual(chosen, 'md0')
        self.assertEqual(table['setting'].tolist(), SETTING_NAMES)
        self.assertEqual(table.loc[table['selected'], 'setting'].tolist(), ['md0'])
        row = table.set_index('setting').loc['md0']
        self.assertEqual(row['stage2_model'], 'Stacking[network](C=0.001)')
        self.assertAlmostEqual(row['stage2_macro_auroc_mean'], 0.88)
        self.assertAlmostEqual(table.set_index('setting').loc['aux1', 'macro_auroc_mean'], 0.9)

    def test_the_three_metrics_count_equally(self):
        # lr5e-5 는 macro-AUROC 만 1위이고, default 는 accuracy · macro-F1 이 1위에 macro-AUROC 이 2위다.
        table, chosen = self.select(**{'lr5e-5': {'auroc': 0.8817, 'accuracy': 0.74, 'macro_f1': 0.70},
                                       'default': {'auroc': 0.8812, 'accuracy': 0.76, 'macro_f1': 0.73}})
        self.assertEqual(chosen, 'default')
        ranks = table.set_index('setting')['stage2_mean_rank']
        self.assertAlmostEqual(ranks['default'], (1 + 1 + 2) / 3)
        self.assertLess(ranks['default'], ranks['lr5e-5'])

    def test_tie_goes_to_the_earlier_setting(self):
        self.assertEqual(self.select(aux1={'auroc': 0.88}, **{'lr5e-5': {'auroc': 0.88}})[1], 'lr5e-5')

    def test_refuses_when_a_setting_has_no_stage2_table(self):
        with self.assertRaises(RuntimeError):
            select_setting(self.stage1, {name: stage2_selection() for name in SETTING_NAMES[:-1]})


if __name__ == '__main__':
    unittest.main()
