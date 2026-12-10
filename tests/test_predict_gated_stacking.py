"""stage 2 test 진입점이 development held-out 출력 전부로 맞춘 한 fit 을 test 출력에 걸고, fold 를 test 자리에 둔 점검이 선택 때의 값과 맞는지 검증한다."""

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predict_gated_stacking
from evaluate_gated_stacking import (DEVELOPMENT_PROBS_CSV_NAMES, FIXED_DEVELOPMENT_PROBS_CSV_NAME, FIXED_NAME,
                                     PROPOSED_NAME, RUN_SETTINGS_CSV_NAME, probability_columns)
from gated_models.adaptive_stacking import AdaptiveStack, adaptive_cross_fit
from gated_models.end_to_end import AUXILIARY_VALUE_COLUMNS, GATE_MEAN_COLUMN, MODEL_NAME, TEST_GATE_OUTPUTS_CSV_NAME
from gated_models.stacking import cross_fit, fit_stack, stack_inputs
from stats.metrics import CLASS_LABELS
from tests.test_gated_stacking import synthetic_outputs, write_stage1
from train_gated_end_to_end import PREDICTIONS_CSV_NAME, save_test_predictions
from trainer.development_cv import pooled

C_OF_ARM = {'gated': 0.1, 'gate_off': 0.01}
FIXED_C = 1.0


def network_inputs(outputs):
    return stack_inputs(outputs['head'], [outputs['radiomics_head'], outputs['dl_head']])


def write_probabilities(path, name, predictions):
    case_ids, folds, y, proba = pooled(predictions)
    pd.DataFrame(dict(zip(probability_columns(name), (case_ids, folds, [CLASS_LABELS[index] for index in y],
                                                      *proba.T)))).to_csv(path, index=False)


def write_test_outputs(directory, outputs):
    os.makedirs(directory, exist_ok=True)
    save_test_predictions(directory, outputs['case_ids'], outputs['y'], outputs['head'])
    pd.DataFrame({'case_id': outputs['case_ids'], GATE_MEAN_COLUMN: outputs['gate_mean'],
                  **dict(zip(AUXILIARY_VALUE_COLUMNS['radiomics'], outputs['radiomics_head'].T)),
                  **dict(zip(AUXILIARY_VALUE_COLUMNS['dl'], outputs['dl_head'].T))}).to_csv(
        os.path.join(directory, TEST_GATE_OUTPUTS_CSV_NAME), index=False)


class PredictTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.development = {'gated': synthetic_outputs(seed=1, radiomics_head=2.0),
                            'gate_off': synthetic_outputs(seed=1, head=0.5, radiomics_head=2.0)}
        self.test = synthetic_outputs(seed=7, radiomics_head=2.0)
        self.test['case_ids'] = np.array([f'test_{index:03d}' for index in range(len(self.test['y']))], dtype=object)
        self.stage2_dir = os.path.join(self.root, 'stage2')
        os.makedirs(self.stage2_dir)
        for arm, outputs in self.development.items():
            write_stage1(os.path.join(self.root, arm), outputs)
            write_probabilities(os.path.join(self.stage2_dir, DEVELOPMENT_PROBS_CSV_NAMES[arm]), PROPOSED_NAME,
                                adaptive_cross_fit(outputs, C_OF_ARM[arm]))
        gated = self.development['gated']
        write_probabilities(os.path.join(self.stage2_dir, FIXED_DEVELOPMENT_PROBS_CSV_NAME), FIXED_NAME,
                            cross_fit(network_inputs(gated), gated['y'], gated['folds'], gated['case_ids'], FIXED_C))
        write_test_outputs(os.path.join(self.root, 'gated'), self.test)
        self.write_settings()

    def write_settings(self):
        pd.DataFrame([{'stage1_dir': os.path.join(self.root, 'gated'), 'gate_off_dir': os.path.join(self.root, 'gate_off'),
                       'features_sha256': 'a' * 64, 'C': C_OF_ARM['gated'], 'gate_off_C': C_OF_ARM['gate_off'],
                       'fixed_C': FIXED_C}]).to_csv(
            os.path.join(self.stage2_dir, RUN_SETTINGS_CSV_NAME), index=False)

    def run_entry(self, **overrides):
        args = SimpleNamespace(**{'stage2_dir': self.stage2_dir, 'arm': 'gated', 'test_dir': None, 'fold_assignment': None,
                                  'check_folds': False, 'fixed_coefficients': False, **overrides})
        outputs = self.development['gated']
        fold_of_case = dict(zip(outputs['case_ids'], outputs['folds'].tolist()))
        output_dir = os.path.join(self.root, 'out')
        os.makedirs(output_dir, exist_ok=True)
        with mock.patch.object(predict_gated_stacking, 'load_fold_assignment', return_value=fold_of_case):
            return predict_gated_stacking.run(args, output_dir), output_dir

    def expected(self, arm, target):
        outputs = self.development[arm]
        return AdaptiveStack(C_OF_ARM[arm]).fit(outputs).predict_proba(target)

    def read_probabilities(self, output_dir, name=PROPOSED_NAME):
        frame = pd.read_csv(os.path.join(output_dir, PREDICTIONS_CSV_NAME))
        columns = [f'{name}_{label}_probability' for label in CLASS_LABELS]
        return frame, frame[columns].to_numpy()

    def test_test_rows_get_the_fit_on_every_development_row(self):
        _, output_dir = self.run_entry()
        frame, proba = self.read_probabilities(output_dir)
        self.assertEqual(frame['case_id'].tolist(), self.test['case_ids'].tolist())
        np.testing.assert_allclose(proba, self.expected('gated', self.test), atol=1e-12)
        self.assertEqual(frame['actual_label'].tolist(), [CLASS_LABELS[index] for index in self.test['y']])

    def test_another_arm_s_test_outputs_get_the_same_fit(self):
        other = synthetic_outputs(seed=9, radiomics_head=1.0)
        other['case_ids'] = self.test['case_ids']
        write_test_outputs(os.path.join(self.root, 'gt_arm'), other)
        _, output_dir = self.run_entry(test_dir=os.path.join(self.root, 'gt_arm'))
        _, proba = self.read_probabilities(output_dir)
        np.testing.assert_allclose(proba, self.expected('gated', other), atol=1e-12)

    def test_gate_off_arm_uses_its_own_stage_1_and_c(self):
        write_test_outputs(os.path.join(self.root, 'gate_off'), self.test)
        _, output_dir = self.run_entry(arm='gate_off')
        _, proba = self.read_probabilities(output_dir)
        np.testing.assert_allclose(proba, self.expected('gate_off', self.test), atol=1e-12)

    def test_fold_check_reproduces_the_selection_probabilities_without_test_outputs(self):
        os.remove(os.path.join(self.root, 'gated', PREDICTIONS_CSV_NAME))
        check, output_dir = self.run_entry(check_folds=True)
        self.assertEqual(check['fold'].tolist(), [1, 2, 3, 4, 5])
        self.assertLess(check['max_abs_difference'].max(), predict_gated_stacking.FOLD_CHECK_TOLERANCE)
        self.assertFalse(os.path.exists(os.path.join(output_dir, PREDICTIONS_CSV_NAME)))

    def test_fold_check_stops_when_the_stored_probabilities_differ(self):
        path = os.path.join(self.stage2_dir, DEVELOPMENT_PROBS_CSV_NAMES['gated'])
        frame = pd.read_csv(path)
        frame.iloc[0, 3:] = [0.2, 0.3, 0.5]
        frame.to_csv(path, index=False)
        with self.assertRaises(RuntimeError):
            self.run_entry(check_folds=True)

    def test_refuses_test_outputs_whose_two_files_list_other_cases(self):
        path = os.path.join(self.root, 'gated', TEST_GATE_OUTPUTS_CSV_NAME)
        pd.read_csv(path).iloc[1:].to_csv(path, index=False)
        with self.assertRaises(RuntimeError):
            self.run_entry()

    def test_fixed_coefficient_contrast_is_the_stacking_without_the_disagreement_terms(self):
        _, output_dir = self.run_entry(fixed_coefficients=True)
        _, proba = self.read_probabilities(output_dir, FIXED_NAME)
        gated = self.development['gated']
        expected = fit_stack(network_inputs(gated), gated['y'], FIXED_C).predict_proba(network_inputs(self.test))
        np.testing.assert_allclose(proba, expected, atol=1e-12)

    def test_fixed_coefficient_fold_check_reads_its_own_selection_probabilities(self):
        check, _ = self.run_entry(check_folds=True, fixed_coefficients=True)
        self.assertLess(check['max_abs_difference'].max(), predict_gated_stacking.FOLD_CHECK_TOLERANCE)

    def test_fixed_coefficient_contrast_exists_only_for_the_gated_arm(self):
        with self.assertRaises(ValueError):
            self.run_entry(arm='gate_off', fixed_coefficients=True)

    def test_stage_1_predictions_are_read_under_the_stage_1_model_name(self):
        frame = pd.read_csv(os.path.join(self.root, 'gated', PREDICTIONS_CSV_NAME))
        self.assertIn(f'{MODEL_NAME}_normal_probability', frame.columns)


if __name__ == '__main__':
    unittest.main()
