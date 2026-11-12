"""development 계측기가 gated 두 갈래를 8단계의 stage 1 출력과 고른 stage 2 설정에서 읽고, C1 · C2 를 제안 모델 기준으로 판정하는지 검증한다."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate_development
from evaluate_development import CANDIDATES, FUSION, PROPOSED, gated_predictions, judge
from evaluate_gated_stacking import RUN_SETTINGS_CSV_NAME
from gated_models.stacking import cross_fit, stack_inputs
from tests.test_gated_stacking import synthetic_outputs, write_stage1
from trainer.development_cv import FOLD_METRICS, FoldPrediction, pooled

NAMES = [name for _, name in CANDIDATES]


def summary(values):
    """모델마다 `(accuracy, macro_f1, macro_auroc)` 평균을 준 요약 표."""
    return pd.DataFrame([{'model': name, **{f'{metric}_mean': value for metric, value in zip(FOLD_METRICS, triple)}}
                         for name, triple in values.items()])


class CandidateTests(unittest.TestCase):
    def test_proposed_model_is_the_two_stage_gated_and_counts_as_a_fusion(self):
        self.assertEqual(PROPOSED, 'Proposed (two-stage gated)')
        self.assertEqual(NAMES[-2:], ['Gated fusion-MLP', PROPOSED])
        self.assertEqual(set(FUSION), {'Ensemble', 'Concatenation fusion', 'Gated fusion-MLP', PROPOSED})


class JudgeTests(unittest.TestCase):
    def test_c1_needs_the_proposed_model_alone_on_top_of_all_three(self):
        values = {name: (0.70, 0.70, 0.86) for name in NAMES}
        values[PROPOSED] = (0.75, 0.72, 0.88)
        self.assertEqual(judge(summary(values)).set_index('criterion').loc['C1', 'passed'], 'Y')
        values['Ensemble'] = (0.75, 0.70, 0.86)
        self.assertEqual(judge(summary(values)).set_index('criterion').loc['C1', 'passed'], 'N')

    def test_c2_compares_the_weakest_fusion_with_the_best_single_modality(self):
        values = {name: (0.70, 0.70, 0.87) for name in NAMES}
        values['Radiomics-only'] = (0.70, 0.70, 0.86)
        values['Deep-learning-only'] = (0.70, 0.70, 0.85)
        self.assertEqual(judge(summary(values)).set_index('criterion').loc['C2', 'passed'], 'Y')
        values['Concatenation fusion'] = (0.70, 0.70, 0.85)
        self.assertEqual(judge(summary(values)).set_index('criterion').loc['C2', 'passed'], 'N')


class GatedPredictionsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.outputs = synthetic_outputs(seed=1, radiomics_head=2.0)
        self.fold_of_case = dict(zip(self.outputs['case_ids'], self.outputs['folds'].tolist()))
        write_stage1(os.path.join(self.root, 'stage1'), self.outputs)
        self.stage2_dir = os.path.join(self.root, 'stage2')
        os.makedirs(self.stage2_dir)
        self.radiomics_only = synthetic_outputs(seed=3, head=1.5)['head']

    def write_settings(self, input_set, regularization):
        pd.DataFrame([{'stage1_dir': os.path.join(self.root, 'stage1'), 'features_sha256': 'a' * 64,
                       'input_set': input_set, 'C': regularization}]).to_csv(
            os.path.join(self.stage2_dir, RUN_SETTINGS_CSV_NAME), index=False)

    def radiomics_predictions(self):
        return [FoldPrediction(fold, self.outputs['case_ids'][self.outputs['folds'] == fold],
                               self.outputs['y'][self.outputs['folds'] == fold],
                               self.radiomics_only[self.outputs['folds'] == fold]) for fold in (1, 2, 3, 4, 5)]

    def predictions(self, features_sha='a' * 64):
        with mock.patch.object(evaluate_development, 'file_sha256', return_value=features_sha):
            return gated_predictions(self.stage2_dir, 'features.csv', self.fold_of_case, self.radiomics_predictions())

    def test_head_is_the_stage_1_output_and_stage_2_is_the_recorded_stacking(self):
        self.write_settings('network', 0.1)
        head, stage2, settings = self.predictions()
        np.testing.assert_allclose(pooled(head)[3], self.outputs['head'], atol=1e-12)
        X = stack_inputs(self.outputs['head'], [self.outputs['radiomics_head'], self.outputs['dl_head']])
        expected = cross_fit(X, self.outputs['y'], self.outputs['folds'], self.outputs['case_ids'], 0.1)
        np.testing.assert_allclose(pooled(stage2)[3], pooled(expected)[3], atol=1e-9)
        self.assertEqual((settings['input_set'], settings['C']), ('network', 0.1))

    def test_external_input_set_appends_the_radiomics_only_probabilities(self):
        self.write_settings('external', 1.0)
        _, stage2, _ = self.predictions()
        X = stack_inputs(self.outputs['head'], [self.radiomics_only])
        expected = cross_fit(X, self.outputs['y'], self.outputs['folds'], self.outputs['case_ids'], 1.0)
        np.testing.assert_allclose(pooled(stage2)[3], pooled(expected)[3], atol=1e-9)

    def test_refuses_a_stage_2_selected_on_another_features_csv(self):
        self.write_settings('network', 0.1)
        with self.assertRaises(RuntimeError):
            self.predictions(features_sha='c' * 64)


if __name__ == '__main__':
    unittest.main()
