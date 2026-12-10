"""stage 2 stacking 이 held-out 출력만으로 맞추고 융합 헤드 쪽으로 수축하며, 후보와 gate-off 대조를 정한 규칙대로 고르는지 검증한다."""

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
import evaluate_gated_stacking
from gated_models.adaptive_stacking import adaptive_cross_fit, candidate_name as adaptive_candidate_name
from gated_models.end_to_end import (AUXILIARY_VALUE_COLUMNS, DEVELOPMENT_GATE_OUTPUTS_CSV_NAME,
                                     DEVELOPMENT_PROBS_CSV_NAME, FOLD_EPOCHS_CSV_NAME, GATE_MEAN_COLUMN,
                                     PROBABILITY_VALUE_COLUMNS)
from gated_models.stacking import (C_ORDER, INPUT_SETS, candidate_name, cross_fit, evaluate_candidates, fit_and_predict,
                                   fit_stack, load_stage1_outputs, select_candidate, select_rows, stack_inputs)
from stats.metrics import CLASS_LABELS, metrics_from_predictions
from trainer.development_cv import pooled

FOLDS = (1, 2, 3, 4, 5)
PER_FOLD = 30


def noisy_probabilities(y, strength, random):
    """정답 클래스의 로짓만 `strength` 만큼 올린 확률. 0 이면 라벨과 무관하다."""
    logits = random.normal(size=(len(y), len(CLASS_LABELS)))
    logits[np.arange(len(y)), y] += strength
    exponent = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exponent / exponent.sum(axis=1, keepdims=True)


def synthetic_outputs(seed=0, head=1.0, radiomics_head=0.0, dl_head=0.0):
    random = np.random.RandomState(seed)
    folds = np.repeat(FOLDS, PER_FOLD)
    y = np.tile(np.arange(len(CLASS_LABELS)), len(folds) // len(CLASS_LABELS))
    return {'case_ids': np.array([f'case_{index:03d}' for index in range(len(y))], dtype=object), 'folds': folds, 'y': y,
            'head': noisy_probabilities(y, head, random),
            'radiomics_head': noisy_probabilities(y, radiomics_head, random),
            'dl_head': noisy_probabilities(y, dl_head, random),
            'gate_mean': random.uniform(0.3, 0.7, size=len(y))}


def macro_auroc(predictions):
    _, _, y_true, y_proba = pooled(predictions)
    return metrics_from_predictions(y_true, y_proba)['overall']['macro_auroc']


def write_stage1(directory, outputs, features_sha='a' * 64):
    os.makedirs(directory, exist_ok=True)
    keys = {'case_id': outputs['case_ids'], 'fold': outputs['folds'],
            'true_label': [CLASS_LABELS[index] for index in outputs['y']]}
    pd.DataFrame({**keys, **dict(zip(PROBABILITY_VALUE_COLUMNS, outputs['head'].T))}).to_csv(
        os.path.join(directory, DEVELOPMENT_PROBS_CSV_NAME), index=False)
    pd.DataFrame({**keys, GATE_MEAN_COLUMN: outputs['gate_mean'],
                  **dict(zip(AUXILIARY_VALUE_COLUMNS['radiomics'], outputs['radiomics_head'].T)),
                  **dict(zip(AUXILIARY_VALUE_COLUMNS['dl'], outputs['dl_head'].T))}).to_csv(
        os.path.join(directory, DEVELOPMENT_GATE_OUTPUTS_CSV_NAME), index=False)
    pd.DataFrame({'fold': FOLDS, 'features_sha256': features_sha}).to_csv(
        os.path.join(directory, FOLD_EPOCHS_CSV_NAME), index=False)


class StackTests(unittest.TestCase):
    def setUp(self):
        self.outputs = synthetic_outputs(radiomics_head=2.0)
        self.X = stack_inputs(self.outputs['head'], [self.outputs['radiomics_head'], self.outputs['dl_head']])

    def test_strong_shrinkage_returns_the_fusion_head(self):
        model = fit_stack(self.X, self.outputs['y'], 1e-9)
        np.testing.assert_allclose(model.predict_proba(self.X), self.outputs['head'], atol=1e-5)

    def test_weak_shrinkage_uses_an_informative_extra_head(self):
        head = macro_auroc(cross_fit(self.X[:, :3], self.outputs['y'], self.outputs['folds'],
                                     self.outputs['case_ids'], 1.0))
        stacked = macro_auroc(cross_fit(self.X, self.outputs['y'], self.outputs['folds'], self.outputs['case_ids'], 1.0))
        self.assertGreater(stacked, head + 0.05)

    def test_a_fold_is_predicted_without_its_own_labels(self):
        y = self.outputs['y'].copy()
        first = cross_fit(self.X, y, self.outputs['folds'], self.outputs['case_ids'], 1.0)[0]
        held_out = self.outputs['folds'] == 1
        y[held_out] = np.roll(y[held_out], 1)
        moved = cross_fit(self.X, y, self.outputs['folds'], self.outputs['case_ids'], 1.0)[0]
        np.testing.assert_array_equal(first.y_proba, moved.y_proba)
        self.assertEqual(first.fold, 1)
        self.assertEqual(len(first.case_ids), PER_FOLD)


class FitAndPredictTests(unittest.TestCase):
    def setUp(self):
        self.outputs = synthetic_outputs(radiomics_head=2.0)

    def test_predicting_a_fold_from_the_others_is_the_cross_fit_of_that_fold(self):
        X = stack_inputs(self.outputs['head'], [self.outputs['radiomics_head'], self.outputs['dl_head']])
        cross_fitted = cross_fit(X, self.outputs['y'], self.outputs['folds'], self.outputs['case_ids'], 0.1)[2]
        held_out = self.outputs['folds'] == 3
        proba = fit_and_predict(select_rows(self.outputs, ~held_out), select_rows(self.outputs, held_out), 'network', 0.1)
        np.testing.assert_array_equal(proba, cross_fitted.y_proba)

    def test_target_rows_do_not_enter_the_fit(self):
        target = synthetic_outputs(seed=5, radiomics_head=2.0)
        first = fit_and_predict(self.outputs, target, 'network', 1.0)
        relabeled = {**target, 'y': np.roll(target['y'], 1)}
        np.testing.assert_array_equal(fit_and_predict(self.outputs, relabeled, 'network', 1.0), first)
        self.assertEqual(first.shape, (len(target['y']), len(CLASS_LABELS)))

    def test_select_rows_keeps_every_stream_aligned(self):
        subset = select_rows(self.outputs, self.outputs['folds'] == 2)
        self.assertEqual({len(value) for value in subset.values()}, {PER_FOLD})
        self.assertEqual(set(subset['folds'].tolist()), {2})


class SelectionTests(unittest.TestCase):
    def test_candidates_cover_both_input_sets_in_selection_order(self):
        outputs = synthetic_outputs()
        rows, predictions, candidates = evaluate_candidates(outputs, INPUT_SETS, radiomics_only=outputs['radiomics_head'])
        self.assertEqual(candidates['model'].tolist(),
                         [candidate_name(input_set, C) for input_set in INPUT_SETS for C in C_ORDER])
        self.assertEqual(len(rows), len(INPUT_SETS) * len(C_ORDER) * len(FOLDS))
        self.assertEqual(set(predictions), set(candidates['model']))

    def test_external_inputs_need_the_radiomics_only_probabilities(self):
        with self.assertRaises(ValueError):
            evaluate_candidates(synthetic_outputs(), ['external'])

    def test_tie_goes_to_the_earlier_candidate(self):
        candidates = pd.DataFrame([{'model': candidate_name(input_set, C), 'input_set': input_set, 'C': C}
                                   for input_set in INPUT_SETS for C in C_ORDER])
        best = {candidate_name('network', 1e-2), candidate_name('external', 1e-3)}
        rows = [{'model': name, 'fold': fold, 'n': 62, 'accuracy': 0.7, 'macro_f1': 0.7,
                 'macro_auroc': 0.9 if name in best else 0.8} for name in candidates['model'] for fold in FOLDS]
        table, chosen = select_candidate(rows, candidates)
        self.assertEqual((chosen['input_set'], chosen['C']), ('network', 1e-2))
        self.assertEqual(int(table['selected'].sum()), 1)
        self.assertEqual(table['model'].tolist(), candidates['model'].tolist())


class LoadStage1Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = tmp.name
        self.outputs = synthetic_outputs()
        self.fold_of_case = dict(zip(self.outputs['case_ids'], self.outputs['folds'].tolist()))

    def test_round_trips_the_held_out_outputs(self):
        write_stage1(self.directory, self.outputs)
        loaded = load_stage1_outputs(self.directory, self.fold_of_case)
        for key in ('folds', 'y'):
            np.testing.assert_array_equal(loaded[key], self.outputs[key])
        for key in ('head', 'radiomics_head', 'dl_head', 'gate_mean'):
            np.testing.assert_allclose(loaded[key], self.outputs[key])

    def test_refuses_a_run_with_a_missing_fold(self):
        partial = {key: value[self.outputs['folds'] != 5] for key, value in self.outputs.items()}
        write_stage1(self.directory, partial)
        with self.assertRaises(ValueError):
            load_stage1_outputs(self.directory, self.fold_of_case)

    def test_refuses_gate_outputs_of_other_labels(self):
        write_stage1(self.directory, self.outputs)
        path = os.path.join(self.directory, DEVELOPMENT_GATE_OUTPUTS_CSV_NAME)
        frame = pd.read_csv(path)
        frame.loc[0, 'true_label'] = CLASS_LABELS[(self.outputs['y'][0] + 1) % len(CLASS_LABELS)]
        frame.to_csv(path, index=False)
        with self.assertRaises(RuntimeError):
            load_stage1_outputs(self.directory, self.fold_of_case)


class RunTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.gated = synthetic_outputs(seed=1, radiomics_head=2.0)
        self.fixed = synthetic_outputs(seed=1, head=0.5, radiomics_head=2.0)
        write_stage1(os.path.join(self.root, 'gated'), self.gated)
        write_stage1(os.path.join(self.root, 'fixed'), self.fixed)
        self.features = os.path.join(self.root, 'features.csv')
        Path(self.features).write_text('features')
        self.output_dir = os.path.join(self.root, 'stage2')
        os.makedirs(self.output_dir)

    def run_evaluation(self, features_sha='a' * 64):
        args = SimpleNamespace(stage1_dir=os.path.join(self.root, 'gated'), gate_off_dir=os.path.join(self.root, 'fixed'),
                               features=self.features, mode='multi', fold_assignment=None)
        fold_of_case = dict(zip(self.gated['case_ids'], self.gated['folds'].tolist()))
        with mock.patch.object(evaluate_gated_stacking, 'load_fold_assignment', return_value=fold_of_case), \
                mock.patch.object(evaluate_gated_stacking, 'file_sha256', return_value=features_sha):
            evaluate_gated_stacking.run(args, self.output_dir)

    def read(self, name):
        return pd.read_csv(os.path.join(self.output_dir, name))

    def test_selects_the_c_of_the_adaptive_stage_2_for_each_arm(self):
        self.run_evaluation()
        settings = self.read(evaluate_gated_stacking.RUN_SETTINGS_CSV_NAME).iloc[0]
        for name, column in ((evaluate_gated_stacking.SELECTION_CSV_NAME, 'C'),
                             (evaluate_gated_stacking.GATE_OFF_SELECTION_CSV_NAME, 'gate_off_C')):
            selection = self.read(name)
            self.assertEqual(selection['model'].tolist(), [adaptive_candidate_name(value) for value in C_ORDER])
            self.assertEqual(settings[column], selection.loc[selection['selected']].iloc[0]['C'])

    def test_selected_probabilities_are_the_adaptive_cross_fit(self):
        self.run_evaluation()
        settings = self.read(evaluate_gated_stacking.RUN_SETTINGS_CSV_NAME).iloc[0]
        frame = self.read(evaluate_gated_stacking.DEVELOPMENT_PROBS_CSV_NAMES['gated'])
        expected = pooled(adaptive_cross_fit(self.gated, float(settings['C'])))[3]
        np.testing.assert_allclose(frame.iloc[:, 3:].to_numpy(), expected, atol=1e-12)

    def test_fixed_coefficient_contrast_is_selected_on_the_same_three_heads(self):
        self.run_evaluation()
        selection = self.read(evaluate_gated_stacking.FIXED_SELECTION_CSV_NAME)
        self.assertEqual(selection['model'].tolist(), [candidate_name('network', value) for value in C_ORDER])
        chosen = selection.loc[selection['selected']].iloc[0]
        settings = self.read(evaluate_gated_stacking.RUN_SETTINGS_CSV_NAME).iloc[0]
        self.assertEqual(settings['fixed_C'], chosen['C'])
        frame = self.read(evaluate_gated_stacking.FIXED_DEVELOPMENT_PROBS_CSV_NAME)
        self.assertEqual(list(frame.columns), list(evaluate_gated_stacking.probability_columns(
            evaluate_gated_stacking.FIXED_NAME)))
        X = stack_inputs(self.gated['head'], [self.gated['radiomics_head'], self.gated['dl_head']])
        expected = pooled(cross_fit(X, self.gated['y'], self.gated['folds'], self.gated['case_ids'], chosen['C']))[3]
        np.testing.assert_allclose(frame.iloc[:, 3:].to_numpy(), expected, atol=1e-12)

    def test_coefficients_are_listed_per_disagreement_percentile_and_output_grade(self):
        self.run_evaluation()
        coefficients = self.read(evaluate_gated_stacking.COEFFICIENTS_CSV_NAME)
        self.assertEqual(coefficients['disagreement_percentile'].tolist(),
                         [value for value in evaluate_gated_stacking.DISAGREEMENT_PERCENTILES for _ in CLASS_LABELS])
        self.assertEqual(coefficients['output'].tolist(),
                         list(CLASS_LABELS) * len(evaluate_gated_stacking.DISAGREEMENT_PERCENTILES))
        self.assertTrue(coefficients['disagreement'].is_monotonic_increasing)

    def test_gate_ablation_pairs_both_stages(self):
        self.run_evaluation()
        ablation = self.read(evaluate_gated_stacking.GATE_ABLATION_CSV_NAME).set_index('stage')
        self.assertEqual(list(ablation.index), ['stage 1', 'stage 2'])
        self.assertGreater(ablation.loc['stage 1', 'macro_auroc_delta_mean'], 0)
        metrics = self.read(evaluate_gated_stacking.FOLD_METRICS_CSV_NAME)
        head = metrics.query("arm == 'gated' and model == 'Stage1Head'")['macro_auroc'].mean()
        self.assertAlmostEqual(ablation.loc['stage 1', 'macro_auroc_gated'], head)

    def test_writes_the_selected_held_out_probabilities_for_both_arms(self):
        self.run_evaluation()
        for name in evaluate_gated_stacking.DEVELOPMENT_PROBS_CSV_NAMES.values():
            frame = self.read(name)
            self.assertEqual(list(frame.columns), list(evaluate_gated_stacking.probability_columns(
                evaluate_gated_stacking.PROPOSED_NAME)))
            self.assertEqual(frame['case_id'].tolist(), self.gated['case_ids'].tolist())
            np.testing.assert_allclose(frame.iloc[:, 3:].sum(axis=1), 1.0)

    def test_refuses_a_stage_1_trained_on_another_features_csv(self):
        with self.assertRaises(RuntimeError):
            self.run_evaluation(features_sha='c' * 64)


if __name__ == '__main__':
    unittest.main()
