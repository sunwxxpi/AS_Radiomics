"""불일치에 따라 계수가 달라지는 stage 2 가 강한 수축에서 융합 헤드로 돌아가고, 헤드의 믿을 만한 정도가 불일치를 따라갈 때 그것을 배우는지 검증한다."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gated_models.adaptive_stacking import (AdaptiveStack, adaptive_cross_fit, candidate_name,
                                            evaluate_adaptive_candidates, fit_and_predict_adaptive,
                                            modality_disagreement)
from gated_models.stacking import C_ORDER, fit_and_predict, select_rows
from trainer.development_cv import pooled
from stats.metrics import CLASS_LABELS
from tests.test_gated_stacking import synthetic_outputs

N_CLASSES = len(CLASS_LABELS)


def sharp(labels, peak=0.9):
    probabilities = np.full((len(labels), N_CLASSES), (1.0 - peak) / (N_CLASSES - 1))
    probabilities[np.arange(len(labels)), labels] = peak
    return probabilities


def disagreement_tracks_reliability(seed, n=600):
    """두 헤드가 같은 등급을 가리키는 행에서는 둘 다 맞고, 엇갈리는 행에서는 둘 다 정답과 무관하다."""
    random = np.random.RandomState(seed)
    y = random.randint(N_CLASSES, size=n)
    agree = random.rand(n) < 0.5
    radiomics_label = np.where(agree, y, random.randint(N_CLASSES, size=n))
    dl_label = np.where(agree, y, (radiomics_label + 1 + random.randint(N_CLASSES - 1, size=n)) % N_CLASSES)
    head = random.dirichlet(np.ones(N_CLASSES), size=n)
    return {'case_ids': np.array([f'case_{index:03d}' for index in range(n)], dtype=object),
            'folds': np.arange(n) % 5, 'y': y, 'head': head,
            'radiomics_head': sharp(radiomics_label), 'dl_head': sharp(dl_label), 'gate_mean': np.full(n, 0.5)}


def mean_log_loss(y, probabilities):
    return float(-np.mean(np.log(probabilities[np.arange(len(y)), y])))


class ModalityDisagreementTest(unittest.TestCase):
    def test_zero_when_the_two_heads_agree(self):
        outputs = synthetic_outputs(seed=1)
        same = {**outputs, 'dl_head': outputs['radiomics_head']}
        np.testing.assert_allclose(modality_disagreement(same), 0.0, atol=1e-12)

    def test_log_two_when_the_heads_share_no_grade(self):
        outputs = {'radiomics_head': np.array([[1.0, 0.0, 0.0]]), 'dl_head': np.array([[0.0, 0.0, 1.0]])}
        np.testing.assert_allclose(modality_disagreement(outputs), np.log(2.0), atol=1e-6)

    def test_symmetric_in_the_two_heads(self):
        outputs = synthetic_outputs(seed=2, radiomics_head=1.0, dl_head=0.5)
        swapped = {**outputs, 'radiomics_head': outputs['dl_head'], 'dl_head': outputs['radiomics_head']}
        np.testing.assert_allclose(modality_disagreement(outputs), modality_disagreement(swapped), atol=1e-12)


class AdaptiveStackTest(unittest.TestCase):
    def test_strong_shrinkage_reproduces_fusion_head(self):
        outputs = synthetic_outputs(seed=3, head=1.5, radiomics_head=1.0, dl_head=0.5)
        np.testing.assert_allclose(fit_and_predict_adaptive(outputs, outputs, 1e-8), outputs['head'], atol=1e-5)

    def test_target_labels_are_not_used(self):
        training = synthetic_outputs(seed=4, head=1.0, radiomics_head=2.0)
        target = synthetic_outputs(seed=5, head=1.0, radiomics_head=2.0)
        shuffled = {**target, 'y': target['y'][::-1].copy()}
        np.testing.assert_array_equal(fit_and_predict_adaptive(training, target, 0.1),
                                      fit_and_predict_adaptive(training, shuffled, 0.1))

    def test_a_row_is_predicted_the_same_whatever_other_target_rows_are_present(self):
        training = synthetic_outputs(seed=6, head=1.0, radiomics_head=2.0, dl_head=1.0)
        target = synthetic_outputs(seed=7, head=1.0, radiomics_head=2.0, dl_head=1.0)
        stack = AdaptiveStack(0.1).fit(training)
        first = np.arange(len(target['y'])) < 10
        np.testing.assert_allclose(stack.predict_proba(select_rows(target, first)), stack.predict_proba(target)[:10],
                                   atol=1e-12)

    def test_learns_to_trust_the_modality_heads_only_when_they_agree(self):
        training, target = disagreement_tracks_reliability(seed=8), disagreement_tracks_reliability(seed=9)
        adaptive = fit_and_predict_adaptive(training, target, 1.0)
        fixed = fit_and_predict(training, target, 'network', 1.0)
        self.assertLess(mean_log_loss(target['y'], adaptive), mean_log_loss(target['y'], fixed) - 0.05)

    def test_coefficients_at_the_training_mean_are_the_fixed_part(self):
        training = synthetic_outputs(seed=10, head=1.0, radiomics_head=2.0, dl_head=1.0)
        stack = AdaptiveStack(0.1).fit(training)
        weight, bias = stack.coefficients_at(float(modality_disagreement(training).mean()))
        np.testing.assert_allclose(weight, stack.model.coef_[:, :3 * N_CLASSES], atol=1e-12)
        np.testing.assert_allclose(bias, stack.model.intercept_, atol=1e-12)

    def test_coefficients_at_a_value_reproduce_the_prediction_for_that_row(self):
        training = synthetic_outputs(seed=11, head=1.0, radiomics_head=2.0, dl_head=1.0)
        stack = AdaptiveStack(0.1).fit(training)
        row = select_rows(training, np.arange(len(training['y'])) == 0)
        weight, bias = stack.coefficients_at(float(modality_disagreement(row)[0]))
        logits = np.hstack([np.log(row[key]) for key in ('head', 'radiomics_head', 'dl_head')]) @ weight.T + bias
        expected = np.exp(logits - logits.max())
        np.testing.assert_allclose(stack.predict_proba(row), expected / expected.sum(), atol=1e-10)

    def test_rejects_training_rows_with_one_disagreement_value(self):
        outputs = synthetic_outputs(seed=12)
        with self.assertRaises(ValueError):
            AdaptiveStack(0.1).fit({**outputs, 'dl_head': outputs['radiomics_head']})

    def test_predict_before_fit_fails(self):
        with self.assertRaises(RuntimeError):
            AdaptiveStack(0.1).predict_proba(synthetic_outputs(seed=13))


class AdaptiveCrossFitTest(unittest.TestCase):
    def test_each_fold_is_predicted_by_a_model_fitted_on_the_other_folds(self):
        outputs = synthetic_outputs(seed=14, head=1.0, radiomics_head=2.0, dl_head=1.0)
        predictions = adaptive_cross_fit(outputs, 0.1)
        self.assertEqual([prediction.fold for prediction in predictions], sorted(set(outputs['folds'].tolist())))
        for prediction in predictions:
            held_out = outputs['folds'] == prediction.fold
            expected = fit_and_predict_adaptive(select_rows(outputs, ~held_out), select_rows(outputs, held_out), 0.1)
            np.testing.assert_array_equal(prediction.case_ids, outputs['case_ids'][held_out])
            np.testing.assert_array_equal(prediction.y_true, outputs['y'][held_out])
            np.testing.assert_array_equal(prediction.y_proba, expected)


class AdaptiveCandidatesTest(unittest.TestCase):
    def test_candidates_follow_the_selection_order_and_hold_the_cross_fit(self):
        outputs = synthetic_outputs(seed=15, head=1.0, radiomics_head=2.0, dl_head=1.0)
        rows, predictions, candidates = evaluate_adaptive_candidates(outputs)
        self.assertEqual(candidates['C'].tolist(), list(C_ORDER))
        self.assertEqual(candidates['model'].tolist(), [candidate_name(value) for value in C_ORDER])
        self.assertEqual({row['model'] for row in rows}, set(candidates['model']))
        name = candidate_name(C_ORDER[3])
        np.testing.assert_array_equal(pooled(predictions[name])[3], pooled(adaptive_cross_fit(outputs, C_ORDER[3]))[3])


if __name__ == '__main__':
    unittest.main()
