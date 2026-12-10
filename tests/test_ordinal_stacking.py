"""연속비 stage 2 가 융합 헤드를 정확히 재현하는 자리에서 출발하고, 두 단계를 정한 행으로만 맞추는지 검증한다."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gated_models.ordinal import (ORDINAL_INPUT_SETS, AnchoredBinaryLogit, HeadAnchoredContinuationRatio,
                                  continuation_inputs, fit_and_predict_ordinal, step_logits)
from stats.metrics import CLASS_LABELS
from tests.test_gated_stacking import synthetic_outputs


def random_probabilities(n, seed=0):
    random = np.random.RandomState(seed)
    logits = random.normal(size=(n, len(CLASS_LABELS))) * 2
    exponent = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exponent / exponent.sum(axis=1, keepdims=True)


class StepLogitsTest(unittest.TestCase):
    def test_steps_are_any_as_and_severe_given_as(self):
        proba = np.array([[0.2, 0.5, 0.3]])
        np.testing.assert_allclose(step_logits(proba), [[np.log(0.8 / 0.2), np.log(0.3 / 0.5)]])


class AnchoredBinaryLogitTest(unittest.TestCase):
    def test_tiny_c_keeps_anchor(self):
        random = np.random.RandomState(0)
        X = random.normal(size=(200, 3))
        y = (random.uniform(size=200) < 0.5).astype(int)
        model = AnchoredBinaryLogit(np.array([1.0, 0.0, 0.0]), C=1e-8).fit(X, y)
        np.testing.assert_allclose(model.coef_, [1.0, 0.0, 0.0], atol=1e-5)
        self.assertAlmostEqual(model.intercept_, 0.0, places=5)

    def test_large_c_moves_toward_signal(self):
        random = np.random.RandomState(1)
        X = random.normal(size=(500, 2))
        y = (X[:, 1] + 0.3 * random.normal(size=500) > 0).astype(int)
        model = AnchoredBinaryLogit(np.array([1.0, 0.0]), C=100.0).fit(X, y)
        self.assertGreater(model.coef_[1], abs(model.coef_[0]))

    def test_rejects_nonpositive_c(self):
        with self.assertRaises(ValueError):
            AnchoredBinaryLogit(np.zeros(2), C=0.0)


class ContinuationRatioTest(unittest.TestCase):
    def test_tiny_c_reproduces_fusion_head(self):
        for input_set in ORDINAL_INPUT_SETS:
            outputs = synthetic_outputs(seed=2, head=1.5, radiomics_head=1.0, dl_head=0.5)
            proba = fit_and_predict_ordinal(outputs, outputs, input_set, 1e-9)
            np.testing.assert_allclose(proba, outputs['head'], atol=1e-4, err_msg=input_set)

    def test_probabilities_are_valid_for_any_coefficients(self):
        outputs = synthetic_outputs(seed=3, head=1.0, radiomics_head=1.0, dl_head=1.0)
        proba = fit_and_predict_ordinal(outputs, outputs, 'all', 100.0)
        self.assertTrue(np.all(proba > 0))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)

    def test_second_step_ignores_normal_rows(self):
        outputs = synthetic_outputs(seed=4, head=1.0, radiomics_head=1.0, dl_head=1.0)
        steps = continuation_inputs(outputs, 'matched')
        first = HeadAnchoredContinuationRatio('matched', C=1.0).fit(steps, outputs['y'])

        shuffled = [step.copy() for step in steps]
        normal = outputs['y'] == 0
        shuffled[1][normal] = np.random.RandomState(5).normal(size=shuffled[1][normal].shape)
        second = HeadAnchoredContinuationRatio('matched', C=1.0).fit(shuffled, outputs['y'])
        np.testing.assert_allclose(second.steps_[1].coef_, first.steps_[1].coef_)

    def test_unknown_input_set_raises(self):
        with self.assertRaises(ValueError):
            continuation_inputs(synthetic_outputs(), 'external')


if __name__ == '__main__':
    unittest.main()
