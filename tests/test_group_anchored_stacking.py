"""group lasso stage 2 가 세기 1 에서 융합 헤드와 정확히 같고, 정보가 없는 헤드의 묶음을 정확히 0 으로 두는지 검증한다."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gated_models.group_anchored import (RAW_KEY, STACK_GROUPS, GroupAnchoredLogisticRegression, GroupStack,
                                         fit_and_predict_group, fit_group_stack, network_inputs, stack_groups)
from stats.metrics import CLASS_LABELS
from tests.test_gated_stacking import synthetic_outputs

N_CLASSES = len(CLASS_LABELS)


class GroupAnchoredLogisticRegressionTest(unittest.TestCase):
    def setUp(self):
        self.outputs = synthetic_outputs(seed=4, head=1.0, radiomics_head=2.0, dl_head=0.0)
        self.X = network_inputs(self.outputs)
        self.anchor = np.hstack([np.eye(N_CLASSES), np.zeros((N_CLASSES, 2 * N_CLASSES))])

    def fit(self, strength):
        return GroupAnchoredLogisticRegression(self.anchor, np.zeros(N_CLASSES), stack_groups(N_CLASSES),
                                               strength).fit(self.X, self.outputs['y'])

    def test_full_strength_is_exactly_the_anchor(self):
        model = self.fit(1.0)
        np.testing.assert_array_equal(model.coef_, self.anchor)
        np.testing.assert_array_equal(model.intercept_, np.zeros(N_CLASSES))
        np.testing.assert_allclose(model.predict_proba(self.X), self.outputs['head'], atol=1e-12)

    def test_uninformative_head_is_dropped_and_informative_head_kept(self):
        model = self.fit(0.3)
        norms = dict(zip(STACK_GROUPS, model.group_norms_))
        self.assertEqual(norms['dl_head'], 0.0)
        self.assertGreater(norms['radiomics_head'], 0.0)

    def test_solution_satisfies_group_lasso_optimality(self):
        model = self.fit(0.2)
        y = self.outputs['y']
        error = softmax(self.X @ model.coef_.T + model.intercept_, axis=1)
        error[np.arange(len(y)), y] -= 1.0
        gradient = error.T @ self.X
        deviation = model.coef_ - self.anchor
        for columns in stack_groups(N_CLASSES):
            limit = model.penalty_ * np.sqrt(deviation[:, columns].size)
            norm = np.linalg.norm(deviation[:, columns])
            if norm == 0.0:
                self.assertLessEqual(np.linalg.norm(gradient[:, columns]), limit * (1 + 1e-6))
            else:
                np.testing.assert_allclose(gradient[:, columns], -limit * deviation[:, columns] / norm,
                                           atol=1e-4 * limit)

    def test_weaker_penalty_moves_further_from_anchor(self):
        self.assertGreater(self.fit(0.05).group_norms_.sum(), self.fit(0.5).group_norms_.sum())

    def test_rejects_nonpositive_strength(self):
        with self.assertRaises(ValueError):
            GroupAnchoredLogisticRegression(self.anchor, np.zeros(N_CLASSES), stack_groups(N_CLASSES), 0.0)

    def test_rejects_groups_that_do_not_partition_the_columns(self):
        with self.assertRaises(ValueError):
            GroupAnchoredLogisticRegression(self.anchor, np.zeros(N_CLASSES), [np.arange(3), np.arange(2, 9)], 0.5)


class GroupStackTest(unittest.TestCase):
    def test_full_strength_reproduces_fusion_head(self):
        outputs = synthetic_outputs(seed=5, head=1.5, radiomics_head=1.0, dl_head=0.5)
        np.testing.assert_allclose(fit_and_predict_group(outputs, outputs, 1.0), outputs['head'], atol=1e-12)

    def test_target_labels_are_not_used(self):
        training = synthetic_outputs(seed=6, head=1.0, radiomics_head=2.0)
        target = synthetic_outputs(seed=7, head=1.0, radiomics_head=2.0)
        shuffled = {**target, 'y': target['y'][::-1].copy()}
        np.testing.assert_array_equal(fit_and_predict_group(training, target, 0.2),
                                      fit_and_predict_group(training, shuffled, 0.2))

    def test_fit_group_stack_names_every_group(self):
        outputs = synthetic_outputs(seed=8, head=1.0, radiomics_head=2.0)
        model = fit_group_stack(network_inputs(outputs), outputs['y'], 0.2)
        self.assertEqual(len(model.group_norms_), len(STACK_GROUPS))


def with_raw(outputs, seed, informative=2.0):
    """첫 칸만 등급을 따라가고 나머지 네 칸은 잡음인 원본 특징을 붙인다."""
    random = np.random.RandomState(seed)
    raw = random.normal(size=(len(outputs['y']), 5))
    raw[:, 0] += informative * outputs['y']
    return {**outputs, RAW_KEY: raw * 50.0 + 1000.0}


class RawFeatureStackTest(unittest.TestCase):
    def test_raw_features_are_one_group_each(self):
        groups = stack_groups(N_CLASSES, n_raw=2)
        self.assertEqual([columns.tolist() for columns in groups[len(STACK_GROUPS) - 1:]], [[9], [10]])

    def test_informative_raw_feature_is_kept_and_noise_dropped(self):
        outputs = with_raw(synthetic_outputs(seed=9, head=1.0), seed=10)
        stack = GroupStack(0.4).fit(outputs)
        raw_norms = stack.model.group_norms_[len(STACK_GROUPS) - 1:-1]
        self.assertGreater(raw_norms[0], 0.0)
        np.testing.assert_array_equal(raw_norms[1:], np.zeros(4))

    def test_full_strength_reproduces_fusion_head_with_raw_features(self):
        outputs = with_raw(synthetic_outputs(seed=11, head=1.5), seed=12)
        np.testing.assert_allclose(fit_and_predict_group(outputs, outputs, 1.0), outputs['head'], atol=1e-12)

    def test_raw_features_are_scaled_by_training_rows_only(self):
        training = with_raw(synthetic_outputs(seed=13, head=1.0), seed=14)
        target = with_raw(synthetic_outputs(seed=15, head=1.0), seed=16)
        stack = GroupStack(0.2).fit(training)
        first = {key: value[:10] for key, value in target.items()}
        np.testing.assert_allclose(stack.predict_proba(first), stack.predict_proba(target)[:10], atol=1e-12)

    def test_rejects_constant_raw_feature(self):
        outputs = with_raw(synthetic_outputs(seed=17, head=1.0), seed=18)
        outputs[RAW_KEY][:, 2] = 3.0
        with self.assertRaises(ValueError):
            GroupStack(0.2).fit(outputs)


if __name__ == '__main__':
    unittest.main()
