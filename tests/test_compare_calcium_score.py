"""calcium score 비교가 성별 기준을 바로 적용하고, 같은 환자 위에서 짝지어 견주는지 검증한다."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_calcium_score import (binary_auroc_rows, combination_rows, coverage_rows, indexed_cac, threshold_rows)


def synthetic(n=120, seed=0):
    random = np.random.RandomState(seed)
    y = np.repeat([1, 2], n // 2)
    sex = np.tile(['M', 'F'], n // 2)
    cac = np.clip(np.where(y == 2, 2500.0, 900.0) + random.normal(scale=900.0, size=n), 0.0, None)
    proba = np.zeros((n, 3))
    proba[:, 2] = 1 / (1 + np.exp(-(y - 1.5) * 4 - random.normal(scale=0.5, size=n)))
    proba[:, 1] = 1 - proba[:, 2]
    return pd.DataFrame({'y': y, 'sex': sex, 'cac': cac, 'p_normal': proba[:, 0], 'p_nonsevere': proba[:, 1],
                         'p_severe': proba[:, 2]})


class IndexedCacTest(unittest.TestCase):
    def test_divides_by_sex_threshold(self):
        np.testing.assert_allclose(indexed_cac(np.array([2000.0, 1200.0, 600.0]), np.array(['M', 'F', 'F'])),
                                   [1.0, 1.0, 0.5])

    def test_unknown_sex_raises(self):
        with self.assertRaises(ValueError):
            indexed_cac(np.array([1.0]), np.array(['M/F']))


class ThresholdTest(unittest.TestCase):
    def test_rule_uses_sex_specific_cutoff(self):
        frame = pd.DataFrame({'y': [2, 1, 2, 1], 'sex': ['M', 'M', 'F', 'F'], 'cac': [2000.0, 1999.0, 1200.0, 1199.0],
                              'p_normal': 0.0, 'p_nonsevere': [0.0, 1.0, 0.0, 1.0], 'p_severe': [1.0, 0.0, 1.0, 0.0]})
        rows = pd.DataFrame(threshold_rows(frame, 'test', n_bootstrap=50, random_state=0)).set_index('method')
        self.assertEqual(rows.loc['AV_CAC sex threshold', 'sensitivity'], 1.0)
        self.assertEqual(rows.loc['AV_CAC sex threshold', 'specificity'], 1.0)


class BinaryAurocTest(unittest.TestCase):
    def test_paired_delta_favors_better_score(self):
        rows = pd.DataFrame(binary_auroc_rows(synthetic(), 'test', n_bootstrap=200, random_state=0)).set_index('score')
        self.assertGreater(rows.loc['Proposed P(severe)', 'auroc'], rows.loc['AV_CAC sex-indexed', 'auroc'])
        self.assertGreater(rows.loc['AV_CAC sex-indexed', 'proposed_minus_score_ci_low'], 0)


class CombinationTest(unittest.TestCase):
    def test_adding_informative_proposed_beats_cac_alone(self):
        development, test = synthetic(seed=1), synthetic(seed=2)
        development['fold'] = np.tile([1, 2, 3, 4, 5], len(development) // 5)
        rows = pd.DataFrame(combination_rows(development, test, n_bootstrap=200, random_state=0))
        test_rows = rows[rows['split'] == 'test'].set_index('model')
        self.assertGreater(test_rows.loc['AV_CAC sex-indexed + Proposed', 'auroc'], test_rows.loc['AV_CAC sex-indexed', 'auroc'])
        lr = rows[rows['split'] == 'development'].set_index('model')
        self.assertLess(lr.loc['AV_CAC sex-indexed', 'lr_test_p'], 0.001)

    def test_development_rows_are_cross_fitted(self):
        development = synthetic(seed=3)
        development['fold'] = np.tile([1, 2, 3, 4, 5], len(development) // 5)
        rows = pd.DataFrame(combination_rows(development, synthetic(seed=4), n_bootstrap=50, random_state=0))
        self.assertEqual(set(rows['split']), {'development', 'test'})
        self.assertTrue((rows['n'] == len(development)).any())


class CoverageTest(unittest.TestCase):
    def test_counts_cac_by_class(self):
        frame = pd.DataFrame({'y': [0, 0, 1, 2], 'cac': [np.nan, 5.0, np.nan, 3000.0]})
        rows = pd.DataFrame(coverage_rows(frame, 'test')).set_index('class')
        self.assertEqual(rows.loc['normal', 'n_with_cac'], 1)
        self.assertEqual(rows.loc['nonsevere', 'n_with_cac'], 0)


if __name__ == '__main__':
    unittest.main()
