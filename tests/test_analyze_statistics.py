"""Δ 의 구간과 짝비교가 같은 재표본 위에서 나오고, 부분집합이 그 케이스만 쓰는지 가짜 확률로 검증한다."""

import unittest

import numpy as np

from analyze_statistics import analyze, paired_rows, parse_manifest
from stats.metrics import N_CLASSES
from stats.probability_loader import ProbabilityTable

N_PER_CLASS = 20
N_BOOTSTRAP = 100


def table(name, sharpness, seed):
    """정답 쪽 확률이 `sharpness` 만큼 높은 가짜 갈래. 0 이면 무작위다."""
    generator = np.random.default_rng(seed)
    y_true = np.repeat(np.arange(N_CLASSES), N_PER_CLASS)
    logits = generator.normal(size=(len(y_true), N_CLASSES))
    logits[np.arange(len(y_true)), y_true] += sharpness
    proba = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    case_ids = np.array([f'case_{index:03d}' for index in range(len(y_true))], dtype=object)
    return ProbabilityTable(name, case_ids, y_true, proba)


class PairedRowsTests(unittest.TestCase):
    def setUp(self):
        self.tables = [table('strong', 4.0, 0), table('weak', 0.0, 1)]

    def rows(self, pairs):
        return paired_rows(self.tables, pairs, n_bootstrap=N_BOOTSTRAP, random_state=42, confidence=0.95)

    def test_a_model_against_itself_has_no_difference(self):
        rows = self.rows([{'name': 'same', 'model': 'strong', 'reference': 'strong'}])
        self.assertEqual(rows['metric'].tolist(), ['accuracy', 'macro_f1', 'macro_auroc'])
        self.assertTrue((rows[['delta', 'ci_low', 'ci_high']] == 0).all().all())
        self.assertTrue((rows['p_value'] == 1.0).all())

    def test_the_difference_is_model_minus_reference_with_its_interval(self):
        rows = self.rows([{'name': 'gap', 'model': 'strong', 'reference': 'weak'}]).set_index('metric')
        auroc = rows.loc['macro_auroc']
        self.assertAlmostEqual(auroc['delta'], auroc['model_value'] - auroc['reference_value'])
        self.assertGreater(auroc['ci_low'], 0)
        self.assertLess(auroc['p_value'], 0.05)
        self.assertEqual(auroc['n_cases'], N_CLASSES * N_PER_CLASS)

    def test_a_subset_uses_only_its_cases(self):
        cases = self.tables[0].case_ids[::2]
        rows = self.rows([{'name': 'half', 'model': 'strong', 'reference': 'weak', 'cases': cases}])
        self.assertEqual(set(rows['n_cases']), {len(cases)})
        full = self.rows([{'name': 'full', 'model': 'strong', 'reference': 'weak'}])
        self.assertFalse(np.allclose(rows['delta'], full['delta']))

    def test_an_unknown_model_or_an_empty_subset_stops(self):
        for pair in ({'name': 'x', 'model': 'strong', 'reference': 'absent'},
                     {'name': 'x', 'model': 'strong', 'reference': 'weak', 'cases': ['other']}):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                self.rows([pair])


class ComparisonIntervalTests(unittest.TestCase):
    def test_the_delta_interval_matches_the_paired_difference_on_the_same_resamples(self):
        tables = [table('strong', 4.0, 0), table('weak', 0.0, 1)]
        manifest = parse_manifest({'proposed': 'strong', 'n_bootstrap': N_BOOTSTRAP,
                                   'sources': [{'name': name, 'layout': 'dl', 'path': 'unused'}
                                               for name in ('strong', 'weak')]})
        outputs = analyze(manifest, tables)
        comparison = outputs['auroc_comparison.csv'].set_index('model')
        paired = paired_rows(tables, [{'name': 'gap', 'model': 'strong', 'reference': 'weak'}],
                             n_bootstrap=N_BOOTSTRAP, random_state=42, confidence=0.95).set_index('metric')
        for column, paired_column in (('delta_macro_auroc', 'delta'), ('delta_ci_low', 'ci_low'),
                                      ('delta_ci_high', 'ci_high'), ('p_value', 'p_value')):
            self.assertAlmostEqual(comparison.at['weak', column], paired.at['macro_auroc', paired_column])
        self.assertTrue(np.isnan(comparison.at['strong', 'delta_ci_low']))
        overall = outputs['overall_metrics.csv'].set_index(['model', 'metric'])
        for role, name in (('model', 'strong'), ('reference', 'weak')):
            for bound in ('ci_low', 'ci_high'):
                self.assertAlmostEqual(paired.at['macro_auroc', f'{role}_{bound}'],
                                       overall.at[(name, 'macro_auroc'), bound])


if __name__ == '__main__':
    unittest.main()
