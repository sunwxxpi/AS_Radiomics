"""최종 gated 집계와 엄격한 C1/C2 판정을 CPU 에서 검증한다."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

import collect_results
from collect_results import (SourceLog, collect_development, collect_test, criteria_margins,
                             replace_stage2_models, validate_development)
from stats.metrics import CLASS_LABELS


MODELS = ['Radiomics-only', 'Deep-learning-only', 'Ensemble', 'Concatenation fusion',
          'Gated fusion-MLP', 'Proposed (two-stage gated)']
METRICS = ['accuracy', 'macro_f1', 'macro_auroc']


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.folds = pd.DataFrame([
            {'model': name, 'fold': fold, 'n': 10, **{metric: 0.6 + i / 100 for metric in METRICS}}
            for i, name in enumerate(MODELS) for fold in range(1, 6)])
        grouped = self.folds.groupby('model', sort=False)[METRICS]
        self.summary = grouped.mean().add_suffix('_mean').join(grouped.std().add_suffix('_sd')).reset_index()
        self.grid = self.summary.iloc[-1:].assign(model='candidate')
        self.grid_folds = self.folds[self.folds.model == MODELS[-1]].assign(model='candidate')

    def test_replacement_keeps_other_models(self):
        summary, folds = replace_stage2_models(self.summary, self.folds, self.grid, self.grid_folds,
                                               {MODELS[-2]: 'candidate'})
        validate_development(summary, folds, set(MODELS))
        assert_frame_equal(summary.iloc[-2:-1].reset_index(drop=True),
                           self.grid.assign(model=MODELS[-2]).reset_index(drop=True))
        assert_frame_equal(summary[summary.model != MODELS[-2]], self.summary[self.summary.model != MODELS[-2]])

    def test_rejects_bad_replacement(self):
        for broken in (self.grid_folds.iloc[:-1], pd.concat([self.grid_folds, self.grid_folds.iloc[:1]]),
                       self.grid_folds.assign(n=11)):
            with self.subTest(), self.assertRaises(ValueError):
                replace_stage2_models(self.summary, self.folds, self.grid, broken, {MODELS[-2]: 'candidate'})
        for grid in (self.grid.iloc[:0], pd.concat([self.grid, self.grid])):
            with self.subTest(), self.assertRaises(ValueError):
                replace_stage2_models(self.summary, self.folds, grid, self.grid_folds,
                                      {MODELS[-2]: 'candidate'})

    def test_rejects_incomplete_or_inconsistent_metrics(self):
        for broken in (self.folds.iloc[:-1], pd.concat([self.folds, self.folds.iloc[:1]]),
                       self.folds.assign(accuracy=np.nan), self.folds.assign(accuracy=np.inf),
                       self.folds.assign(accuracy=0.8)):
            with self.subTest(), self.assertRaises(ValueError):
                validate_development(self.summary, broken, set(MODELS))

    def test_criteria_strict_ties_and_missing_values(self):
        self.assertTrue(criteria_margins(self.summary, MODELS[-1]).passed.all())
        tied = self.summary.copy()
        tied.loc[tied.model == MODELS[-1], 'accuracy_mean'] = 0.64
        self.assertFalse(criteria_margins(tied, MODELS[-1]).iloc[0].passed)
        tied.loc[tied.model == MODELS[2], 'macro_auroc_mean'] = 0.61
        self.assertFalse(criteria_margins(tied, MODELS[-1]).iloc[-1].passed)
        with self.assertRaises(ValueError):
            criteria_margins(tied.assign(macro_f1_mean=np.nan), MODELS[-1])


class DevelopmentWithoutGridTests(unittest.TestCase):
    setUp = CollectionTests.setUp

    def test_the_evaluation_tables_alone_are_collected_with_the_criteria(self):
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            evaluation, output = Path(root) / 'evaluation', Path(root) / 'out'
            evaluation.mkdir()
            self.summary.to_csv(evaluation / 'summary.csv', index=False)
            self.folds.to_csv(evaluation / 'fold_metrics.csv', index=False)
            extra = Path(root) / 'gate_ablation.csv'
            pd.DataFrame({'stage': ['stage 1'], 'macro_auroc_delta_mean': [0.01]}).to_csv(extra, index=False)
            log = SourceLog()
            collect_development({'evaluation': str(evaluation), 'proposed_model': MODELS[-1],
                                 'tables': {'gate_ablation': str(extra)}}, set(MODELS), str(output), log)
            assert_frame_equal(pd.read_csv(output / 'metrics.csv'), self.summary)
            self.assertEqual(len(pd.read_csv(output / 'criteria.csv')), 4)
            assert_frame_equal(pd.read_csv(output / 'gate_ablation.csv'), pd.read_csv(extra))
            self.assertFalse((output / 'stage2_grid.csv').exists())
            self.assertIn(str(extra), [row['path'] for row in log.rows])


class TestPairsTests(unittest.TestCase):
    def write_source(self, root, name, sharpness, seed):
        generator = np.random.default_rng(seed)
        labels = np.repeat(np.arange(len(CLASS_LABELS)), 8)
        logits = generator.normal(size=(len(labels), len(CLASS_LABELS)))
        logits[np.arange(len(labels)), labels] += sharpness
        proba = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        frame = pd.DataFrame({'case_id': [f'CASE{index:04d}_{index:04d}' for index in range(len(labels))],
                              'true_label_str': [CLASS_LABELS[label] for label in labels],
                              **{f'proba_{label}': proba[:, index] for index, label in enumerate(CLASS_LABELS)}})
        path = Path(root) / f'{name}.csv'
        frame.to_csv(path, index=False)
        return {'name': name, 'layout': 'dl', 'path': str(path)}, frame['case_id']

    def manifest(self, root, kept):
        proposed, case_ids = self.write_source(root, 'proposed', 3.0, 0)
        other, _ = self.write_source(root, 'other', 1.0, 1)
        arm, _ = self.write_source(root, 'arm', 3.0, 2)
        window = Path(root) / 'crop_window.csv'
        pd.DataFrame({'new_label_file': case_ids + '.nii.gz', 'fully_contained': kept}).to_csv(window, index=False)
        return {'proposed': 'proposed', 'n_bootstrap': 50, 'sources': [proposed, other, {**arm, 'comparison': False}],
                'subsets': {'inside': {'path': str(window), 'case_column': 'new_label_file',
                                       'keep_column': 'fully_contained'}},
                'pairs': [{'name': 'arm', 'model': 'proposed', 'reference': 'arm'},
                          {'name': 'arm inside', 'model': 'proposed', 'reference': 'arm', 'subset': 'inside'}]}

    def test_pairs_are_written_for_all_cases_and_for_a_subset(self):
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            kept = np.tile([True, True, True, False], 6)
            collect_test(self.manifest(root, kept), str(Path(root) / 'out'), SourceLog())
            paired = pd.read_csv(Path(root) / 'out' / 'stats' / 'paired_differences.csv')
            self.assertEqual(paired.groupby('pair', sort=False)['n_cases'].first().to_dict(),
                             {'arm': 24, 'arm inside': 18})
            comparison = pd.read_csv(Path(root) / 'out' / 'stats' / 'auroc_comparison.csv')
            self.assertEqual(comparison['model'].tolist(), ['proposed', 'other'])

    def test_a_subset_file_that_misses_a_test_case_stops(self):
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            manifest = self.manifest(root, np.ones(24, dtype=bool))
            window = manifest['subsets']['inside']['path']
            pd.read_csv(window).iloc[1:].to_csv(window, index=False)
            with self.assertRaises(ValueError):
                collect_test(manifest, str(Path(root) / 'out'), SourceLog())


    def run_main(self, root, *arguments):
        manifest_path = Path(root) / 'manifest.json'
        manifest = self.manifest(root, np.ones(24, dtype=bool))
        manifest_path.write_text(json.dumps({'first': {'test': manifest}, 'second': {'test': manifest}}))
        argv = ['collect_results.py', '--manifest', str(manifest_path), '--output-root', str(Path(root) / 'out'),
                *arguments]
        with mock.patch('sys.argv', argv), contextlib.redirect_stdout(io.StringIO()):
            collect_results.main()
        return sorted(path.name for path in (Path(root) / 'out').iterdir())

    def test_one_named_experiment_is_collected_alone(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(self.run_main(root, '--experiment', 'second'), ['second'])
            with self.assertRaises(ValueError):
                self.run_main(root, '--experiment', 'absent')


class CanonicalRunTests(unittest.TestCase):
    @unittest.skipUnless(Path('results/manifest.json').exists(), '로컬 정본 결과가 필요하다')
    def test_canonical_sources_and_unchanged_four_models(self):
        with open('results/manifest.json', encoding='utf-8') as handle:
            spec = json.load(handle)['Dataset004_mix_KUDH0467rm_cropped_refit']
        development = spec['development']
        evaluation, grid_dir = Path(development['evaluation']), Path(development['stage2_grid'])
        if not (evaluation / 'summary.csv').exists():
            self.skipTest('로컬 정본 실행 파일이 필요하다')
        original = pd.read_csv(evaluation / 'summary.csv')
        original_folds = pd.read_csv(evaluation / 'fold_metrics.csv')
        grid = pd.read_csv(grid_dir / 'stage2_summary.csv')
        grid_folds = pd.read_csv(grid_dir / 'stage2_fold_metrics.csv')
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            log = SourceLog()
            collect_development(development, set(MODELS), directory, log)
            summary = pd.read_csv(Path(directory) / 'metrics.csv').set_index('model')
            folds = pd.read_csv(Path(directory) / 'fold_metrics.csv')
            for name in MODELS[:4]:
                assert_frame_equal(summary.loc[[name]], original.set_index('model').loc[[name]])
                assert_frame_equal(folds[folds.model == name].reset_index(drop=True),
                                   original_folds[original_folds.model == name].reset_index(drop=True))
            for name, source in development['stage2_models'].items():
                assert_frame_equal(summary.loc[[name]].reset_index(),
                                   grid[grid.model == source].assign(model=name).reset_index(drop=True))
                assert_frame_equal(folds[folds.model == name].reset_index(drop=True),
                                   grid_folds[grid_folds.model == source].assign(model=name).reset_index(drop=True))
            assert_frame_equal(pd.read_csv(Path(directory) / 'legacy_metrics.csv'), original)
            assert_frame_equal(pd.read_csv(Path(directory) / 'legacy_fold_metrics.csv'), original_folds)
            criteria = pd.read_csv(Path(directory) / 'criteria.csv')
            self.assertEqual(criteria.passed.tolist(), [False, False, True, True])
            self.assertAlmostEqual(summary.loc[MODELS[-1], 'accuracy_mean'], 0.7483173076923076)
            self.assertAlmostEqual(summary.loc[MODELS[-1], 'macro_f1_mean'], 0.7249676215178636)
            self.assertAlmostEqual(summary.loc[MODELS[-1], 'macro_auroc_mean'], 0.8811608007780103)
            self.assertAlmostEqual(summary.loc[MODELS[-2], 'macro_auroc_mean'], 0.8784898143806326)
            self.assertTrue(any(row['path'].endswith('stage2_fold_metrics.csv') for row in log.rows))


if __name__ == '__main__':
    unittest.main()
