"""분류기 탐색이 정한 격자를 정한 순서로 돌고, 후보마다 같은 fold 로 잰 뒤 평균이 가장 높은 후보를 고르는지 검증한다."""

import itertools
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Config
import search_classifiers
from search_classifiers import SEARCH_SPACE, candidates, search_branch, selection_row
from trainer.branches import apply_branch_settings, classifier_label
from trainer.model_factory import ModelFactory

CONFIG_FIELDS = ('CLASSIFICATION_MODE', 'FEATURE_SELECTION_METHOD', 'ENABLE_DL_EMBEDDING', 'USE_GATED_FUSION',
                 'USE_ENSEMBLE', 'CLASSIFICATION_MODELS', 'LR_C', 'LR_CLASS_WEIGHT', 'MLP_ALPHA', 'MLP_MAX_ITER')


def keep_config(test):
    saved = {name: getattr(Config, name) for name in CONFIG_FIELDS}
    test.addCleanup(lambda: [setattr(Config, name, value) for name, value in saved.items()])


def synthetic_development(n_rows=60, n_features=107, seed=0):
    """클래스가 첫 특징에 실린 development 프레임과 fold 배정. fold 마다 세 클래스가 다 들어간다."""
    rng = np.random.default_rng(seed)
    labels = np.arange(n_rows) % 3
    values = rng.normal(size=(n_rows, n_features))
    values[:, 0] += labels
    frame = pd.DataFrame(values, columns=[f'feature_{index:03d}' for index in range(n_features)])
    case_ids = [f'C{index:03d}' for index in range(n_rows)]
    frame.insert(0, 'case_id', case_ids)
    frame.insert(1, 'severity', [('normal', 'nonsevere', 'severe')[label] for label in labels])
    frame.insert(2, 'data_source', 'train')
    return frame, {case_id: index % 5 + 1 for index, case_id in enumerate(case_ids)}


class CandidatesTests(unittest.TestCase):
    def setUp(self):
        keep_config(self)

    def test_each_branch_has_eighteen_distinct_candidates(self):
        for branch in ('radiomics', 'concat'):
            labels = [classifier_label(spec) for spec in candidates(branch)]
            self.assertEqual(len(labels), 18, branch)
            self.assertEqual(len(set(labels)), 18, branch)

    def test_grid_covers_search_space(self):
        for branch in ('radiomics', 'concat'):
            specs = candidates(branch)
            space = SEARCH_SPACE[branch]
            lr = {(spec.lr_c, spec.lr_class_weight) for spec in specs if spec.classifiers == ('LR',)}
            mlp = {(spec.classifiers[0], spec.mlp_alpha) for spec in specs if spec.classifiers != ('LR',)}
            self.assertEqual(lr, set(itertools.product(space['lr_c'], space['lr_class_weight'])), branch)
            self.assertEqual(mlp, set(itertools.product(('MLP1', 'MLP2'), space['mlp_alpha'])), branch)

    def test_previous_values_come_first(self):
        first = candidates('radiomics')[0]
        self.assertEqual((first.classifiers, first.lr_c, first.lr_class_weight), (('LR',), 1.0, None))
        first = candidates('concat')[0]
        self.assertEqual((first.classifiers, first.lr_c, first.lr_class_weight), (('LR',), 1e-4, 'balanced'))
        mlp = [spec for spec in candidates('radiomics') if spec.classifiers == ('MLP1',)]
        self.assertEqual(mlp[0].mlp_alpha, 1.0)

    def test_candidates_keep_branch_inputs(self):
        for branch, use_dl in (('radiomics', False), ('concat', True)):
            for spec in candidates(branch):
                self.assertEqual(spec.name, branch)
                self.assertEqual(spec.use_dl_embedding, use_dl)
                self.assertEqual(spec.feature_selection, 'none')

    def test_factory_builds_each_candidate_with_its_hyperparameters(self):
        for spec in candidates('concat'):
            apply_branch_settings(spec, 'multi')
            name = spec.classifiers[0]
            model = ModelFactory(Config).create_models([name])[name]
            if name == 'LR':
                self.assertEqual((model.C, model.class_weight), (spec.lr_c, spec.lr_class_weight))
            else:
                self.assertEqual(model.alpha, spec.mlp_alpha)

    def test_label_names_only_the_parameters_the_classifier_takes(self):
        specs = candidates('concat')
        self.assertEqual(classifier_label(specs[0]), 'LR (C=0.0001, class_weight=balanced)')
        mlp2 = [spec for spec in specs if spec.classifiers == ('MLP2',)]
        self.assertEqual(classifier_label(mlp2[1]), 'MLP2 (alpha=0.1)')


class SearchBranchTests(unittest.TestCase):
    def setUp(self):
        keep_config(self)
        self.frame, self.fold_of_case = synthetic_development()
        specs = candidates('radiomics')
        self.specs = [specs[0], specs[3], specs[12]]

    def search(self, specs=None, frame_of_fold=None):
        return search_branch(specs or self.specs, self.frame, self.fold_of_case, 'multi', frame_of_fold)

    def test_records_every_candidate_on_every_fold(self):
        fold_rows, summary = self.search()
        labels = [classifier_label(spec) for spec in self.specs]
        self.assertEqual(len(fold_rows), len(labels) * 5)
        self.assertEqual(sorted(set(fold_rows['fold'])), [1, 2, 3, 4, 5])
        self.assertEqual(summary['model'].tolist(), labels)

    def test_selects_first_candidate_with_highest_mean(self):
        _, summary = self.search()
        self.assertEqual(int(summary['selected'].sum()), 1)
        best = summary['macro_auroc_mean'].max()
        expected = summary.loc[summary['macro_auroc_mean'] == best, 'model'].iloc[0]
        self.assertEqual(summary.loc[summary['selected'], 'model'].item(), expected)

    def test_each_candidate_reads_the_fold_frame(self):
        calls = []

        def frame_of_fold(fold):
            calls.append(fold)
            return self.frame

        self.search(frame_of_fold=frame_of_fold)
        self.assertEqual(calls, [1, 2, 3, 4, 5] * len(self.specs))

    def test_counts_unconverged_fits(self):
        Config.MLP_MAX_ITER = 1
        _, summary = self.search()
        warned = dict(zip(summary['model'], summary['convergence_warnings']))
        self.assertEqual(warned[classifier_label(self.specs[2])], 5)


class SelectionRowTests(unittest.TestCase):
    def test_gap_is_best_minus_candidate_mean(self):
        summary = pd.DataFrame({'model': ['a', 'b', 'c'], 'macro_auroc_mean': [0.8, 0.9, 0.7],
                                'macro_auroc_sd': [0.01, 0.02, 0.03], 'selected': [False, True, False]})
        row = selection_row('Radiomics-only', summary)
        self.assertEqual(row['selected'], 'b')
        self.assertEqual(row['n_candidates'], 3)
        self.assertAlmostEqual(row['best_minus_mean'], 0.1)
        self.assertAlmostEqual(row['range'], 0.2)


if __name__ == '__main__':
    unittest.main()
