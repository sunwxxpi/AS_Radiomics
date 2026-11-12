"""갈래가 분류기 하나로 고정되고, `run_branch.py` 가 다시 고르지 않고 그 하나만 fit 하는지 합성 특징으로 검증한다."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Config
import run_branch
from trainer.branches import DL_COLUMN_PREFIX, branch_names, classifier_label, get_branch

CONFIG_FIELDS = ('CLASSIFICATION_MODE', 'FEATURE_SELECTION_METHOD', 'ENABLE_DL_EMBEDDING', 'USE_GATED_FUSION',
                 'USE_ENSEMBLE', 'CLASSIFICATION_MODELS', 'LR_C', 'LR_CLASS_WEIGHT', 'MLP_ALPHA')
CLASSES = ('normal', 'nonsevere', 'severe')
CLASSIFIER_FIELDS = ('classifiers', 'lr_c', 'lr_class_weight', 'mlp_alpha')


def keep_config(test):
    saved = {name: getattr(Config, name) for name in CONFIG_FIELDS}
    test.addCleanup(lambda: [setattr(Config, name, value) for name, value in saved.items()])


def write_inputs(directory, n_development=60, n_test=15, seed=0):
    """특징 CSV · fold 배정 · DL development 확률 · DL test 확률을 만들어 경로를 돌려준다."""
    rng = np.random.default_rng(seed)
    n_rows = n_development + n_test
    labels = np.arange(n_rows) % 3
    radiomics = rng.normal(size=(n_rows, Config.RADIOMICS_FEATURE_COUNT))
    radiomics[:, 0] += labels
    embedding = rng.normal(size=(n_rows, Config.DL_EMBEDDING_DIM))
    case_ids = [f'C{index:03d}' for index in range(n_rows)]

    frame = pd.DataFrame(radiomics, columns=[f'original_feature_{index:03d}'
                                             for index in range(Config.RADIOMICS_FEATURE_COUNT)])
    frame = frame.join(pd.DataFrame(embedding, columns=[f'{DL_COLUMN_PREFIX}{index + 1}'
                                                        for index in range(Config.DL_EMBEDDING_DIM)]))
    frame.insert(0, 'case_id', case_ids)
    frame.insert(1, 'severity', [CLASSES[label] for label in labels])
    frame.insert(2, 'data_source', ['train'] * n_development + ['val'] * n_test)
    paths = {'features': os.path.join(directory, 'features.csv'),
             'fold_assignment': os.path.join(directory, 'cls_fold_assignment.csv'),
             'dl_development': os.path.join(directory, 'development.csv'),
             'dl_test': os.path.join(directory, 'refit.csv')}
    frame.to_csv(paths['features'], index=False)

    folds = {case_id: index % 5 + 1 for index, case_id in enumerate(case_ids[:n_development])}
    pd.DataFrame({'case_id': list(folds), 'fold': list(folds.values())}).to_csv(paths['fold_assignment'], index=False)

    proba = rng.dirichlet(np.ones(3), size=n_rows)
    probs = pd.DataFrame({'case_id': case_ids, 'true_label_str': [CLASSES[label] for label in labels],
                          **{f'proba_{label}': proba[:, index] for index, label in enumerate(CLASSES)}})
    probs['pred_label_str'] = [CLASSES[index] for index in proba.argmax(axis=1)]
    probs.iloc[:n_development].to_csv(paths['dl_development'], index=False)
    probs.iloc[n_development:].to_csv(paths['dl_test'], index=False)
    return paths


class BranchDefinitionTests(unittest.TestCase):
    def test_every_branch_fixes_one_classifier(self):
        for name in branch_names():
            self.assertEqual(len(get_branch(name).classifiers), 1, name)

    def test_ensemble_uses_radiomics_classifier(self):
        radiomics, ensemble = get_branch('radiomics'), get_branch('ensemble')
        for field in CLASSIFIER_FIELDS:
            self.assertEqual(getattr(ensemble, field), getattr(radiomics, field), field)


class RunBranchTests(unittest.TestCase):
    def setUp(self):
        keep_config(self)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = tmp.name
        self.paths = write_inputs(tmp.name)

    def run_branch(self, branch):
        output_dir = os.path.join(self.directory, branch)
        argv = ['run_branch.py', '--branch', branch, '--features', self.paths['features'], '--output-dir', output_dir,
                '--fold-assignment', self.paths['fold_assignment'], '--dl-probs', self.paths['dl_test'],
                '--dl-development-probs', self.paths['dl_development']]
        with mock.patch.object(sys, 'argv', argv), mock.patch('builtins.print'):
            run_branch.main()
        return output_dir

    def check_fits_only_the_fixed_classifier(self, branch):
        output_dir = self.run_branch(branch)
        spec = get_branch(branch)
        summary = pd.read_csv(os.path.join(output_dir, 'model_validation_summary.csv'))
        self.assertEqual(summary.iloc[:, 0].tolist(), list(spec.classifiers))
        self.assertFalse(os.path.exists(os.path.join(output_dir, 'classifier_selection.csv')))
        settings = pd.read_csv(os.path.join(output_dir, 'run_settings.csv'))
        self.assertEqual(settings['classifier'].item(), classifier_label(spec))
        return output_dir

    def test_radiomics_fits_only_the_fixed_classifier(self):
        self.check_fits_only_the_fixed_classifier('radiomics')

    def test_concat_fits_only_the_fixed_classifier(self):
        self.check_fits_only_the_fixed_classifier('concat')

    def test_ensemble_averages_the_two_arms_equally(self):
        output_dir = self.check_fits_only_the_fixed_classifier('ensemble')
        weight = pd.read_csv(os.path.join(output_dir, 'ensemble_weight.csv'))
        self.assertEqual(weight['radiomics_weight'].item(), 0.5)
        self.assertEqual(weight['dl_weight'].item(), 0.5)
        self.assertTrue(os.path.exists(os.path.join(output_dir, 'ensemble', 'ensemble_results_fold_ensemble.csv')))


if __name__ == '__main__':
    unittest.main()
