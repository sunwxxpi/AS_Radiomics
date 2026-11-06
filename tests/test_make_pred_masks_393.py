"""가상 코호트로 예측 마스크 393 의 모델 배정 · 빈 예측 채우기 · 수집을 검증한다."""

import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data' / 'dataprep' / 'utils'))
from make_cohort_393 import VerificationError
from make_pred_masks_393 import (collect, fill_voxel_count, inference_cases, model_folds, top_k_mask,
                                 verify_against_splits, verify_vs_validation)


def cohort_row(case, split, has_gt, fold):
    return {'patient_id': case, 'severity': 'severe', 'split': split, 'has_gt': has_gt, 'fold': fold,
            'new_img_file': f'{case}_0000.nii.gz', 'new_label_file': f'{case}.nii.gz'}


def write_image(array, path, spacing=(0.4, 0.4, 3.0)):
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(spacing)
    image.SetOrigin((1.0, 2.0, 3.0))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path))


def read_array(path):
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


class InferenceCasesTests(unittest.TestCase):
    def setUp(self):
        self.cohort = pd.DataFrame([cohort_row('a', 'train', True, 1), cohort_row('b', 'train', False, 3),
                                    cohort_row('c', 'train', True, 2), cohort_row('t', 'val', True, pd.NA)])

    def test_development_uses_own_fold_and_test_uses_ensemble(self):
        cases = inference_cases(self.cohort)
        self.assertEqual(list(cases['model']), ['fold_0', 'fold_2', 'fold_1', 'ensemble'])
        self.assertEqual(model_folds('fold_2'), [2])
        self.assertEqual(model_folds('ensemble'), [0, 1, 2, 3, 4])

    def test_development_without_fold_rejected(self):
        self.cohort.loc[1, 'fold'] = pd.NA
        with self.assertRaises(VerificationError):
            inference_cases(self.cohort)

    def test_test_with_fold_rejected(self):
        self.cohort.loc[3, 'fold'] = 4
        with self.assertRaises(VerificationError):
            inference_cases(self.cohort)

    def test_assignment_matches_splits(self):
        cases = inference_cases(self.cohort)
        splits = [{'train': ['c'], 'val': ['a']}, {'train': ['a'], 'val': ['c']}] + [{'train': ['a', 'c'], 'val': []}] * 3
        verify_against_splits(cases, splits)
        swapped = [{'train': ['a'], 'val': ['c']}, {'train': ['c'], 'val': ['a']}] + splits[2:]
        with self.assertRaises(VerificationError):
            verify_against_splits(cases, swapped)


class FillTests(unittest.TestCase):
    def test_fill_count_rounds_half_up(self):
        self.assertEqual(fill_voxel_count([0, 10]), 1)
        self.assertEqual(fill_voxel_count(range(1, 101)), 6)

    def test_top_k_takes_highest_and_breaks_ties_by_order(self):
        probability = np.array([[0.1, 0.4, 0.3], [0.4, 0.05, 0.2]], dtype=np.float32)
        np.testing.assert_array_equal(top_k_mask(probability, 3), [[0, 1, 1], [1, 0, 0]])
        np.testing.assert_array_equal(top_k_mask(probability, 1), [[0, 1, 0], [0, 0, 0]])


class CollectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.cohort_dir, self.work, self.pred = root / 'gt', root / 'pred' / '_work', root / 'pred'
        self.model_dir = root / 'model'
        cohort = pd.DataFrame([cohort_row('a', 'train', True, 1), cohort_row('b', 'train', False, 1),
                               cohort_row('t', 'val', True, pd.NA)])
        self.cohort_dir.mkdir()
        cohort.to_csv(self.cohort_dir / 'cohort.csv', index=False)
        self.cases = inference_cases(cohort)
        shape = (2, 3, 4)
        self.masks = {'a': np.zeros(shape, np.uint8), 'b': np.zeros(shape, np.uint8), 't': np.zeros(shape, np.uint8)}
        self.masks['a'][0, 0, :2] = 1
        self.masks['t'][1, 2, 3] = 1
        self.probability_b = np.linspace(0, 0.4, num=24, dtype=np.float32).reshape(shape)
        for row in self.cases.itertuples():
            images = 'imagesTr' if row.split == 'train' else 'imagesVal'
            write_image(np.full(shape, 100, np.int16), self.cohort_dir / images / row.new_img_file)
            output = self.work / row.model / 'output' / row.new_label_file.removesuffix('.nii.gz')
            write_image(self.masks[row.patient_id], f'{output}.nii.gz')
            foreground = self.probability_b if row.patient_id == 'b' else self.masks[row.patient_id].astype(np.float32)
            np.savez_compressed(f'{output}.npz', probabilities=np.stack([1 - foreground, foreground]))
        write_image(self.masks['a'], self.model_dir / 'fold_0' / 'validation' / 'a.nii.gz')

    def tearDown(self):
        self.tmp.cleanup()

    def test_empty_prediction_filled_with_top_k_of_same_model(self):
        sources = collect(self.cases, self.cohort_dir, self.work, self.pred, k=2)
        self.assertEqual(list(sources['source']), ['argmax', 'top_k', 'argmax'])
        self.assertEqual(list(sources['model']), ['fold_0', 'fold_0', 'ensemble'])
        self.assertEqual(list(sources['n_voxel']), [2, 2, 1])
        filled = read_array(self.pred / 'labelsTr' / 'b.nii.gz')
        self.assertEqual(sorted(zip(*np.nonzero(filled))), [(1, 2, 2), (1, 2, 3)])
        np.testing.assert_array_equal(read_array(self.pred / 'labelsVal' / 't.nii.gz'), self.masks['t'])
        written = sitk.ReadImage(str(self.pred / 'labelsTr' / 'b.nii.gz'))
        predicted = sitk.ReadImage(str(self.work / 'fold_0' / 'output' / 'b.nii.gz'))
        self.assertEqual((written.GetSpacing(), written.GetOrigin()), (predicted.GetSpacing(), predicted.GetOrigin()))
        self.assertTrue(os.path.samefile(self.pred / 'imagesVal' / 't_0000.nii.gz', self.cohort_dir / 'imagesVal' / 't_0000.nii.gz'))
        self.assertEqual((self.pred / 'cohort.csv').read_bytes(), (self.cohort_dir / 'cohort.csv').read_bytes())

    def test_stale_label_rejected(self):
        collect(self.cases, self.cohort_dir, self.work, self.pred, k=2)
        write_image(self.masks['a'], self.pred / 'labelsTr' / 'old.nii.gz')
        with self.assertRaises(VerificationError):
            collect(self.cases, self.cohort_dir, self.work, self.pred, k=2)

    def test_reinference_compared_with_validation_output(self):
        self.assertEqual(verify_vs_validation(self.cases, self.work, self.model_dir), (1.0, 0))
        write_image(np.zeros((2, 3, 4), np.uint8), self.model_dir / 'fold_0' / 'validation' / 'a.nii.gz')
        with self.assertRaises(VerificationError):
            verify_vs_validation(self.cases, self.work, self.model_dir)


if __name__ == '__main__':
    unittest.main()
