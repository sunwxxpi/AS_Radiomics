"""test 분할 성능 집계가 새 데이터셋의 표에서 케이스를 읽고, 앙상블이 아닌 test 마스크에서 멈추는지 검증한다."""

import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'data' / 'dataprep' / 'utils'))
import eval_test_segmentation as segmentation
import plot_test_segmentation_examples as examples

SEVERITIES = ('normal', 'nonsevere', 'severe')


def write_mask(path, voxels):
    mask = np.zeros((4, 4, 2), dtype=np.uint8)
    mask.flat[:voxels] = 1
    nib.save(nib.Nifti1Image(mask, np.eye(4)), path)


def write_datasets(root, model='ensemble'):
    """세 클래스 한 건씩의 test 와 development 한 건. 예측은 GT 4복셀 중 앞 2복셀만 맞힌다."""
    pred_dir, gt_dir = os.path.join(root, 'pred'), os.path.join(root, 'gt')
    rows = [{'patient_id': f'TEST{index:04d}', 'severity': severity, 'split': 'val', 'has_gt': True,
             'new_label_file': f'TEST{index:04d}_{index:04d}.nii.gz'} for index, severity in enumerate(SEVERITIES)]
    rows.append({'patient_id': 'DEVE0001', 'severity': 'normal', 'split': 'train', 'has_gt': True,
                 'new_label_file': 'DEVE0001_0009.nii.gz'})
    cohort = pd.DataFrame(rows)
    for directory, voxels in ((pred_dir, 2), (gt_dir, 4)):
        os.makedirs(os.path.join(directory, 'labelsVal'))
        for name in cohort.loc[cohort['split'] == 'val', 'new_label_file']:
            write_mask(os.path.join(directory, 'labelsVal', name), voxels)
    cohort.to_csv(os.path.join(pred_dir, 'cohort.csv'), index=False)
    source = cohort[['patient_id', 'split', 'has_gt']].copy()
    source['model'] = [model, 'ensemble', 'ensemble', 'fold_0']
    source['source'] = 'argmax'
    source.to_csv(os.path.join(pred_dir, 'mask_source.csv'), index=False)
    return pred_dir, gt_dir


class CollectTests(unittest.TestCase):
    def test_test_cases_are_scored_against_the_reference_masks(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.object(segmentation, 'TEST_CASES', 3):
            frame = segmentation.collect(*write_datasets(root))
        self.assertEqual(sorted(frame['severity']), sorted(SEVERITIES))
        self.assertTrue(np.allclose(frame['dsc'], 2 * 2 / 6))
        self.assertTrue(np.allclose(frame['iou'], 0.5))
        self.assertNotIn('DEVE0001', set(frame['patient_id']))

    def test_a_test_mask_from_a_single_fold_model_stops(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.object(segmentation, 'TEST_CASES', 3):
            with self.assertRaises(segmentation.VerificationError):
                segmentation.collect(*write_datasets(root, model='fold_0'))

    def test_the_printed_report_carries_no_patient_identifier(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.object(segmentation, 'TEST_CASES', 3):
            frame = segmentation.collect(*write_datasets(root))
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            segmentation.print_table(segmentation.summary_frame(frame))
            segmentation.print_diagnostics(frame)
            segmentation.print_figure_candidates(frame, 5)
        self.assertNotIn('TEST', printed.getvalue())


class DefaultCasesTests(unittest.TestCase):
    def test_the_case_nearest_its_class_median_is_chosen(self):
        performance = pd.DataFrame({'patient_id': ['a', 'b', 'c', 'd', 'e', 'f', 'g'],
                                    'severity': ['normal'] * 3 + ['nonsevere'] * 3 + ['severe'],
                                    'dsc': [0.1, 0.5, 0.9, 0.2, 0.8, 0.7, 0.6]})
        self.assertEqual(examples.default_cases(performance), {'normal': 'b', 'nonsevere': 'f', 'severe': 'g'})


if __name__ == '__main__':
    unittest.main()
