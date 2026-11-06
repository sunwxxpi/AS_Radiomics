"""가상 fold 검증 출력으로 dev GT out-of-fold Dice 집계를 검증한다."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data' / 'dataprep' / 'utils'))
from make_cohort_393 import VerificationError
from summarize_seg_oof import oof_dice, summarize


def cohort_row(case, severity, split, has_gt, fold):
    return {'patient_id': case, 'severity': severity, 'split': split, 'has_gt': has_gt, 'fold': fold,
            'new_img_file': f'{case}_0000.nii.gz', 'new_label_file': f'{case}.nii.gz'}


def write_mask(array, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(sitk.GetImageFromArray(array.astype(np.uint8)), str(path))


class OofDiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.cohort_dir, self.model_dir = root / 'gt', root / 'model'
        self.cohort = pd.DataFrame([cohort_row('a', 'severe', 'train', True, 1),
                                    cohort_row('b', 'normal', 'train', True, 2),
                                    cohort_row('n', 'nonsevere', 'train', False, 2),
                                    cohort_row('t', 'normal', 'val', True, pd.NA)])
        gt = np.zeros((1, 2, 2))
        gt[0, 0] = 1
        half = np.zeros((1, 2, 2))
        half[0, 0, 0] = 1
        write_mask(gt, self.cohort_dir / 'labelsTr' / 'a.nii.gz')
        write_mask(gt, self.cohort_dir / 'labelsTr' / 'b.nii.gz')
        write_mask(gt, self.model_dir / 'fold_0' / 'validation' / 'a.nii.gz')
        write_mask(half, self.model_dir / 'fold_1' / 'validation' / 'b.nii.gz')

    def tearDown(self):
        self.tmp.cleanup()

    def test_each_case_scored_by_its_held_out_fold(self):
        frame = oof_dice(self.cohort, self.cohort_dir, self.model_dir, n_folds=2)
        self.assertEqual(list(frame['patient_id']), ['a', 'b'])
        self.assertEqual(list(frame['fold']), [1, 2])
        np.testing.assert_allclose(frame['dice'], [1.0, 2 / 3])

    def test_validation_folder_must_hold_exactly_its_cases(self):
        write_mask(np.zeros((1, 2, 2)), self.model_dir / 'fold_0' / 'validation' / 'b.nii.gz')
        with self.assertRaises(VerificationError):
            oof_dice(self.cohort, self.cohort_dir, self.model_dir, n_folds=2)

    def test_summary_counts_failures(self):
        summary = summarize(pd.Series([0.0, 0.4, 0.8, 1.0]))
        self.assertEqual(summary['n'], 4)
        self.assertAlmostEqual(summary['mean'], 0.55)
        self.assertAlmostEqual(summary['median'], 0.6)
        self.assertEqual((summary['n_zero'], summary['n_below_half']), (1, 2))


if __name__ == '__main__':
    unittest.main()
