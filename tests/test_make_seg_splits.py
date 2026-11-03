"""가상 코호트로 nnU-Net splits_final.json 이 cohort.csv 의 fold 를 그대로 옮기는지 검증한다."""

from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data' / 'dataprep' / 'utils'))
from make_seg_splits import VerificationError, splits_from_cohort, verify_splits


def cohort_row(case, severity, split, has_gt, fold):
    return {'patient_id': case, 'severity': severity, 'split': split, 'has_gt': has_gt, 'fold': fold,
            'new_img_file': f'{case}_0000.nii.gz', 'new_label_file': f'{case}.nii.gz'}


class SplitsFromCohortTests(unittest.TestCase):
    def setUp(self):
        rows = [cohort_row(f'g{fold}{i}', 'severe', 'train', True, fold) for fold in range(1, 4) for i in range(fold)]
        rows += [cohort_row('n1', 'nonsevere', 'train', False, 1),
                 cohort_row('t1', 'normal', 'val', True, pd.NA)]
        self.cohort = pd.DataFrame(rows)
        self.identifiers = sorted(f'g{fold}{i}' for fold in range(1, 4) for i in range(fold))

    def test_nnunet_fold_i_is_cohort_fold_i_plus_1(self):
        splits = splits_from_cohort(self.identifiers, self.cohort, n_folds=3)
        self.assertEqual([s['val'] for s in splits], [['g10'], ['g20', 'g21'], ['g30', 'g31', 'g32']])
        self.assertEqual(splits[0]['train'], ['g20', 'g21', 'g30', 'g31', 'g32'])
        verify_splits(splits, self.identifiers, 3)

    def test_identifiers_must_match_development_gt(self):
        with self.assertRaises(VerificationError):
            splits_from_cohort(self.identifiers + ['t1'], self.cohort, n_folds=3)
        with self.assertRaises(VerificationError):
            splits_from_cohort(self.identifiers[1:], self.cohort, n_folds=3)

    def test_case_validated_twice_rejected(self):
        splits = splits_from_cohort(self.identifiers, self.cohort, n_folds=3)
        splits[1]['val'].append('g10')
        splits[1]['train'].remove('g10')
        with self.assertRaises(VerificationError):
            verify_splits(splits, self.identifiers, 3)


if __name__ == '__main__':
    unittest.main()
