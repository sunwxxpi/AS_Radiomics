"""가상 환자로 분할 경계 중복 집계와 식별정보 미출력을 검증한다."""

import unittest

import pandas as pd

from audit_ablation_baseline import patient_overlap_counts


class PatientOverlapTests(unittest.TestCase):
    def setUp(self):
        self.cohort = pd.DataFrame({
            'patient_id': list('abcdefg'),
            'patient_key': ['person1', 'person1', 'person2', 'person2', 'person3', 'person3', 'person4'],
            'split': ['train', 'val', 'train', 'train', 'train', 'train', 'val'],
            'severity': ['normal'] * 7,
        })
        self.assignment = pd.DataFrame({'patient_id': list('acdef'), 'fold': [1, 1, 2, 1, 1]})

    def test_crossing_and_same_fold_groups(self):
        result = patient_overlap_counts(self.cohort, self.assignment)
        counts = result.set_index('measure')['count']
        self.assertEqual(counts['total_scans'], 7)
        self.assertEqual(counts['unique_patients'], 4)
        self.assertEqual(counts['duplicate_patient_groups'], 3)
        self.assertEqual(counts['development_test_crossing_patients'], 1)
        self.assertEqual(counts['development_cross_fold_patients'], 1)
        self.assertEqual(counts['development_same_fold_duplicate_patients'], 1)
        self.assertEqual(counts['fold_1_train_validation_shared_patients'], 1)
        self.assertEqual(counts['fold_2_affected_validation_scans'], 1)
        self.assertEqual(list(result.columns), ['measure', 'count'])
        self.assertNotIn('person1', result.to_csv(index=False))

    def test_missing_assignment_rejected(self):
        with self.assertRaises(ValueError):
            patient_overlap_counts(self.cohort, self.assignment.iloc[:-1])


if __name__ == '__main__':
    unittest.main()
