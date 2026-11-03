"""가상 환자로 393 코호트 선정 규칙 · fold 배정 · 데이터셋 링크를 검증한다."""

import os
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data' / 'dataprep' / 'utils'))
from make_cohort_393 import (COHORT_COLUMNS, VerificationError, assign_folds, build_dataset,
                             choose_seed, cohort_table, fold_imbalance, select_cohort, verify_cohort)


def info_row(patient_id, severity, split, has_gt):
    return {'patient_id': patient_id, 'severity': severity, 'split': split, 'has_gt': has_gt,
            'new_img_file': f'{patient_id}_0000.nii.gz', 'new_label_file': f'{patient_id}.nii.gz'}


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.info = pd.DataFrame([
            info_row('c1', 'nonsevere', 'train', False),   # 조영증강
            info_row('x1', 'severe', 'train', False),      # test 환자와 같은 사람
            info_row('x2', 'severe', 'val', True),
            info_row('d1', 'severe', 'train', True),       # 같은 촬영 복사본
            info_row('d2', 'severe', 'train', False),
            info_row('r1', 'normal', 'train', True),       # 다른 날 재촬영
            info_row('r2', 'normal', 'train', True),
            info_row('s1', 'nonsevere', 'train', False),
        ])
        self.keys = pd.Series({'c1': 'p0', 'x1': 'p1', 'x2': 'p1', 'd1': 'p2', 'd2': 'p2',
                               'r1': 'p3', 'r2': 'p3', 's1': 'p4'})
        self.copies = {frozenset({'d1', 'd2'})}

    def same_acquisition(self, a, b):
        return frozenset({a['patient_id'], b['patient_id']}) in self.copies

    def test_drops_contrast_crossing_and_copy_keeps_rescan(self):
        cohort, excluded = select_cohort(self.info, self.keys, {'c1': 'contrast'}, self.same_acquisition)
        self.assertEqual(sorted(cohort['patient_id']), ['d1', 'r1', 'r2', 's1', 'x2'])
        reasons = excluded.set_index('patient_id')['reason']
        self.assertEqual(reasons['c1'], 'contrast')
        self.assertIn('test', reasons['x1'])
        self.assertIn('d1', reasons['d2'])
        rules = excluded.set_index('patient_id')['rule']
        self.assertEqual(rules.to_dict(), {'c1': 'criterion', 'x1': 'patient_in_test', 'd2': 'same_acquisition'})
        self.assertNotIn('patient_key', excluded.columns)

    def test_copy_pair_needs_exactly_one_gt(self):
        self.info.loc[self.info.patient_id == 'd2', 'has_gt'] = True
        with self.assertRaises(VerificationError):
            select_cohort(self.info, self.keys, {'c1': 'contrast'}, self.same_acquisition)

    def test_missing_patient_key_rejected(self):
        with self.assertRaises(VerificationError):
            select_cohort(self.info, self.keys.drop('s1'), {'c1': 'contrast'}, self.same_acquisition)

    def test_unknown_exclusion_rejected(self):
        with self.assertRaises(VerificationError):
            select_cohort(self.info, self.keys, {'zz': 'contrast'}, self.same_acquisition)


def synthetic_development(n_patients=60):
    rows, keys = [], {}
    severities = ['normal', 'nonsevere', 'severe']
    for i in range(n_patients):
        severity = severities[i % 3]
        has_gt = severity != 'nonsevere' and i % 2 == 0
        rows.append(info_row(f's{i:03d}', severity, 'train', has_gt))
        keys[f's{i:03d}'] = f'p{i:03d}'
    rows.append(info_row('s999', 'normal', 'train', True))  # p000 의 재촬영
    keys['s999'] = 'p000'
    frame = pd.DataFrame(rows)
    frame['patient_key'] = frame['patient_id'].map(keys)
    return frame


class FoldTests(unittest.TestCase):
    def setUp(self):
        self.dev = synthetic_development()

    def test_patient_stays_in_one_fold(self):
        folds = assign_folds(self.dev, seed=3)
        self.assertEqual(sorted(folds.unique()), [1, 2, 3, 4, 5])
        self.assertEqual(self.dev.assign(fold=folds).groupby('patient_key')['fold'].nunique().max(), 1)

    def test_imbalance_sums_class_ranges_of_all_and_gt(self):
        dev = pd.DataFrame({'severity': ['normal', 'normal', 'severe', 'severe'],
                            'has_gt': [True, False, True, True]})
        # 전체: normal (1,1) severe (2,0) → 0 + 2 = 2, GT: normal (1,0) severe (2,0) → 1 + 2 = 3
        self.assertEqual(fold_imbalance(dev, pd.Series([1, 2, 1, 1])), 5)

    def test_seed_is_first_minimum(self):
        seed = choose_seed(self.dev, range(12))
        scores = [fold_imbalance(self.dev, assign_folds(self.dev, s)) for s in range(12)]
        self.assertEqual(scores[seed], min(scores))
        self.assertNotIn(min(scores), scores[:seed])


class VerifyCohortTests(unittest.TestCase):
    def setUp(self):
        self.cohort = pd.DataFrame([
            {**info_row('a', 'normal', 'train', True), 'patient_key': 'p1', 'fold': 1},
            {**info_row('b', 'normal', 'train', True), 'patient_key': 'p1', 'fold': 1},
            {**info_row('c', 'severe', 'train', False), 'patient_key': 'p2', 'fold': 2},
            {**info_row('t', 'severe', 'val', True), 'patient_key': 'p3', 'fold': pd.NA},
        ])
        self.expected = {('train', True): [2, 0, 0], ('train', False): [0, 0, 1],
                         ('val', True): [0, 0, 1], ('val', False): [0, 0, 0]}

    def test_consistent_cohort_passes(self):
        verify_cohort(self.cohort, self.expected, expected_patients=3)

    def test_patient_across_folds_rejected(self):
        self.cohort.loc[1, 'fold'] = 2
        with self.assertRaises(VerificationError):
            verify_cohort(self.cohort, self.expected, expected_patients=3)

    def test_patient_across_splits_rejected(self):
        self.cohort.loc[3, 'patient_key'] = 'p2'
        with self.assertRaises(VerificationError):
            verify_cohort(self.cohort, self.expected, expected_patients=2)

    def test_count_mismatch_rejected(self):
        with self.assertRaises(VerificationError):
            verify_cohort(self.cohort, {**self.expected, ('train', False): [0, 1, 0]}, expected_patients=3)


class CohortTableTests(unittest.TestCase):
    def test_columns_exclude_patient_key(self):
        dev = synthetic_development(9).assign(fold=lambda d: d.index % 5 + 1)
        test = pd.DataFrame([info_row('t1', 'severe', 'val', True)]).assign(patient_key='q1')
        table = cohort_table(pd.concat([dev, test], ignore_index=True))
        self.assertEqual(list(table.columns), COHORT_COLUMNS)
        self.assertNotIn('p000', table.to_csv(index=False))
        self.assertTrue(table.loc[table.split == 'val', 'fold'].isna().all())
        self.assertEqual(str(table['fold'].dtype), 'Int64')


class BuildDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.source, self.dest = root / 'src', root / 'dst'
        for sub in ('imagesTr', 'imagesVal', 'labelsTr', 'labelsVal'):
            (self.source / sub).mkdir(parents=True)
        self.cohort = pd.DataFrame([info_row('a', 'severe', 'train', True),
                                    info_row('b', 'nonsevere', 'train', False),
                                    info_row('t', 'normal', 'val', True)])
        for row in self.cohort.itertuples():
            image_dir, label_dir = ('imagesTr', 'labelsTr') if row.split == 'train' else ('imagesVal', 'labelsVal')
            (self.source / image_dir / row.new_img_file).write_text(row.patient_id)
            if row.has_gt:
                (self.source / label_dir / row.new_label_file).write_text(row.patient_id)

    def tearDown(self):
        self.tmp.cleanup()

    def test_links_images_and_gt_only(self):
        build_dataset(self.cohort, self.source, self.dest)
        build_dataset(self.cohort, self.source, self.dest)
        self.assertEqual(sorted(os.listdir(self.dest / 'imagesTr')), ['a_0000.nii.gz', 'b_0000.nii.gz'])
        self.assertEqual(os.listdir(self.dest / 'labelsTr'), ['a.nii.gz'])
        self.assertEqual(os.listdir(self.dest / 'labelsVal'), ['t.nii.gz'])
        self.assertTrue(os.path.samefile(self.dest / 'imagesVal' / 't_0000.nii.gz',
                                         self.source / 'imagesVal' / 't_0000.nii.gz'))

    def test_stale_file_rejected(self):
        build_dataset(self.cohort, self.source, self.dest)
        (self.dest / 'labelsTr' / 'old.nii.gz').write_text('x')
        with self.assertRaises(VerificationError):
            build_dataset(self.cohort, self.source, self.dest)


if __name__ == '__main__':
    unittest.main()
