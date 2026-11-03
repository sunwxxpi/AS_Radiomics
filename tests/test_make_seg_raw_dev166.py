"""가상 코호트로 nnU-Net raw 데이터셋이 development GT 케이스만 담는지 검증한다."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data' / 'dataprep' / 'utils'))
from make_cohort_393 import VerificationError
from make_seg_raw_dev166 import build_raw_dataset, segmentation_cases


def cohort_row(case, severity, split, has_gt, fold):
    return {'patient_id': case, 'severity': severity, 'split': split, 'has_gt': has_gt, 'fold': fold,
            'new_img_file': f'{case}_0000.nii.gz', 'new_label_file': f'{case}.nii.gz'}


class RawDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.source, self.raw = root / 'gt', root / 'raw' / 'Dataset099_X'
        for sub in ('imagesTr', 'imagesVal', 'labelsTr', 'labelsVal'):
            (self.source / sub).mkdir(parents=True)
        self.cohort = pd.DataFrame([cohort_row('a', 'severe', 'train', True, 1),
                                    cohort_row('b', 'nonsevere', 'train', False, 2),
                                    cohort_row('c', 'normal', 'train', True, 3),
                                    cohort_row('t', 'normal', 'val', True, pd.NA)])
        for row in self.cohort.itertuples():
            images, labels = ('imagesTr', 'labelsTr') if row.split == 'train' else ('imagesVal', 'labelsVal')
            (self.source / images / row.new_img_file).write_text(row.patient_id)
            if row.has_gt:
                (self.source / labels / row.new_label_file).write_text(row.patient_id)

    def tearDown(self):
        self.tmp.cleanup()

    def test_cases_are_development_with_gt(self):
        self.assertEqual(list(segmentation_cases(self.cohort)['patient_id']), ['a', 'c'])

    def test_raw_holds_only_development_gt(self):
        cases = segmentation_cases(self.cohort)
        build_raw_dataset(cases, self.source, self.raw)
        build_raw_dataset(cases, self.source, self.raw)
        self.assertEqual(sorted(os.listdir(self.raw)), ['dataset.json', 'imagesTr', 'labelsTr'])
        self.assertEqual(sorted(os.listdir(self.raw / 'imagesTr')), ['a_0000.nii.gz', 'c_0000.nii.gz'])
        self.assertEqual(sorted(os.listdir(self.raw / 'labelsTr')), ['a.nii.gz', 'c.nii.gz'])
        self.assertTrue(os.path.samefile(self.raw / 'labelsTr' / 'c.nii.gz', self.source / 'labelsTr' / 'c.nii.gz'))
        dataset = json.loads((self.raw / 'dataset.json').read_text())
        self.assertEqual(dataset, {'channel_names': {'0': 'CT'},
                                   'labels': {'background': 0, 'aortic valve calcium': 1},
                                   'numTraining': 2, 'file_ending': '.nii.gz'})

    def test_stale_case_rejected(self):
        build_raw_dataset(segmentation_cases(self.cohort), self.source, self.raw)
        with self.assertRaises(VerificationError):
            build_raw_dataset(segmentation_cases(self.cohort).iloc[:1], self.source, self.raw)


if __name__ == '__main__':
    unittest.main()
