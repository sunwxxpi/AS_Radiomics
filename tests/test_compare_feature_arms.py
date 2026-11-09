"""두 팔 대조가 인자 없이도 `extract_features.py` 가 정본 출처로 낸 특징 CSV 를 읽는지 검증한다."""

import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_feature_arms
from config import Config
from trainer.branches import FEATURES_CSV_NAME, features_dataset_name

WINDOW = {'crop_start_x': 0, 'crop_end_x': 160, 'crop_start_y': 0, 'crop_end_y': 160, 'crop_start_z': 0, 'crop_end_z': 32}


def features_frame(cases, radiomics_offset):
    """케이스마다 radiomics 107 · DL 320 을 단 특징 표. DL 값은 케이스로만 정해져 두 팔에서 같다."""
    rows = []
    for case_id, split in cases:
        case_number = int(case_id.rsplit('_', 1)[1])
        row = {'case_id': case_id, 'severity': 'normal', 'data_source': split}
        row.update({f'r{n:03d}': case_number + n + radiomics_offset for n in range(Config.RADIOMICS_FEATURE_COUNT)})
        row.update({f'dl_embedding_feature_{n}': float(case_number * 1000 + n) for n in range(Config.DL_EMBEDDING_DIM)})
        rows.append(row)
    return pd.DataFrame(rows)


class DefaultFeaturePathTest(unittest.TestCase):
    def test_reads_csvs_where_extract_features_writes_them(self):
        pred_cases = [('CASE0001_0001', 'train'), ('CASE0002_0002', 'train'), ('CASE0003_0003', 'val')]
        gt_cases = [('CASE0001_0001', 'train'), ('CASE0003_0003', 'val')]

        with tempfile.TemporaryDirectory() as tmp:
            extracted = os.path.join(tmp, 'extracted')
            arms = {'pred': (os.path.join(tmp, 'Pred_cropped'), pred_cases, 0.0),
                    'gt': (os.path.join(tmp, 'Gt_cropped'), gt_cases, 0.5)}
            for dataset_dir, cases, offset in arms.values():
                os.makedirs(dataset_dir)
                windows = pd.DataFrame([{'patient_id': case_id.rsplit('_', 1)[0], **WINDOW} for case_id, _ in cases])
                windows.to_csv(os.path.join(dataset_dir, 'crop_window.csv'), index=False)
                features_dir = os.path.join(extracted, Config.CLASSIFICATION_MODE, features_dataset_name(dataset_dir))
                os.makedirs(features_dir)
                features_frame(cases, offset).to_csv(os.path.join(features_dir, FEATURES_CSV_NAME), index=False)

            output = os.path.join(tmp, 'arm_comparison.csv')
            argv = ['compare_feature_arms.py', '--pred-dataset', arms['pred'][0], '--gt-dataset', arms['gt'][0],
                    '--output', output]
            with mock.patch.object(Config, 'EXTRACTED_FEATURES_DIR', extracted), mock.patch.object(sys, 'argv', argv), \
                    contextlib.redirect_stdout(io.StringIO()):
                status = compare_feature_arms.main()

            self.assertEqual(status, 0)
            comparison = pd.read_csv(output)
            self.assertEqual(sorted(comparison['case_id']), ['CASE0001_0001', 'CASE0003_0003'])
            self.assertTrue(np.all(comparison['dl_embedding_same']))


if __name__ == '__main__':
    unittest.main()
