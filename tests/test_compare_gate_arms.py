"""두 팔의 test gate 값이 같은 케이스끼리 짝지어지고, 출력이 집계 행뿐인지 검증한다."""

import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_gate_arms as arms
from gated_models.gate_values import TEST_GATE_VALUES_NPZ_NAME, image_share

N, DIMENSIONS = 30, 6
LABELS = np.tile(['normal', 'nonsevere', 'severe'], N // 3)


def write_arm(directory, case_ids, labels, gate, h_r, h_d):
    os.makedirs(directory, exist_ok=True)
    np.savez(os.path.join(directory, TEST_GATE_VALUES_NPZ_NAME), case_ids=case_ids, true_labels=labels, gate=gate,
             radiomics_projection=h_r, dl_projection=h_d, image_share=image_share(gate, h_r, h_d))


def write_windows(root, case_ids, same):
    paths = []
    for name, shift in (('predicted', np.where(same, 0, 5)), ('expert', np.zeros(N, dtype=int))):
        path = os.path.join(root, f'{name}_window.csv')
        pd.DataFrame({'new_label_file': [f'{case_id}.nii.gz' for case_id in case_ids], 'split': 'val',
                      'crop_start_x': 10 + shift, 'crop_start_y': 20, 'crop_start_z': 3}).to_csv(path, index=False)
        paths.append(path)
    return paths


class CompareGateArmsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.case_ids = np.array([f'CASE{index:04d}_{index:04d}' for index in range(N)])
        self.same = np.arange(N) < 12
        self.windows = write_windows(self.root, self.case_ids, self.same)
        random = np.random.RandomState(9)
        h_r, h_d = (random.uniform(0.2, 1, size=(N, DIMENSIONS)) for _ in range(2))
        self.run_dir = os.path.join(self.root, 'learned')
        write_arm(self.run_dir, self.case_ids, LABELS, np.full((N, DIMENSIONS), 0.7), h_r, h_d)
        order = np.arange(N)[::-1]
        write_arm(os.path.join(self.run_dir, 'gt_arm'), self.case_ids[order], LABELS[order],
                  np.full((N, DIMENSIONS), 0.5), h_r[order], h_d[order])

    def rows(self, runs=None):
        return arms.compare(runs or {'learned': self.run_dir}, *self.windows)

    def test_cases_are_paired_by_name_and_grouped_by_class_and_window(self):
        rows = self.rows().set_index(['measure', 'group'])
        self.assertEqual(rows.loc['image_share', 'n'].to_dict(),
                         {'all': N, 'normal': 10, 'nonsevere': 10, 'severe': 10,
                          'same window': 12, 'different window': 18})
        shift = rows.loc[('gate_shift', 'all')]
        self.assertGreater(shift['predicted_mean'], 0)
        self.assertAlmostEqual(shift['expert_mean'], 0.0)
        self.assertAlmostEqual(shift['difference_mean'], shift['predicted_mean'])
        self.assertLess(shift['p_value'], 0.001)

    def test_identical_arms_have_no_difference_and_no_test(self):
        same = os.path.join(self.root, 'same')
        values = dict(np.load(os.path.join(self.run_dir, TEST_GATE_VALUES_NPZ_NAME)))
        for directory in (same, os.path.join(same, 'gt_arm')):
            os.makedirs(directory)
            np.savez(os.path.join(directory, TEST_GATE_VALUES_NPZ_NAME), **values)
        rows = self.rows({'same': same})
        self.assertTrue((rows['difference_mean'] == 0).all())
        self.assertTrue(rows['p_value'].isna().all())

    def test_arms_with_different_cases_stop(self):
        path = os.path.join(self.run_dir, 'gt_arm', TEST_GATE_VALUES_NPZ_NAME)
        values = dict(np.load(path))
        values['case_ids'] = np.array([f'OTHER{index}' for index in range(N)])
        np.savez(path, **values)
        with self.assertRaises(RuntimeError):
            self.rows()

    def test_the_output_has_no_case_rows(self):
        rows = self.rows()
        self.assertNotIn('case_id', rows.columns)
        self.assertFalse(rows.astype(str).apply(lambda column: column.str.contains('CASE')).any().any())


if __name__ == '__main__':
    unittest.main()
