"""가상 코호트로 Table 1 집계 입력의 크기 검사 · 제외 집계 · 식별번호 미출력을 검증한다."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data' / 'dataprep' / 'utils'))
from summarize_cohort_table1 import (COHORT_SIZE, exclusion_counts, find_duplicate_patients, load_cohort,
                                     print_duplicates, table_inputs)


def write_inputs(directory, n):
    ids = [f'R{i:04d}' for i in range(n)]
    cohort = pd.DataFrame({'patient_id': ids, 'severity': ['severe'] * n, 'split': ['train'] * n,
                           'has_gt': [True] * n, 'fold': [1] * n})
    crf = pd.DataFrame({'연구번호': ids, '환자번호': [f'{9000000 + i}' for i in range(n)], '성별': ['M'] * n,
                        '나이': [70] * n, '생년월일': ['1950-01-01'] * n, 'Cardiac CT검사일자': ['2020-01-01'] * n,
                        'Echocardiography_date': ['2020-01-11'] * n})
    crf.loc[1, '환자번호'] = crf.loc[0, '환자번호']
    cohort_csv, crf_csv = Path(directory) / 'cohort.csv', Path(directory) / 'crf.csv'
    cohort.to_csv(cohort_csv, index=False)
    crf.to_csv(crf_csv, index=False)
    return cohort_csv, crf_csv


class LoadCohortTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_accepts_cohort_of_expected_size(self):
        df = load_cohort(*write_inputs(self.tmp.name, COHORT_SIZE))
        self.assertEqual(len(df), 393)
        self.assertEqual(df['ct_tte_days'].iloc[0], 10)

    def test_saved_inputs_have_no_hospital_number(self):
        df = load_cohort(*write_inputs(self.tmp.name, COHORT_SIZE))
        self.assertNotIn('환자번호', table_inputs(df).columns)

    def test_duplicate_report_prints_no_identifier(self):
        df = load_cohort(*write_inputs(self.tmp.name, COHORT_SIZE))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            print_duplicates(find_duplicate_patients(df))
        self.assertNotIn('9000000', out.getvalue())
        self.assertNotIn('R0000', out.getvalue())
        self.assertIn('1쌍', out.getvalue())


class ExclusionCountTests(unittest.TestCase):
    def test_rules_in_flow_order_with_class_counts(self):
        excluded = pd.DataFrame({
            'severity': ['severe', 'nonsevere', 'severe', 'nonsevere', 'severe'],
            'has_gt': [False, True, False, False, False],
            'rule': ['same_acquisition', 'patient_in_test', 'patient_in_test', 'criterion', 'same_acquisition'],
        })
        table = exclusion_counts(excluded)
        self.assertEqual(table['rule'].tolist(), ['criterion', 'patient_in_test', 'same_acquisition'])
        self.assertEqual(table.set_index('rule').loc['patient_in_test', ['n', 'normal', 'nonsevere', 'severe', 'gt']].tolist(),
                         [2, 0, 1, 1, 1])


if __name__ == '__main__':
    unittest.main()
