"""DL 팔 탐색 후보를 development OOF macro-AUROC 로 고르는 규칙을 가상 확률로 검증한다."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'DL_Classification'))
from dl_cls_select import summarize_candidates

LABELS = ['normal', 'nonsevere', 'severe']


def cohort_frame():
    rows = []
    for index in range(12):
        case = f'KUDH{index:04d}_{index:04d}'
        rows.append({'patient_id': case.split('_')[0], 'severity': LABELS[index % 3], 'split': 'train',
                     'has_gt': True, 'fold': index % 2 + 1, 'new_img_file': f'{case}_0000.nii.gz',
                     'new_label_file': f'{case}.nii.gz'})
    rows.append({'patient_id': 'KUDH9999', 'severity': 'severe', 'split': 'val', 'has_gt': True, 'fold': pd.NA,
                 'new_img_file': 'KUDH9999_9999_0000.nii.gz', 'new_label_file': 'KUDH9999_9999.nii.gz'})
    return pd.DataFrame(rows)


def probs_frame(cohort, noise, seed):
    dev = cohort[cohort['split'] == 'train']
    labels = dev['severity'].map(LABELS.index).to_numpy()
    rng = np.random.default_rng(seed)
    proba = np.eye(3)[labels] + noise * rng.random((len(dev), 3))
    proba /= proba.sum(axis=1, keepdims=True)
    frame = pd.DataFrame({'case_id': dev['new_img_file'].str.replace('_0000.nii.gz', '', regex=False),
                          'true_label': labels, 'true_label_str': dev['severity']})
    for index, name in enumerate(LABELS):
        frame[f'proba_{name}'] = proba[:, index]
    frame['fold'] = dev['fold'].astype(int).to_numpy()
    return frame


class SummarizeCandidatesTests(unittest.TestCase):
    def setUp(self):
        self.cohort = cohort_frame()

    def test_picks_highest_macro_auroc(self):
        frames = [probs_frame(self.cohort, 5.0, 0), probs_frame(self.cohort, 0.0, 1), probs_frame(self.cohort, 5.0, 2)]
        table, chosen = summarize_candidates(['a', 'b', 'c'], frames, self.cohort)
        self.assertEqual(chosen, 'b')
        self.assertEqual(table.loc[table['selected'], 'candidate'].tolist(), ['b'])
        self.assertAlmostEqual(table.loc[1, 'macro_auroc'], 1.0)

    def test_tie_goes_to_earlier_candidate(self):
        frames = [probs_frame(self.cohort, 0.0, 0), probs_frame(self.cohort, 0.0, 1)]
        _, chosen = summarize_candidates(['first', 'second'], frames, self.cohort)
        self.assertEqual(chosen, 'first')

    def test_rows_must_match_cohort_development(self):
        frame = probs_frame(self.cohort, 0.0, 0)
        with self.assertRaises(ValueError):
            summarize_candidates(['a'], [frame.iloc[1:]], self.cohort)

        moved = frame.copy()
        moved.loc[0, 'fold'] = 2
        with self.assertRaises(ValueError):
            summarize_candidates(['a'], [moved], self.cohort)

        relabeled = frame.copy()
        relabeled.loc[0, 'true_label'] = 2
        with self.assertRaises(ValueError):
            summarize_candidates(['a'], [relabeled], self.cohort)


if __name__ == '__main__':
    unittest.main()
