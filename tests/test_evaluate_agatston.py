"""Agatston 점수가 정의대로 계산되고, development 확률이 held-out 이며, 출력이 통계 계층이 읽는 형식인지 검증한다."""

import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate_agatston as agatston
from stats.metrics import CLASS_LABELS
from stats.probability_loader import SourceSpec, load_source

SPACING = (0.5, 0.5)
PIXEL_AREA = 0.25


def blank():
    return np.full((3, 20, 20), -100, dtype=np.int16), np.zeros((3, 20, 20), dtype=bool)


class DensityWeightTests(unittest.TestCase):
    def test_boundaries(self):
        peaks = np.array([130, 199, 200, 299, 300, 399, 400, 1500])
        np.testing.assert_array_equal(agatston.density_weight(peaks), [1, 1, 2, 2, 3, 3, 4, 4])


class AgatstonScoreTests(unittest.TestCase):
    def test_area_times_weight_summed_over_slices(self):
        hu, mask = blank()
        hu[0, 2:6, 2:7] = 250
        hu[0, 3, 3] = 450
        hu[2, 10:14, 10:14] = 150
        mask[0, 2:6, 2:7] = mask[2, 10:14, 10:14] = True
        expected = 20 * PIXEL_AREA * 4 + 16 * PIXEL_AREA * 1
        self.assertAlmostEqual(agatston.agatston_score(hu, mask, SPACING), expected)

    def test_voxels_below_threshold_or_outside_mask_do_not_count(self):
        hu, mask = blank()
        hu[1, 2:6, 2:6] = 300
        hu[1, 2:6, 6:8] = 100
        mask[1, 2:6, 2:8] = True
        hu[1, 12:16, 12:16] = 900
        self.assertAlmostEqual(agatston.agatston_score(hu, mask, SPACING), 16 * PIXEL_AREA * 3)

    def test_lesion_under_minimum_area_is_dropped(self):
        hu, mask = blank()
        hu[0, 2:4, 2:4] = 500
        hu[0, 10, 10:13] = 500
        mask[0, 2:4, 2:4] = mask[0, 10, 10:13] = True
        self.assertAlmostEqual(agatston.agatston_score(hu, mask, SPACING), 4 * PIXEL_AREA * 4)

    def test_diagonal_neighbours_are_one_lesion(self):
        hu, mask = blank()
        hu[0, 2:4, 2:4] = 150
        hu[0, 4:6, 4:6] = 450
        mask[0, 2:6, 2:6] = True
        self.assertAlmostEqual(agatston.agatston_score(hu, mask, SPACING), 8 * PIXEL_AREA * 4)

    def test_empty_mask_scores_zero(self):
        hu, mask = blank()
        self.assertEqual(agatston.agatston_score(hu, mask, SPACING), 0.0)


def development_frame(n_per_cell=8, seed=0):
    generator = np.random.default_rng(seed)
    rows = []
    for index, label in enumerate(CLASS_LABELS):
        for fold in range(1, 6):
            for _ in range(n_per_cell):
                rows.append({'severity': label, 'fold': fold, 'sex': generator.choice(['M', 'F']),
                             'agatston': float(np.exp(generator.normal(3 + 2 * index, 1.0)))})
    frame = pd.DataFrame(rows)
    frame.insert(0, 'case_id', [f'case{position:04d}' for position in range(len(frame))])
    return frame


class CrossFitTests(unittest.TestCase):
    def test_held_out_rows_ignore_their_own_labels(self):
        frame = development_frame()
        candidate = agatston.candidates()[0]
        reference = agatston.cross_fit(frame, candidate)

        flipped = frame.copy()
        in_fold = (flipped['fold'] == 1).to_numpy()
        flipped.loc[in_fold, 'severity'] = np.roll(flipped.loc[in_fold, 'severity'].to_numpy(), 7)
        changed = agatston.cross_fit(flipped, candidate)

        np.testing.assert_allclose(changed[in_fold], reference[in_fold])
        self.assertFalse(np.allclose(changed[~in_fold], reference[~in_fold]))
        np.testing.assert_allclose(reference.sum(axis=1), 1.0)

    def test_sex_changes_the_design_only_when_asked(self):
        frame = development_frame()
        self.assertEqual(agatston.design(frame, with_sex=False).shape, (len(frame), 1))
        with_sex = agatston.design(frame, with_sex=True)
        np.testing.assert_array_equal(with_sex[:, 1], (frame['sex'] == 'M').to_numpy().astype(float))
        np.testing.assert_allclose(with_sex[:, 0], np.log1p(frame['agatston']))

    def test_unknown_sex_stops(self):
        frame = development_frame()
        frame.loc[0, 'sex'] = 'nan'
        with self.assertRaises(ValueError):
            agatston.design(frame, with_sex=True)


class SelectionTests(unittest.TestCase):
    def test_highest_mean_auroc_wins_and_ties_go_to_the_earlier_candidate(self):
        summary = pd.DataFrame({'macro_auroc_mean': [0.80, 0.85, 0.85, 0.70]})
        self.assertEqual(agatston.select_candidate(summary), 1)

    def test_first_candidate_is_score_only_with_default_regularisation(self):
        first = agatston.candidates()[0]
        self.assertEqual((first['with_sex'], first['lr_c'], first['lr_class_weight']), (False, 1.0, None))


class OutputTests(unittest.TestCase):
    def test_test_predictions_are_readable_by_the_statistics_layer(self):
        frame = development_frame(n_per_cell=2)
        proba = np.random.default_rng(1).dirichlet(np.ones(3), size=len(frame))
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, agatston.TEST_PREDICTIONS_CSV_NAME)
            agatston.test_prediction_frame(frame, proba).to_csv(path, index=False)
            table = load_source(SourceSpec(name='Agatston score', layout='radiomics', path=path,
                                           model=agatston.MODEL_NAME))
        order = np.argsort(frame['case_id'].to_numpy())
        np.testing.assert_allclose(table.y_proba, proba[order])


if __name__ == '__main__':
    unittest.main()
