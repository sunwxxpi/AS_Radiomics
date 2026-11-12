"""gate 분석이 환자별 영상 몫과 gate 이동을 클래스 · 마스크 품질과 같은 케이스끼리 짝지어 내는지 검증한다."""

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_gate_values
from analyze_gate_values import (ASSOCIATIONS_CSV_NAME, CLASS_CSV_NAME, DIMENSIONS_CSV_NAME, VOLUME_COLUMN, load_targets,
                                 parse_runs)
from gated_models.gate_values import GATE_VALUES_NPZ_NAME, image_share

N, DIMENSIONS = 60, 6


def write_run(directory, case_ids, gate, seed=0):
    random = np.random.RandomState(seed)
    h_r, h_d = random.uniform(-1, 1, size=(N, DIMENSIONS)), random.uniform(-1, 1, size=(N, DIMENSIONS))
    os.makedirs(directory, exist_ok=True)
    np.savez(os.path.join(directory, GATE_VALUES_NPZ_NAME), case_ids=case_ids, folds=np.repeat([1, 2], N // 2),
             true_labels=np.tile(['normal', 'nonsevere', 'severe'], N // 3), gate=gate, radiomics_projection=h_r,
             dl_projection=h_d, image_share=image_share(gate, h_r, h_d))


class AnalyzeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.case_ids = np.array([f'case_{index:03d}' for index in range(N)])
        self.dice = np.linspace(0.0, 1.0, N)
        gate = np.tile(0.2 + 0.6 * self.dice[:, None], (1, DIMENSIONS))
        write_run(os.path.join(self.root, 'learned'), self.case_ids, gate)
        write_run(os.path.join(self.root, 'fixed'), self.case_ids, np.full((N, DIMENSIONS), 0.5))

        self.features = os.path.join(self.root, 'features.csv')
        pd.DataFrame({'case_id': [*self.case_ids, 'test_000'], 'data_source': ['train'] * N + ['val'],
                      VOLUME_COLUMN: [*np.arange(N, dtype=float), 999.0]}).to_csv(self.features, index=False)
        self.crop_window = os.path.join(self.root, 'crop_window.csv')
        pd.DataFrame({'new_img_file': [f'{case_id}_0000.nii.gz' for case_id in self.case_ids][::-1],
                      'voxel_loss_ratio': np.linspace(0.0, 0.5, N)[::-1]}).to_csv(self.crop_window, index=False)
        self.cohort = os.path.join(self.root, 'cohort.csv')
        pd.DataFrame({'patient_id': [f'P{index}' for index in range(N)],
                      'new_img_file': [f'{case_id}_0000.nii.gz' for case_id in self.case_ids]}).to_csv(
            self.cohort, index=False)
        self.oof_dice = os.path.join(self.root, 'oof_dice.csv')
        pd.DataFrame({'patient_id': [f'P{index}' for index in range(0, N, 2)], 'dice': self.dice[::2]}).to_csv(
            self.oof_dice, index=False)

    def args(self):
        return SimpleNamespace(run=[f"learned={os.path.join(self.root, 'learned')}",
                                    f"fixed={os.path.join(self.root, 'fixed')}"],
                               features=self.features, crop_window=self.crop_window, cohort=self.cohort,
                               oof_dice=self.oof_dice)

    def test_targets_join_on_the_case_and_leave_cases_without_ground_truth_blank(self):
        targets = load_targets(self.case_ids, self.features, self.crop_window, self.cohort, self.oof_dice)
        np.testing.assert_array_equal(targets['predicted_volume'], np.arange(N, dtype=float))
        np.testing.assert_allclose(targets['crop_loss'], np.linspace(0.0, 0.5, N))
        np.testing.assert_allclose(targets['oof_dice'][::2], self.dice[::2])
        self.assertTrue(np.isnan(targets['oof_dice'][1::2]).all())

    def test_run_arguments_are_label_and_directory(self):
        self.assertEqual(parse_runs(['a=/x', 'b=/y=z']), {'a': '/x', 'b': '/y=z'})
        with self.assertRaises(ValueError):
            parse_runs(['no_label'])

    def test_writes_class_patient_and_dimension_tables_per_run(self):
        output_dir = os.path.join(self.root, 'out')
        os.makedirs(output_dir)
        analyze_gate_values.run(self.args(), output_dir)

        by_class = pd.read_csv(os.path.join(output_dir, CLASS_CSV_NAME))
        self.assertEqual(set(by_class['run']), {'learned', 'fixed'})
        self.assertEqual(by_class.query("run == 'learned'")['n'].sum(), N)

        patient = pd.read_csv(os.path.join(output_dir, ASSOCIATIONS_CSV_NAME)).set_index(['run', 'value', 'target'])
        self.assertEqual(patient.loc[('learned', 'gate_shift', 'oof_dice'), 'n'], N // 2)
        self.assertGreater(patient.loc[('learned', 'gate_shift', 'oof_dice'), 'rho'], 0.9)
        self.assertTrue(np.isnan(patient.loc[('fixed', 'gate_shift', 'oof_dice'), 'rho']))
        self.assertEqual(set(patient.index.get_level_values('target')),
                         {'class', 'predicted_volume', 'oof_dice', 'crop_loss'})

        dimensions = pd.read_csv(os.path.join(output_dir, DIMENSIONS_CSV_NAME))
        learned = dimensions.query("run == 'learned' and target == 'predicted_volume'")
        self.assertEqual(sorted(learned['fold']), [1, 2])
        self.assertTrue((learned['n_significant'] == DIMENSIONS).all())

    def test_outputs_carry_no_case_identifiers(self):
        output_dir = os.path.join(self.root, 'out')
        os.makedirs(output_dir)
        analyze_gate_values.run(self.args(), output_dir)
        for name in (CLASS_CSV_NAME, ASSOCIATIONS_CSV_NAME, DIMENSIONS_CSV_NAME):
            text = Path(output_dir, name).read_text()
            self.assertNotIn('case_0', text)
            self.assertNotIn('P1', text)


if __name__ == '__main__':
    unittest.main()
