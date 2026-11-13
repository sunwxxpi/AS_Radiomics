"""confusion matrix 가 집계된 예측 표에서 행 = 정답 · 열 = 예측으로 세어지고, 두 그림이 같은 표에서 나오는지 검증한다."""

import os
from pathlib import Path
import tempfile
import unittest

import pandas as pd

import plot_confusion_matrices as plots

TRUE = ['normal'] * 3 + ['nonsevere'] * 4 + ['severe'] * 5
PROPOSED = ['normal', 'normal', 'nonsevere', 'nonsevere', 'nonsevere', 'severe', 'normal', 'severe', 'severe', 'severe',
            'severe', 'nonsevere']
OTHER = TRUE


def write_experiment(root):
    test = Path(root) / 'test'
    (test / 'stats').mkdir(parents=True)
    pd.DataFrame({'case_id': [f'CASE{index:04d}' for index in range(len(TRUE))], 'true_label': TRUE,
                  'other': OTHER, 'proposed': PROPOSED, 'arm': OTHER}).to_csv(test / 'predictions.csv', index=False)
    pd.DataFrame({'model': ['other', 'proposed', 'arm'], 'in_comparison': [True, True, False]}
                 ).to_csv(test / 'metrics.csv', index=False)
    pd.DataFrame({'model': ['other', 'proposed'], 'significant': ['N', 'reference']}
                 ).to_csv(test / 'stats' / 'auroc_comparison.csv', index=False)
    return str(root)


class ConfusionRowsTests(unittest.TestCase):
    def test_rows_are_the_reference_class_and_columns_the_prediction(self):
        with tempfile.TemporaryDirectory() as root:
            models, proposed, predictions = plots.load_experiment(write_experiment(root))
        self.assertEqual((models, proposed), (['other', 'proposed'], 'proposed'))
        counts = plots.confusion(predictions, 'proposed')
        self.assertEqual(counts.tolist(), [[2, 1, 0], [1, 2, 1], [0, 1, 4]])
        rows = plots.confusion_rows(predictions, models).query("model == 'proposed'")
        self.assertEqual(rows['count'].tolist(), [2, 1, 0, 1, 2, 1, 0, 1, 4])
        self.assertAlmostEqual(rows['row_percent'].iloc[0], 100 * 2 / 3)
        self.assertEqual(rows.groupby('reference', sort=False)['count'].sum().tolist(), [3, 4, 5])

    def test_both_figures_and_the_count_table_are_written_without_case_identifiers(self):
        with tempfile.TemporaryDirectory() as root:
            output_dir = plots.run(write_experiment(root))
            written = sorted(os.listdir(output_dir))
            self.assertEqual(written, ['confusion_matrices.csv', 'figure_3.pdf', 'figure_3.png',
                                       'supplementary_figure_2.pdf', 'supplementary_figure_2.png'])
            table = pd.read_csv(os.path.join(output_dir, 'confusion_matrices.csv'))
            self.assertEqual(set(table['model']), {'other', 'proposed'})
            self.assertNotIn('case_id', table.columns)


if __name__ == '__main__':
    unittest.main()
