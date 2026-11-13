"""집계된 test 예측에서 제안 모델의 confusion matrix (Figure 3) 와 비교 모델 전부의 confusion matrix (Supplementary Figure 2) 를 그린다.

`collect_results.py` 가 실험 디렉토리에 쓴 표만 읽는다. 패널은 `metrics.csv` 의 비교 갈래 순서이고, 색은 행 비율이라 패널이 눈금 하나를 같이 쓴다.
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from stats.metrics import CLASS_LABELS, confusion_counts

DISPLAY_LABELS = ('Normal', 'Non-severe AS', 'Severe AS')
FIGURES_DIR_NAME = 'figures'
COUNTS_CSV_NAME = 'confusion_matrices.csv'
PANEL_COLUMNS = 3
# 이 비율을 넘는 칸은 바탕이 어두워 글자를 흰색으로 쓴다.
DARK_CELL_PERCENT = 55


def load_experiment(experiment_dir):
    """`(비교 갈래 이름들, 제안 모델 이름, 예측 표)`. 제안 모델은 Δ 표에서 기준으로 적힌 갈래다."""
    test = os.path.join(experiment_dir, 'test')
    metrics = pd.read_csv(os.path.join(test, 'metrics.csv'))
    comparison = pd.read_csv(os.path.join(test, 'stats', 'auroc_comparison.csv'))
    models = metrics.loc[metrics['in_comparison'], 'model'].tolist()
    proposed = comparison.loc[comparison['significant'] == 'reference', 'model'].tolist()
    if len(proposed) != 1 or proposed[0] not in models:
        raise ValueError(f"제안 모델을 하나로 정할 수 없다: {proposed}")
    return models, proposed[0], pd.read_csv(os.path.join(test, 'predictions.csv'))


def confusion(predictions, model):
    """행이 정답, 열이 예측인 3×3 건수."""
    index = {label: position for position, label in enumerate(CLASS_LABELS)}
    return confusion_counts(predictions['true_label'].map(index).to_numpy(), predictions[model].map(index).to_numpy())


def confusion_rows(predictions, models):
    rows = []
    for model in models:
        counts = confusion(predictions, model)
        percents = 100 * counts / counts.sum(axis=1, keepdims=True)
        for reference in range(len(CLASS_LABELS)):
            for predicted in range(len(CLASS_LABELS)):
                rows.append({'model': model, 'reference': CLASS_LABELS[reference], 'predicted': CLASS_LABELS[predicted],
                             'count': int(counts[reference, predicted]),
                             'row_percent': float(percents[reference, predicted])})
    return pd.DataFrame(rows)


def draw_panel(axis, counts, title=None):
    percents = 100 * counts / counts.sum(axis=1, keepdims=True)
    image = axis.imshow(percents, cmap='Blues', vmin=0, vmax=100)
    for reference in range(len(CLASS_LABELS)):
        for predicted in range(len(CLASS_LABELS)):
            axis.text(predicted, reference, f'{counts[reference, predicted]}\n({percents[reference, predicted]:.1f}%)',
                      ha='center', va='center', fontsize=9,
                      color='white' if percents[reference, predicted] > DARK_CELL_PERCENT else '#1a1a1a')
    axis.set_xticks(range(len(CLASS_LABELS)), DISPLAY_LABELS, fontsize=8)
    axis.set_yticks(range(len(CLASS_LABELS)), DISPLAY_LABELS, fontsize=8, rotation=90, va='center')
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    if title:
        axis.set_title(title, fontsize=10)
    return image


def save(figure, output_dir, stem):
    for extension in ('png', 'pdf'):
        figure.savefig(os.path.join(output_dir, f'{stem}.{extension}'), dpi=300, bbox_inches='tight')
    plt.close(figure)


def colorbar(figure, image, axes):
    bar = figure.colorbar(image, ax=axes, fraction=0.035, pad=0.03)
    bar.set_label('Row percentage (%)', fontsize=9)
    bar.outline.set_visible(False)


def plot_single(predictions, model, output_dir):
    figure, axis = plt.subplots(figsize=(4.6, 3.8), constrained_layout=True)
    image = draw_panel(axis, confusion(predictions, model))
    axis.set_xlabel('Predicted class', fontsize=9)
    axis.set_ylabel('TTE-based reference class', fontsize=9)
    colorbar(figure, image, axis)
    save(figure, output_dir, 'figure_3')


def plot_all(predictions, models, output_dir):
    rows = int(np.ceil(len(models) / PANEL_COLUMNS))
    figure, axes = plt.subplots(rows, PANEL_COLUMNS, figsize=(3.7 * PANEL_COLUMNS + 0.8, 3.5 * rows),
                                constrained_layout=True, squeeze=False)
    for axis, model in zip(axes.flat, models):
        image = draw_panel(axis, confusion(predictions, model), title=model)
    for axis in axes.flat[len(models):]:
        axis.set_visible(False)
    figure.supxlabel('Predicted class', fontsize=10)
    figure.supylabel('TTE-based reference class', fontsize=10)
    colorbar(figure, image, axes)
    save(figure, output_dir, 'supplementary_figure_2')


def run(experiment_dir):
    models, proposed, predictions = load_experiment(experiment_dir)
    output_dir = os.path.join(experiment_dir, FIGURES_DIR_NAME)
    os.makedirs(output_dir, exist_ok=True)
    confusion_rows(predictions, models).to_csv(os.path.join(output_dir, COUNTS_CSV_NAME), index=False)
    plot_single(predictions, proposed, output_dir)
    plot_all(predictions, models, output_dir)
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir', required=True, help='collect_results.py 가 쓴 실험 디렉토리')
    args = parser.parse_args()
    print(f"저장: {run(args.experiment_dir)}")


if __name__ == '__main__':
    main()
