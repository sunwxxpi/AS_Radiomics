"""Proposed 의 stage 1 held-out 출력 위에서 불일치에 따라 계수가 달라지는 stage 2 의 `C` 를 development 5-fold 로 고르고, Proposed 와 견준다.

후보는 Proposed 와 같은 `C` 격자이고 같은 규칙(fold 평균 macro-AUROC, 동률이면 앞선 후보)으로 고른다.
비교 대상인 Proposed 는 `evaluate_gated_stacking.py` 가 고른 입력 묶음과 `C` 를 그대로 같은 fold 에 다시 맞춘 것이다.
`--test` 를 주면 고른 후보를 development 전부로 맞춰 refit 망의 test 출력에 건다.
"""

import argparse
import datetime
import os
import sys
import traceback

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from evaluate_gated_stacking import PROPOSED_NAME, RUN_SETTINGS_CSV_NAME
from evaluate_ordinal_stacking import comparison_row
from gated_models.adaptive_stacking import HEAD_KEYS, AdaptiveStack, adaptive_cross_fit, modality_disagreement
from gated_models.stacking import (C_ORDER, STAGE1_HEAD_NAME, cross_fit, extra_streams, fit_and_predict,
                                   head_predictions, load_stage1_outputs, select_candidate, stack_inputs)
from predict_gated_stacking import check_stage1, load_test_outputs
from stats.metrics import CLASS_LABELS
from train_gated_end_to_end import save_test_predictions
from trainer.branches import load_fold_assignment
from trainer.development_cv import fold_metric_rows, pooled
from utils.logger import close_logging, setup_logging

ADAPTIVE_NAME = 'AdaptiveStacking'
DISAGREEMENT_PERCENTILES = (10, 50, 90)
FOLD_METRICS_CSV_NAME = 'fold_metrics.csv'
SELECTION_CSV_NAME = 'selection.csv'
COEFFICIENTS_CSV_NAME = 'coefficients.csv'
COMPARISON_CSV_NAME = 'development_comparison.csv'
DEVELOPMENT_PROBS_CSV_NAME = 'development_probabilities.csv'
TEST_COMPARISON_CSV_NAME = 'test_comparison.csv'
SETTINGS_CSV_NAME = 'adaptive_settings.csv'


def parse_args():
    parser = argparse.ArgumentParser(description='불일치에 따라 계수가 달라지는 stage 2 의 선택 (development 5-fold) 과 test 추론')
    parser.add_argument('--stage2-dir', required=True, help='evaluate_gated_stacking.py 의 출력 디렉토리')
    parser.add_argument('--fold-assignment', default=None,
                        help='development 의 fold 배정 CSV (기본: DL 가중치 디렉토리의 cls_fold_assignment.csv)')
    parser.add_argument('--test', action='store_true', help='고른 후보를 refit 망의 test 출력에 건다')
    parser.add_argument('--output-dir', default=None, help='기본: <stage2-dir> 옆의 stage2_adaptive')
    return parser.parse_args()


def candidate_name(regularization):
    return f'Adaptive(C={regularization:g})'


def coefficient_table(stack, disagreement):
    """development 불일치의 백분위마다 그 환자에게 걸리는 계수. 행은 (백분위, 출력 등급), 열은 세 헤드의 등급별 log-확률 칸과 절편."""
    columns = [f'{head}_{label}' for head in HEAD_KEYS for label in CLASS_LABELS]
    tables = []
    for percentile in DISAGREEMENT_PERCENTILES:
        value = float(np.percentile(disagreement, percentile))
        weight, bias = stack.coefficients_at(value)
        table = pd.DataFrame(weight, columns=columns)
        table.insert(0, 'output', list(CLASS_LABELS))
        table.insert(0, 'disagreement', value)
        table.insert(0, 'disagreement_percentile', percentile)
        table['intercept'] = bias
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def run(args, output_dir):
    settings = pd.read_csv(os.path.join(args.stage2_dir, RUN_SETTINGS_CSV_NAME)).iloc[0]
    stage1_dir, proposed_input, proposed_c = settings['stage1_dir'], settings['input_set'], float(settings['C'])
    check_stage1(stage1_dir, settings['features_sha256'])
    development = load_stage1_outputs(stage1_dir, load_fold_assignment(args.fold_assignment))
    print(f"  stage 1 {stage1_dir} · development {len(development['y'])}행 · Proposed {proposed_input} C={proposed_c:g}")

    rows, predictions, candidates = [], {}, []
    for regularization in C_ORDER:
        name = candidate_name(regularization)
        predictions[name] = adaptive_cross_fit(development, regularization)
        rows += fold_metric_rows(name, predictions[name])
        candidates.append({'model': name, 'C': regularization})
    selection, chosen = select_candidate(rows, pd.DataFrame(candidates))
    selection.to_csv(os.path.join(output_dir, SELECTION_CSV_NAME), index=False)
    print(selection[['model', 'accuracy_mean', 'macro_f1_mean', 'macro_auroc_mean', 'selected']].to_string(index=False))

    references = {
        STAGE1_HEAD_NAME: head_predictions(development),
        PROPOSED_NAME: cross_fit(stack_inputs(development['head'], extra_streams(development, proposed_input)),
                                 development['y'], development['folds'], development['case_ids'], proposed_c),
        ADAPTIVE_NAME: predictions[chosen['model']],
    }
    reference_rows = [row for name, fold_predictions in references.items()
                      for row in fold_metric_rows(name, fold_predictions)]
    pd.DataFrame(rows + reference_rows).to_csv(os.path.join(output_dir, FOLD_METRICS_CSV_NAME), index=False)

    fold_auroc = pd.DataFrame(reference_rows).pivot(index='fold', columns='model', values='macro_auroc')
    comparison = []
    for name, fold_predictions in references.items():
        _, _, y_true, y_proba = pooled(fold_predictions)
        delta = fold_auroc[name] - fold_auroc[PROPOSED_NAME]
        comparison.append({**comparison_row(name, y_true, y_proba),
                           'fold_auroc_mean': float(fold_auroc[name].mean()),
                           'fold_auroc_delta_vs_proposed': float(delta.mean()),
                           'folds_ahead_of_proposed': int((delta > 0).sum())})
    comparison = pd.DataFrame(comparison)
    comparison.to_csv(os.path.join(output_dir, COMPARISON_CSV_NAME), index=False)
    print("\n  development (pooled held-out)")
    print(comparison.to_string(index=False, float_format='%.3f'))

    case_ids, folds, y_true, y_proba = pooled(predictions[chosen['model']])
    frame = pd.DataFrame({'case_id': case_ids, 'fold': folds, 'true_label': [CLASS_LABELS[i] for i in y_true]})
    for index, label in enumerate(CLASS_LABELS):
        frame[f'{ADAPTIVE_NAME}_proba_{label}'] = y_proba[:, index]
    frame.sort_values('case_id').to_csv(os.path.join(output_dir, DEVELOPMENT_PROBS_CSV_NAME), index=False)

    regularization = float(chosen['C'])
    final = AdaptiveStack(regularization).fit(development)
    disagreement = modality_disagreement(development)
    coefficients = coefficient_table(final, disagreement)
    coefficients.to_csv(os.path.join(output_dir, COEFFICIENTS_CSV_NAME), index=False)
    pd.DataFrame([{'stage2_dir': os.path.abspath(args.stage2_dir), 'stage1_dir': stage1_dir, 'C': regularization,
                   'disagreement_mean': float(disagreement.mean()), 'disagreement_sd': float(disagreement.std())}]).to_csv(
        os.path.join(output_dir, SETTINGS_CSV_NAME), index=False)
    print(f"\n  고른 후보를 development 전부로 맞춘 계수 (C={regularization:g}), 불일치 백분위별")
    print(coefficients.to_string(index=False, float_format='%.3f'))

    if not args.test:
        return comparison

    target = load_test_outputs(stage1_dir)
    adaptive = final.predict_proba(target)
    proposed = fit_and_predict(development, target, proposed_input, proposed_c)
    test_dir = os.path.join(output_dir, 'test')
    os.makedirs(test_dir, exist_ok=True)
    save_test_predictions(test_dir, target['case_ids'], target['y'], adaptive, model_name=ADAPTIVE_NAME)
    test_comparison = pd.DataFrame([comparison_row(STAGE1_HEAD_NAME, target['y'], target['head']),
                                    comparison_row(PROPOSED_NAME, target['y'], proposed),
                                    comparison_row(ADAPTIVE_NAME, target['y'], adaptive)])
    test_comparison.to_csv(os.path.join(test_dir, TEST_COMPARISON_CSV_NAME), index=False)
    print(f"\n  test {len(target['y'])}행")
    print(test_comparison.to_string(index=False, float_format='%.3f'))
    return test_comparison


def main():
    args = parse_args()
    output_dir = args.output_dir or os.path.join(os.path.dirname(os.path.abspath(args.stage2_dir)), 'stage2_adaptive')
    log_dir = os.path.join(output_dir, 'logs', datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    os.makedirs(log_dir, exist_ok=True)
    setup_logging(log_dir)

    try:
        print("--- 불일치 적응 stage 2 시작 ---")
        print(f"  출력: {output_dir}")
        run(args, output_dir)
        print("\n--- 불일치 적응 stage 2 완료 ---")
    except Exception as error:
        print(f"오류 발생: {error}")
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        close_logging()


if __name__ == '__main__':
    main()
