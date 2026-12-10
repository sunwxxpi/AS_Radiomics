"""Proposed 의 stage 1 held-out 출력 위에서 group lasso stage 2 의 벌점 세기를 development 5-fold 로 고르고, Proposed 와 견준다.

후보는 벌점 세기 6개이고 Proposed 와 같은 규칙(fold 평균 macro-AUROC, 동률이면 앞선 후보)으로 고른다.
비교 대상인 Proposed 는 `evaluate_gated_stacking.py` 가 고른 입력 묶음과 `C` 를 그대로 같은 fold 에 다시 맞춘 것이다.
`--test` 를 주면 고른 후보를 development 전부로 맞춰 refit 망의 test 출력에 건다.
`--raw-radiomics` 는 세 헤드의 log-확률 뒤에 radiomics 원본 특징을 특징 하나에 묶음 하나로 붙여, 융합 헤드가 못 쓴 정보를 가진 특징을 lasso 가 고르게 한다.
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
from gated_models.group_anchored import RAW_KEY, STACK_GROUPS, STRENGTH_ORDER, GroupStack
from gated_models.stacking import (STAGE1_HEAD_NAME, cross_fit, extra_streams, fit_and_predict, head_predictions,
                                   load_stage1_outputs, select_candidate, select_rows, stack_inputs)
from predict_gated_stacking import check_stage1, load_test_outputs
from stats.metrics import CLASS_LABELS
from train_gated_end_to_end import save_test_predictions
from trainer.branches import load_fold_assignment, radiomics_columns
from trainer.development_cv import FoldPrediction, fold_metric_rows, pooled
from utils.logger import close_logging, setup_logging

GROUP_LASSO_NAME = 'GroupLassoStacking'
ALL_DEVELOPMENT = 'all'
FOLD_METRICS_CSV_NAME = 'fold_metrics.csv'
SELECTION_CSV_NAME = 'selection.csv'
GROUP_NORMS_CSV_NAME = 'group_norms.csv'
COEFFICIENTS_CSV_NAME = 'coefficients.csv'
SELECTED_FEATURES_CSV_NAME = 'selected_features.csv'
COMPARISON_CSV_NAME = 'development_comparison.csv'
DEVELOPMENT_PROBS_CSV_NAME = 'development_probabilities.csv'
TEST_COMPARISON_CSV_NAME = 'test_comparison.csv'
SETTINGS_CSV_NAME = 'group_lasso_settings.csv'


def parse_args():
    parser = argparse.ArgumentParser(description='group lasso stage 2 의 선택 (development 5-fold) 과 test 추론')
    parser.add_argument('--stage2-dir', required=True, help='evaluate_gated_stacking.py 의 출력 디렉토리')
    parser.add_argument('--fold-assignment', default=None,
                        help='development 의 fold 배정 CSV (기본: DL 가중치 디렉토리의 cls_fold_assignment.csv)')
    parser.add_argument('--test', action='store_true', help='고른 후보를 refit 망의 test 출력에 건다')
    parser.add_argument('--raw-radiomics', action='store_true',
                        help='radiomics 원본 특징을 특징 하나에 묶음 하나로 stage 2 입력에 붙인다')
    parser.add_argument('--output-dir', default=None,
                        help='기본: <stage2-dir> 옆의 stage2_group_lasso (--raw-radiomics 면 stage2_group_lasso_raw)')
    return parser.parse_args()


def candidate_name(strength):
    return f'GroupLasso(strength={strength:g})'


def attach_raw(outputs, features, columns):
    """`outputs` 의 케이스 순서대로 원본 특징 행렬을 붙인다."""
    absent = sorted(set(outputs['case_ids']) - set(features.index))
    if absent:
        raise RuntimeError(f"특징 CSV 에 stage 1 출력의 케이스 {len(absent)}건이 없다")
    raw = features.loc[outputs['case_ids'], columns].to_numpy(dtype=float)
    if not np.all(np.isfinite(raw)):
        raise ValueError("원본 특징에 유한하지 않은 값이 있다")
    return {**outputs, RAW_KEY: raw}


def group_norm_row(name, fold, model, raw_names):
    """묶음별 벗어남의 norm. 원본 특징은 0 이 아닌 개수만 따로 센다."""
    norms = dict(zip([*STACK_GROUPS[:-1], *raw_names, STACK_GROUPS[-1]], model.group_norms_))
    return {'model': name, 'fold': fold, **{group: norms[group] for group in STACK_GROUPS},
            'active_groups': ' + '.join(group for group in STACK_GROUPS if norms[group] > 0),
            'raw_selected': sum(norms[feature] > 0 for feature in raw_names),
            **{feature: norms[feature] for feature in raw_names}}


def group_cross_fit(outputs, strength, raw_names):
    """fold 마다 나머지 fold 로 맞춰 그 fold 를 예측한다. `(fold 예측, fold 별 묶음 norm 행)` 을 돌려준다."""
    predictions, norm_rows = [], []
    for fold in sorted(set(outputs['folds'].tolist())):
        held_out = outputs['folds'] == fold
        target = select_rows(outputs, held_out)
        stack = GroupStack(strength).fit(select_rows(outputs, ~held_out))
        predictions.append(FoldPrediction(fold, target['case_ids'], target['y'], stack.predict_proba(target)))
        norm_rows.append(group_norm_row(candidate_name(strength), fold, stack.model, raw_names))
    return predictions, norm_rows


def coefficient_table(model, raw_names):
    """행은 출력 등급, 열은 입력 헤드의 등급별 log-확률 칸 · 표준화한 원본 특징 · 절편."""
    columns = [f'{group}_{label}' for group in STACK_GROUPS[:-1] for label in CLASS_LABELS] + list(raw_names)
    table = pd.DataFrame(model.coef_, index=list(CLASS_LABELS), columns=columns)
    table[STACK_GROUPS[-1]] = model.intercept_
    table.index.name = 'output'
    return table


def selected_feature_table(norms, chosen_name, raw_names):
    """고른 후보에서 0 이 아닌 원본 특징. development 전부로 맞춘 norm 과, 그 특징이 남은 fold 수."""
    chosen = norms[norms['model'] == chosen_name]
    full = chosen[chosen['fold'] == ALL_DEVELOPMENT].iloc[0]
    folds = chosen[chosen['fold'] != ALL_DEVELOPMENT]
    rows = [{'feature': feature, 'norm': float(full[feature]), 'folds_selected': int((folds[feature] > 0).sum())}
            for feature in raw_names if full[feature] > 0 or (folds[feature] > 0).any()]
    return pd.DataFrame(rows, columns=['feature', 'norm', 'folds_selected']).sort_values('norm', ascending=False)


def run(args, output_dir):
    settings = pd.read_csv(os.path.join(args.stage2_dir, RUN_SETTINGS_CSV_NAME)).iloc[0]
    stage1_dir, proposed_input, proposed_c = settings['stage1_dir'], settings['input_set'], float(settings['C'])
    check_stage1(stage1_dir, settings['features_sha256'])
    development = load_stage1_outputs(stage1_dir, load_fold_assignment(args.fold_assignment))
    print(f"  stage 1 {stage1_dir} · development {len(development['y'])}행 · Proposed {proposed_input} C={proposed_c:g}")
    raw_names, features = [], None
    if args.raw_radiomics:
        features = pd.read_csv(settings['features']).set_index('case_id')
        raw_names = radiomics_columns(features.reset_index())
        development = attach_raw(development, features, raw_names)
        print(f"  radiomics 원본 특징 {len(raw_names)}개를 붙인다")

    rows, predictions, candidates, norm_rows = [], {}, [], []
    for strength in STRENGTH_ORDER:
        name = candidate_name(strength)
        predictions[name], fold_norms = group_cross_fit(development, strength, raw_names)
        rows += fold_metric_rows(name, predictions[name])
        norm_rows += fold_norms
        norm_rows.append(group_norm_row(name, ALL_DEVELOPMENT, GroupStack(strength).fit(development).model, raw_names))
        candidates.append({'model': name, 'strength': strength})
    selection, chosen = select_candidate(rows, pd.DataFrame(candidates))
    selection.to_csv(os.path.join(output_dir, SELECTION_CSV_NAME), index=False)
    norms = pd.DataFrame(norm_rows)
    norms.to_csv(os.path.join(output_dir, GROUP_NORMS_CSV_NAME), index=False)
    print(selection[['model', 'accuracy_mean', 'macro_f1_mean', 'macro_auroc_mean', 'selected']].to_string(index=False))
    print("\n  묶음별 벗어남의 norm")
    print(norms.drop(columns=raw_names).to_string(index=False, float_format='%.3f'))

    references = {
        STAGE1_HEAD_NAME: head_predictions(development),
        PROPOSED_NAME: cross_fit(stack_inputs(development['head'], extra_streams(development, proposed_input)),
                                 development['y'], development['folds'], development['case_ids'], proposed_c),
        GROUP_LASSO_NAME: predictions[chosen['model']],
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
        frame[f'{GROUP_LASSO_NAME}_proba_{label}'] = y_proba[:, index]
    frame.sort_values('case_id').to_csv(os.path.join(output_dir, DEVELOPMENT_PROBS_CSV_NAME), index=False)

    strength = float(chosen['strength'])
    final = GroupStack(strength).fit(development)
    coefficients = coefficient_table(final.model, raw_names)
    coefficients.to_csv(os.path.join(output_dir, COEFFICIENTS_CSV_NAME))
    pd.DataFrame([{'stage2_dir': os.path.abspath(args.stage2_dir), 'stage1_dir': stage1_dir,
                   'raw_radiomics': args.raw_radiomics, 'strength': strength, 'penalty': final.model.penalty_}]).to_csv(
        os.path.join(output_dir, SETTINGS_CSV_NAME), index=False)
    print(f"\n  고른 후보를 development 전부로 맞춘 계수 (strength={strength:g})")
    print(coefficients.drop(columns=raw_names).to_string(float_format='%.3f'))
    if raw_names:
        selected = selected_feature_table(norms, chosen['model'], raw_names)
        selected.to_csv(os.path.join(output_dir, SELECTED_FEATURES_CSV_NAME), index=False)
        print("\n  고른 후보에서 남은 radiomics 원본 특징")
        print(selected.to_string(index=False, float_format='%.3f'))

    if not args.test:
        return comparison

    target = load_test_outputs(stage1_dir)
    if raw_names:
        target = attach_raw(target, features, raw_names)
    group_lasso = final.predict_proba(target)
    proposed = fit_and_predict(development, target, proposed_input, proposed_c)
    test_dir = os.path.join(output_dir, 'test')
    os.makedirs(test_dir, exist_ok=True)
    save_test_predictions(test_dir, target['case_ids'], target['y'], group_lasso, model_name=GROUP_LASSO_NAME)
    test_comparison = pd.DataFrame([comparison_row(STAGE1_HEAD_NAME, target['y'], target['head']),
                                    comparison_row(PROPOSED_NAME, target['y'], proposed),
                                    comparison_row(GROUP_LASSO_NAME, target['y'], group_lasso)])
    test_comparison.to_csv(os.path.join(test_dir, TEST_COMPARISON_CSV_NAME), index=False)
    print(f"\n  test {len(target['y'])}행")
    print(test_comparison.to_string(index=False, float_format='%.3f'))
    return test_comparison


def main():
    args = parse_args()
    output_dir = args.output_dir or os.path.join(os.path.dirname(os.path.abspath(args.stage2_dir)),
                                                 'stage2_group_lasso_raw' if args.raw_radiomics else 'stage2_group_lasso')
    log_dir = os.path.join(output_dir, 'logs', datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    os.makedirs(log_dir, exist_ok=True)
    setup_logging(log_dir)

    try:
        print("--- group lasso stage 2 시작 ---")
        print(f"  출력: {output_dir}")
        run(args, output_dir)
        print("\n--- group lasso stage 2 완료 ---")
    except Exception as error:
        print(f"오류 발생: {error}")
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        close_logging()


if __name__ == '__main__':
    main()
