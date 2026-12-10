"""고른 gated stage 1 의 held-out 출력 위에서 stage 2 stacking 의 `C` 를 development 5-fold 로 고른다.

stage 2 는 세 헤드의 log-확률 위에서 두 modality 헤드의 불일치에 따라 계수가 달라지는 stacking 이다.
후보는 `C` 5개이고 fold 평균 macro-AUROC 로 고른다. 동률이면 앞선 후보다.
gate-off 대조와, 계수를 불일치와 무관하게 둔 고정 계수 대조도 `C` 를 같은 규칙으로 따로 고른다 — 대조도 같은 절차로 맞춰야 그 요소의 몫만 남는다.
학습 행의 입력은 평가 fold 를 학습에 쓴 fold 모델의 held-out 출력이라, 여기서 나온 값은 조금 낙관적이다.
test 는 읽지 않는다.
"""

import argparse
import datetime
import os
import sys
import traceback

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from gated_models.adaptive_stacking import (HEAD_KEYS, AdaptiveStack, evaluate_adaptive_candidates,
                                            modality_disagreement)
from gated_models.end_to_end import FOLD_EPOCHS_CSV_NAME
from gated_models.stacking import (STAGE1_HEAD_NAME, evaluate_candidates, head_predictions, load_stage1_outputs,
                                   select_candidate)
from stats.metrics import CLASS_LABELS
from trainer.branches import default_features_path, file_sha256, load_fold_assignment
from trainer.development_cv import FOLD_METRICS, fold_metric_rows, pooled
from utils.logger import close_logging, setup_logging

ARMS = ('gated', 'gate_off')
PROPOSED_NAME = 'GatedStacking'
FIXED_NAME = 'FixedStacking'
FIXED_INPUT_SET = 'network'
DISAGREEMENT_PERCENTILES = (10, 50, 90)

FOLD_METRICS_CSV_NAME = 'fold_metrics.csv'
SELECTION_CSV_NAME = 'selection.csv'
GATE_OFF_SELECTION_CSV_NAME = 'gate_off_selection.csv'
FIXED_SELECTION_CSV_NAME = 'fixed_selection.csv'
GATE_ABLATION_CSV_NAME = 'gate_ablation.csv'
COEFFICIENTS_CSV_NAME = 'coefficients.csv'
RUN_SETTINGS_CSV_NAME = 'run_settings.csv'
DEVELOPMENT_PROBS_CSV_NAMES = {'gated': 'development_probabilities.csv',
                               'gate_off': 'gate_off_development_probabilities.csv'}
FIXED_DEVELOPMENT_PROBS_CSV_NAME = 'fixed_development_probabilities.csv'


def parse_args():
    parser = argparse.ArgumentParser(description='gated stage 2 stacking 의 C 선택 (development 5-fold)')
    parser.add_argument('--stage1-dir', required=True,
                        help='고른 stage 1 설정의 train_gated_end_to_end.py 출력 디렉토리')
    parser.add_argument('--gate-off-dir', default=None, help='그 설정의 gate-off 대조 출력 디렉토리')
    parser.add_argument('--features', default=None,
                        help=f'stage 1 이 쓴 특징 CSV (기본: {default_features_path(Config.CLASSIFICATION_MODE)})')
    parser.add_argument('--mode', default=Config.CLASSIFICATION_MODE,
                        choices=Config.get_available_classification_modes())
    parser.add_argument('--fold-assignment', default=None,
                        help='development 의 fold 배정 CSV (기본: DL 가중치 디렉토리의 cls_fold_assignment.csv)')
    parser.add_argument('--output-dir', default=None, help='기본: <stage1-dir>/stage2')
    return parser.parse_args()


def check_features(directory, features_path):
    """stage 1 이 학습한 그 특징 CSV 인지 본다."""
    recorded = set(pd.read_csv(os.path.join(directory, FOLD_EPOCHS_CSV_NAME))['features_sha256'])
    actual = file_sha256(features_path)
    if recorded != {actual}:
        raise RuntimeError(f"{directory} 는 다른 특징 CSV 로 학습했다 (기록 {sorted(recorded)} · 이번 {actual})")


def probability_columns(name):
    return ('case_id', 'fold', 'true_label', *(f'{name}_proba_{label}' for label in CLASS_LABELS))


def probability_frame(predictions, name=PROPOSED_NAME):
    case_ids, folds, y_true, y_proba = pooled(predictions)
    return pd.DataFrame(dict(zip(probability_columns(name), (case_ids, folds, [CLASS_LABELS[index] for index in y_true],
                                                             *y_proba.T))))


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


def ablation_table(rows_of_arm, chosen_of_arm):
    """gate 를 켠 쪽과 끈 쪽을 stage 1 헤드와 stage 2 에서 fold 별로 짝지은 표."""
    table = []
    for stage, name_of_arm in (('stage 1', {arm: STAGE1_HEAD_NAME for arm in ARMS}), ('stage 2', chosen_of_arm)):
        by_arm = {arm: pd.DataFrame(rows_of_arm[arm]).query('model == @name').set_index('fold')
                  for arm, name in name_of_arm.items()}
        row = {'stage': stage, **{f'{arm}_model': name_of_arm[arm] for arm in ARMS}}
        for metric in FOLD_METRICS:
            delta = by_arm['gated'][metric] - by_arm['gate_off'][metric]
            row.update({f'{metric}_gated': by_arm['gated'][metric].mean(),
                        f'{metric}_gate_off': by_arm['gate_off'][metric].mean(),
                        f'{metric}_delta_mean': delta.mean(), f'{metric}_delta_sd': delta.std(ddof=1),
                        f'{metric}_folds_gated_ahead': int((delta > 0).sum())})
        table.append(row)
    return pd.DataFrame(table)


def print_table(title, table):
    print(f"\n--- {title} ---")
    print(table.to_string(index=False, float_format=lambda value: f'{value:.4f}'))


def run(args, output_dir):
    fold_of_case = load_fold_assignment(args.fold_assignment)
    directories = {'gated': args.stage1_dir}
    if args.gate_off_dir:
        directories['gate_off'] = args.gate_off_dir
    for directory in directories.values():
        check_features(directory, args.features)

    outputs = {arm: load_stage1_outputs(directory, fold_of_case) for arm, directory in directories.items()}
    print(f"  development {len(outputs['gated']['y'])}행 · stage 1: {args.stage1_dir}")

    rows_of_arm, chosen_of_arm, chosen_c = {}, {}, {}
    for arm, selection_name in zip(ARMS, (SELECTION_CSV_NAME, GATE_OFF_SELECTION_CSV_NAME)):
        if arm not in outputs:
            continue
        rows, predictions, candidates = evaluate_adaptive_candidates(outputs[arm])
        selection, chosen = select_candidate(rows, candidates)
        selection.to_csv(os.path.join(output_dir, selection_name), index=False)
        print_table(f"{arm} 의 stage 2 후보 (fold held-out macro-AUROC)", selection)
        rows_of_arm[arm] = fold_metric_rows(STAGE1_HEAD_NAME, head_predictions(outputs[arm])) + rows
        chosen_of_arm[arm], chosen_c[arm] = chosen['model'], float(chosen['C'])
        probability_frame(predictions[chosen['model']]).to_csv(
            os.path.join(output_dir, DEVELOPMENT_PROBS_CSV_NAMES[arm]), index=False)
    fold_auroc = pd.DataFrame(rows_of_arm['gated']).groupby('model')['macro_auroc'].mean()
    head_mean, chosen_mean = fold_auroc[STAGE1_HEAD_NAME], fold_auroc[chosen_of_arm['gated']]
    print(f"  고른 stage 2: C={chosen_c['gated']:g} (macro-AUROC {chosen_mean:.4f}, 같은 fold 의 stage 1 헤드 {head_mean:.4f})")

    rows, predictions, candidates = evaluate_candidates(outputs['gated'], [FIXED_INPUT_SET])
    fixed_selection, fixed_chosen = select_candidate(rows, candidates)
    fixed_selection.to_csv(os.path.join(output_dir, FIXED_SELECTION_CSV_NAME), index=False)
    print_table("고정 계수 대조의 stage 2 후보", fixed_selection)
    rows_of_arm['gated'] += rows
    probability_frame(predictions[fixed_chosen['model']], FIXED_NAME).to_csv(
        os.path.join(output_dir, FIXED_DEVELOPMENT_PROBS_CSV_NAME), index=False)

    if 'gate_off' in outputs:
        ablation = ablation_table(rows_of_arm, chosen_of_arm)
        ablation.to_csv(os.path.join(output_dir, GATE_ABLATION_CSV_NAME), index=False)
        print_table("gate ablation (gated − gate-off, fold 짝)", ablation[
            ['stage', 'macro_auroc_gated', 'macro_auroc_gate_off', 'macro_auroc_delta_mean', 'macro_auroc_delta_sd',
             'macro_auroc_folds_gated_ahead']])

    coefficients = coefficient_table(AdaptiveStack(chosen_c['gated']).fit(outputs['gated']),
                                     modality_disagreement(outputs['gated']))
    coefficients.to_csv(os.path.join(output_dir, COEFFICIENTS_CSV_NAME), index=False)
    print_table("고른 stage 2 를 development 전부로 맞춘 계수, 불일치 백분위별", coefficients)

    pd.concat([pd.DataFrame(rows).assign(arm=arm) for arm, rows in rows_of_arm.items()], ignore_index=True)[
        ['arm', 'model', 'fold', 'n', *FOLD_METRICS]].to_csv(os.path.join(output_dir, FOLD_METRICS_CSV_NAME), index=False)
    pd.DataFrame([{
        'stage1_dir': os.path.abspath(args.stage1_dir),
        'gate_off_dir': os.path.abspath(args.gate_off_dir) if args.gate_off_dir else '',
        'features': os.path.abspath(args.features),
        'features_sha256': file_sha256(args.features),
        'C': chosen_c['gated'],
        'gate_off_C': chosen_c.get('gate_off', ''),
        'fixed_C': float(fixed_chosen['C']),
    }]).to_csv(os.path.join(output_dir, RUN_SETTINGS_CSV_NAME), index=False)


def main():
    args = parse_args()
    args.features = args.features or default_features_path(args.mode)
    output_dir = args.output_dir or os.path.join(args.stage1_dir, 'stage2')
    # 다시 부르는 자리라, setup_logging 이 잘라 여는 log.txt 를 실행마다 새 디렉토리에 둔다.
    log_dir = os.path.join(output_dir, 'logs', datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    os.makedirs(log_dir, exist_ok=True)
    setup_logging(log_dir)

    try:
        print("--- gated stage 2 stacking 선택 시작 ---")
        print(f"  출력: {output_dir}")
        run(args, output_dir)
        print("\n--- gated stage 2 stacking 선택 완료 ---")
    except Exception as error:
        print(f"오류 발생: {error}")
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        close_logging()


if __name__ == '__main__':
    main()
