"""고른 gated stage 1 의 held-out 출력 위에서 stage 2 stacking 의 입력 묶음과 `C` 를 development 5-fold 로 고른다.

후보는 입력 묶음 2개 × `C` 5개이고 fold 평균 macro-AUROC 로 고른다. 동률이면 앞선 후보다.
gate-off 대조에는 고른 입력 묶음을 그대로 주고 `C` 만 같은 규칙으로 따로 고른다 — 대조도 같은 절차로 맞춰야 gate 의 몫만 남는다.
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
from gated_models.end_to_end import FOLD_EPOCHS_CSV_NAME
from gated_models.stacking import (INPUT_SETS, STAGE1_HEAD_NAME, evaluate_candidates, head_predictions,
                                   load_stage1_outputs, select_candidate)
from stats.metrics import CLASS_LABELS
from trainer.branches import (apply_branch_settings, classifier_label, default_features_path, file_sha256,
                              get_branch, load_features, load_fold_assignment)
from trainer.development_cv import FOLD_METRICS, cross_validate, fold_metric_rows, pooled
from utils.logger import close_logging, setup_logging

ARMS = ('gated', 'gate_off')
PROPOSED_NAME = 'GatedStacking'
PROBABILITY_COLUMNS = ('case_id', 'fold', 'true_label', *(f'{PROPOSED_NAME}_proba_{label}' for label in CLASS_LABELS))

FOLD_METRICS_CSV_NAME = 'fold_metrics.csv'
SELECTION_CSV_NAME = 'selection.csv'
GATE_OFF_SELECTION_CSV_NAME = 'gate_off_selection.csv'
GATE_ABLATION_CSV_NAME = 'gate_ablation.csv'
RUN_SETTINGS_CSV_NAME = 'run_settings.csv'
DEVELOPMENT_PROBS_CSV_NAMES = {'gated': 'development_probabilities.csv',
                               'gate_off': 'gate_off_development_probabilities.csv'}


def parse_args():
    parser = argparse.ArgumentParser(description='gated stage 2 stacking 의 입력 묶음과 C 선택 (development 5-fold)')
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
    """stage 1 이 학습한 그 특징 CSV 인지 본다. 다른 CSV 의 radiomics 로 Radiomics-only 를 돌리면 두 흐름이 다른 입력 위의 것이다."""
    recorded = set(pd.read_csv(os.path.join(directory, FOLD_EPOCHS_CSV_NAME))['features_sha256'])
    actual = file_sha256(features_path)
    if recorded != {actual}:
        raise RuntimeError(f"{directory} 는 다른 특징 CSV 로 학습했다 (기록 {sorted(recorded)} · 이번 {actual})")


def radiomics_only_probabilities(features_path, mode, fold_of_case, outputs):
    """고른 Radiomics-only 분류기의 같은 5-fold held-out 확률을 `outputs` 의 행 순서로."""
    spec = get_branch('radiomics')
    apply_branch_settings(spec, mode)
    features_df = load_features(features_path, spec)
    development_df = features_df[features_df['data_source'] == 'train'].reset_index(drop=True)
    name = spec.classifiers[0]
    case_ids, folds, y_true, y_proba = pooled(cross_validate(development_df, fold_of_case, [name])[name])
    if not (np.array_equal(case_ids, outputs['case_ids']) and np.array_equal(folds, outputs['folds'])
            and np.array_equal(y_true, outputs['y'])):
        raise RuntimeError("Radiomics-only 의 held-out 행이 stage 1 의 것과 케이스 · fold · 라벨에서 다르다")
    return y_proba


def probability_frame(predictions):
    case_ids, folds, y_true, y_proba = pooled(predictions)
    return pd.DataFrame(dict(zip(PROBABILITY_COLUMNS, (case_ids, folds, [CLASS_LABELS[index] for index in y_true],
                                                       *y_proba.T))))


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
    radiomics_only = radiomics_only_probabilities(args.features, args.mode, fold_of_case, outputs['gated'])

    rows_of_arm, chosen_of_arm = {}, {}
    rows, predictions, candidates = evaluate_candidates(outputs['gated'], INPUT_SETS, radiomics_only)
    selection, chosen = select_candidate(rows, candidates)
    selection.to_csv(os.path.join(output_dir, SELECTION_CSV_NAME), index=False)
    print_table("stage 2 후보 (fold held-out macro-AUROC)", selection)
    rows_of_arm['gated'] = fold_metric_rows(STAGE1_HEAD_NAME, head_predictions(outputs['gated'])) + rows
    chosen_of_arm['gated'] = chosen['model']
    probability_frame(predictions[chosen['model']]).to_csv(
        os.path.join(output_dir, DEVELOPMENT_PROBS_CSV_NAMES['gated']), index=False)
    head_mean = pd.DataFrame(rows_of_arm['gated']).query('model == @STAGE1_HEAD_NAME')['macro_auroc'].mean()
    print(f"  고른 stage 2: 입력 {chosen['input_set']} · C={chosen['C']:g} "
          f"(macro-AUROC {chosen['macro_auroc_mean']:.4f}, 같은 fold 의 stage 1 헤드 {head_mean:.4f})")

    if 'gate_off' in outputs:
        rows, predictions, candidates = evaluate_candidates(outputs['gate_off'], [chosen['input_set']], radiomics_only)
        gate_off_selection, gate_off_chosen = select_candidate(rows, candidates)
        gate_off_selection.to_csv(os.path.join(output_dir, GATE_OFF_SELECTION_CSV_NAME), index=False)
        print_table("gate-off 의 stage 2 후보", gate_off_selection)
        rows_of_arm['gate_off'] = fold_metric_rows(STAGE1_HEAD_NAME, head_predictions(outputs['gate_off'])) + rows
        chosen_of_arm['gate_off'] = gate_off_chosen['model']
        probability_frame(predictions[gate_off_chosen['model']]).to_csv(
            os.path.join(output_dir, DEVELOPMENT_PROBS_CSV_NAMES['gate_off']), index=False)
        ablation = ablation_table(rows_of_arm, chosen_of_arm)
        ablation.to_csv(os.path.join(output_dir, GATE_ABLATION_CSV_NAME), index=False)
        print_table("gate ablation (gated − gate-off, fold 짝)", ablation[
            ['stage', 'macro_auroc_gated', 'macro_auroc_gate_off', 'macro_auroc_delta_mean', 'macro_auroc_delta_sd',
             'macro_auroc_folds_gated_ahead']])

    pd.concat([pd.DataFrame(rows).assign(arm=arm) for arm, rows in rows_of_arm.items()], ignore_index=True)[
        ['arm', 'model', 'fold', 'n', *FOLD_METRICS]].to_csv(os.path.join(output_dir, FOLD_METRICS_CSV_NAME), index=False)
    pd.DataFrame([{
        'stage1_dir': os.path.abspath(args.stage1_dir),
        'gate_off_dir': os.path.abspath(args.gate_off_dir) if args.gate_off_dir else '',
        'features': os.path.abspath(args.features),
        'features_sha256': file_sha256(args.features),
        'radiomics_classifier': classifier_label(get_branch('radiomics')),
        'input_set': chosen['input_set'],
        'C': chosen['C'],
        'gate_off_C': gate_off_chosen['C'] if 'gate_off' in outputs else '',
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
