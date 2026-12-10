"""고른 stage 2 stacking 을 development held-out 출력 전부로 맞춰 refit 망의 test 출력에 건다.

`C` 는 `evaluate_gated_stacking.py` 가 남긴 설정에서 읽고 다시 고르지 않는다. `--arm gate_off` 는 그 출력의 대조 쪽을 같은 방식으로 낸다.
`--fixed-coefficients` 는 계수를 불일치와 무관하게 둔 대조를 그 대조의 `C` 로 낸다.
`--test-dir` 은 같은 fit 을 다른 팔(GT 마스크 팔)의 stage 1 test 출력에 건다. 팔마다 따로 맞추면 stage 2 가 달라져 두 팔의 짝비교가 깨진다.
`--check-folds` 는 test 를 읽지 않는다. fold 하나씩을 test 자리에 두고 이 경로가 선택 때 남긴 held-out 확률과 같은 값을 내는지 본다.
"""

import argparse
import datetime
import os
import sys
import traceback

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from evaluate_gated_stacking import (DEVELOPMENT_PROBS_CSV_NAMES, FIXED_DEVELOPMENT_PROBS_CSV_NAME, FIXED_INPUT_SET,
                                     FIXED_NAME, PROPOSED_NAME, RUN_SETTINGS_CSV_NAME)
from gated_models.adaptive_stacking import fit_and_predict_adaptive
from gated_models.end_to_end import (AUXILIARY_VALUE_COLUMNS, FOLD_EPOCHS_CSV_NAME, MODEL_NAME as STAGE1_MODEL_NAME,
                                     TEST_GATE_OUTPUTS_CSV_NAME)
from gated_models.stacking import fit_and_predict, load_stage1_outputs, select_rows
from stats.metrics import CLASS_LABELS
from train_gated_end_to_end import (PREDICTIONS_CSV_NAME, SUMMARY_CSV_NAME, save_test_predictions,
                                    summarize_predictions)
from trainer.branches import load_fold_assignment
from utils.logger import close_logging, setup_logging

# 팔 → 설정 표에서 그 팔의 (stage 1 디렉토리 열, `C` 열)
ARM_COLUMNS = {'gated': ('stage1_dir', 'C'), 'gate_off': ('gate_off_dir', 'gate_off_C')}
FIXED_ARM, FIXED_C_COLUMN = 'gated', 'fixed_C'
FOLD_CHECK_CSV_NAME = 'fold_check.csv'
FOLD_CHECK_TOLERANCE = 1e-9
TEST_RUN_SETTINGS_CSV_NAME = 'stage2_test_settings.csv'


def parse_args():
    parser = argparse.ArgumentParser(description='gated stage 2 stacking 의 test 추론')
    parser.add_argument('--stage2-dir', required=True, help='evaluate_gated_stacking.py 의 출력 디렉토리')
    parser.add_argument('--arm', default='gated', choices=list(ARM_COLUMNS),
                        help='gated: 고른 stage 1, gate_off: 그 출력에 대조로 놓인 stage 1')
    parser.add_argument('--fixed-coefficients', action='store_true',
                        help='계수를 불일치와 무관하게 둔 대조를 낸다. gated 팔에만 있다')
    parser.add_argument('--test-dir', default=None,
                        help='stage 1 test 출력이 있는 디렉토리 (기본: 그 팔의 stage 1 디렉토리). 주면 --output-dir 도 준다')
    parser.add_argument('--fold-assignment', default=None,
                        help='development 의 fold 배정 CSV (기본: DL 가중치 디렉토리의 cls_fold_assignment.csv)')
    parser.add_argument('--check-folds', action='store_true',
                        help='test 를 읽지 않고 fold 를 test 자리에 두어 선택 때의 held-out 확률과 견준다')
    parser.add_argument('--output-dir', default=None,
                        help='기본: <stage2-dir>/test/<arm>, --fixed-coefficients 면 <stage2-dir>/test/<arm>_fixed')
    return parser.parse_args()


def check_stage1(directory, features_sha):
    """그 stage 1 이 stage 2 를 고를 때와 같은 특징 CSV 로 학습한 실행인지 본다."""
    recorded = set(pd.read_csv(os.path.join(directory, FOLD_EPOCHS_CSV_NAME))['features_sha256'])
    if recorded != {features_sha}:
        raise RuntimeError(f"{directory} 의 특징 CSV 가 stage 2 를 고를 때와 다르다 (기록 {sorted(recorded)} · 선택 {features_sha})")


def load_test_outputs(directory):
    """stage 1 refit 망이 test 에 낸 융합 헤드 확률과 두 보조 헤드 확률을 `case_id` 순으로 읽는다."""
    frames = {}
    for name in (PREDICTIONS_CSV_NAME, TEST_GATE_OUTPUTS_CSV_NAME):
        path = os.path.join(directory, name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"stage 1 의 test 출력을 찾을 수 없다: {path} — train_gated_end_to_end.py --stage test 를 먼저 돌린다")
        frames[name] = pd.read_csv(path).sort_values('case_id').reset_index(drop=True)

    head, gate = frames[PREDICTIONS_CSV_NAME], frames[TEST_GATE_OUTPUTS_CSV_NAME]
    if head['case_id'].duplicated().any() or not head['case_id'].equals(gate['case_id']):
        raise RuntimeError(f"{directory}: 융합 헤드 확률과 gate 출력의 케이스가 다르다")
    unknown = sorted(set(head['actual_label']) - set(CLASS_LABELS))
    if unknown:
        raise ValueError(f"{directory}: 모르는 라벨 {unknown}")

    return {
        'case_ids': head['case_id'].to_numpy(dtype=object),
        'y': head['actual_label'].map({label: index for index, label in enumerate(CLASS_LABELS)}).to_numpy(dtype=int),
        'head': head[[f'{STAGE1_MODEL_NAME}_{label}_probability' for label in CLASS_LABELS]].to_numpy(dtype=float),
        'radiomics_head': gate[list(AUXILIARY_VALUE_COLUMNS['radiomics'])].to_numpy(dtype=float),
        'dl_head': gate[list(AUXILIARY_VALUE_COLUMNS['dl'])].to_numpy(dtype=float),
    }


def stage2_predictor(fixed_coefficients, regularization):
    """`(학습 행, 대상 행) → 대상 행의 확률` 을 내는 stage 2. 대상 행의 라벨은 쓰지 않는다."""
    if fixed_coefficients:
        return lambda training, target: fit_and_predict(training, target, FIXED_INPUT_SET, regularization)
    return lambda training, target: fit_and_predict_adaptive(training, target, regularization)


def check_folds(development, stored_path, model_name, predict):
    """fold 마다 나머지 fold 로 맞춰 그 fold 를 test 처럼 예측하고, 선택 때 남긴 held-out 확률과의 최대 차이를 낸다."""
    stored = pd.read_csv(stored_path).sort_values('case_id').reset_index(drop=True)
    if not np.array_equal(stored['case_id'].to_numpy(dtype=object), development['case_ids']):
        raise RuntimeError(f"{stored_path} 의 케이스가 stage 1 의 held-out 케이스와 다르다")
    stored_proba = stored[[f'{model_name}_proba_{label}' for label in CLASS_LABELS]].to_numpy(dtype=float)

    rows = []
    for fold in sorted(set(development['folds'].tolist())):
        held_out = development['folds'] == fold
        proba = predict(select_rows(development, ~held_out), select_rows(development, held_out))
        rows.append({'fold': fold, 'n': int(held_out.sum()),
                     'max_abs_difference': float(np.abs(proba - stored_proba[held_out]).max())})
    table = pd.DataFrame(rows)
    if table['max_abs_difference'].max() > FOLD_CHECK_TOLERANCE:
        raise RuntimeError(f"fold 를 test 자리에 둔 확률이 선택 때의 값과 다르다:\n{table.to_string(index=False)}")
    return table


def run(args, output_dir):
    settings = pd.read_csv(os.path.join(args.stage2_dir, RUN_SETTINGS_CSV_NAME)).iloc[0]
    if args.fixed_coefficients and args.arm != FIXED_ARM:
        raise ValueError(f"고정 계수 대조는 {FIXED_ARM} 팔에만 있다")
    directory_column, c_column = ARM_COLUMNS[args.arm]
    stage1_dir = settings[directory_column]
    if not isinstance(stage1_dir, str) or not stage1_dir:
        raise ValueError(f"{args.stage2_dir} 에 {args.arm} 쪽 stage 1 이 없다")
    regularization = float(settings[FIXED_C_COLUMN if args.fixed_coefficients else c_column])
    model_name = FIXED_NAME if args.fixed_coefficients else PROPOSED_NAME
    predict = stage2_predictor(args.fixed_coefficients, regularization)
    check_stage1(stage1_dir, settings['features_sha256'])

    development = load_stage1_outputs(stage1_dir, load_fold_assignment(args.fold_assignment))
    print(f"  {args.arm}: stage 1 {stage1_dir} · {model_name} · C={regularization:g} · development {len(development['y'])}행")

    if args.check_folds:
        stored_name = FIXED_DEVELOPMENT_PROBS_CSV_NAME if args.fixed_coefficients else DEVELOPMENT_PROBS_CSV_NAMES[args.arm]
        table = check_folds(development, os.path.join(args.stage2_dir, stored_name), model_name, predict)
        table.to_csv(os.path.join(output_dir, FOLD_CHECK_CSV_NAME), index=False)
        print(table.to_string(index=False))
        print("  fold 를 test 자리에 둔 확률이 선택 때의 held-out 확률과 같다")
        return table

    test_dir = args.test_dir or stage1_dir
    target = load_test_outputs(test_dir)
    proba = predict(development, target)
    save_test_predictions(output_dir, target['case_ids'], target['y'], proba, model_name=model_name)
    summary = pd.DataFrame({model_name: summarize_predictions(target['y'], proba)}).T
    summary.index.name = 'Model'
    summary.to_csv(os.path.join(output_dir, SUMMARY_CSV_NAME))
    pd.DataFrame([{'stage2_dir': os.path.abspath(args.stage2_dir), 'arm': args.arm, 'stage1_dir': stage1_dir,
                   'test_dir': os.path.abspath(test_dir), 'model': model_name, 'C': regularization,
                   'n_development': len(development['y']), 'n_test': len(target['y'])}]).to_csv(
        os.path.join(output_dir, TEST_RUN_SETTINGS_CSV_NAME), index=False)
    print(f"  test {len(target['y'])}행 · stage 1 test 출력: {test_dir}")
    print(summary.to_string())
    return summary


def main():
    args = parse_args()
    if args.test_dir and not args.output_dir:
        raise SystemExit("--test-dir 을 주면 --output-dir 도 준다 — 기본 자리는 그 팔 자신의 test 출력이 쓴다")
    output_dir = args.output_dir or os.path.join(args.stage2_dir, 'test',
                                                 args.arm + ('_fixed' if args.fixed_coefficients else ''))
    log_dir = os.path.join(output_dir, 'logs', datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    os.makedirs(log_dir, exist_ok=True)
    setup_logging(log_dir)

    try:
        print("--- gated stage 2 test 추론 시작 ---")
        print(f"  출력: {output_dir}")
        run(args, output_dir)
        print("\n--- gated stage 2 test 추론 완료 ---")
    except Exception as error:
        print(f"오류 발생: {error}")
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        close_logging()


if __name__ == '__main__':
    main()
