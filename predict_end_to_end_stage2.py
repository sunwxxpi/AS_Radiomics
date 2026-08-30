"""제안 모델의 test 진입점 — refit 체크포인트 하나로 stage 1 표현을 뽑고 stage 2 까지 가서 test 를 추론한다.

stage 2 는 `헤드 직전 128 ⊕ radiomics 107` 을 development 로 표준화해 헤드의 마지막 선형층으로 수축시킨 다항 LR 에 넣는다.
development 와 test 프레임을 한 번에 받아 radiomics 스케일러와 stage 2 표준화를 development 로만 맞추고 test 는 transform 만 한다.
GT 마스크 벌의 test 프레임을 같이 주면 같은 fit 으로 그 프레임도 추론한다 — 짝비교는 두 프레임이 같은 stage 2 를 지나야 성립한다.
`--fake-test-fold` 는 development 의 그 fold 를 test 자리에 두고 그 fold 의 체크포인트로 돈다. test 83 은 읽지 않으므로 관측 횟수가 안 오른다.
"""

import argparse
import datetime
import os
import sys
import traceback

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from evaluate_end_to_end_stage2 import (FOLD_METRICS_CSV_NAME as STAGE2_EVAL_FOLD_METRICS_CSV_NAME, anchor_name,
                                        candidate_name, scaled_head_anchor)
from gated_models.end_to_end import REFIT_TAG, EndToEndGatedTrainer
from gated_models.head_anchored import HeadAnchoredLogisticRegression
from gated_models.stage2_banks import (check_checkpoint_provenance, check_head_reproduces, checkpoint_path,
                                       extract_representations, head_layer, load_model)
from stats.metrics import metrics_from_predictions
from train_gated_end_to_end import (PREDICTIONS_CSV_NAME, SUMMARY_CSV_NAME, save_test_predictions,
                                    summarize_predictions)
from trainer.branches import (default_features_path, file_sha256, get_branch, load_features, load_fold_assignment,
                              split_by_source)
from utils.logger import close_logging, setup_logging

MODEL_NAME = 'GatedEndToEndStage2'
STAGE2_INPUT = 'penultimate_radiomics'
DEFAULT_ANCHOR_C = 1e-3
GT_ARM_DIR_NAME = 'gt_arm'
SETTINGS_CSV_NAME = 'stage2_settings.csv'
FAKE_CHECK_CSV_NAME = 'fake_test_check.csv'

# 가짜 test 에서 bank 위의 계측과 이 진입점이 같은 fold 를 다르게 배치 지어 추론하므로 GPU 커널 차이만큼 갈린다.
# 그 폭은 1e-5 대이고, 다른 후보나 다른 fold 의 성적과는 0.01 이상 갈린다.
FAKE_METRIC_TOLERANCE = 1e-3


def parse_args():
    parser = argparse.ArgumentParser(description='제안 모델(end-to-end gated stage 1 + 헤드로 수축시킨 stage 2)의 test 추론')
    parser.add_argument('--checkpoint-dir', required=True,
                        help='train_gated_end_to_end.py 의 출력 디렉토리 — refit_model.pth 와 fold 기록이 있는 자리')
    parser.add_argument('--features', default=None,
                        help=f'예측 마스크 벌의 특징 CSV (기본: {default_features_path(Config.CLASSIFICATION_MODE)})')
    parser.add_argument('--fold-assignment', default=None,
                        help='development 의 fold 배정 CSV (기본: DL 가중치 디렉토리의 cls_fold_assignment.csv)')
    parser.add_argument('--mode', default=Config.CLASSIFICATION_MODE,
                        choices=Config.get_available_classification_modes())
    parser.add_argument('--anchor-c', type=float, default=DEFAULT_ANCHOR_C,
                        help='stage 2 수축 회귀의 C. development 에서 고른 값이라 test 에서 다시 고르지 않는다')
    parser.add_argument('--gt-features', default=None,
                        help='GT 마스크 벌의 특징 CSV. 주면 같은 fit 으로 그 test 프레임도 추론한다')
    parser.add_argument('--gt-base-dir', default=None,
                        help='GT 마스크 벌의 데이터셋 디렉토리 (imagesTr · imagesVal 이 있는 자리). --gt-features 와 같이 준다')
    parser.add_argument('--fake-test-fold', type=int, default=None,
                        help='development 의 이 fold 를 test 자리에 두고 fold 체크포인트로 돈다. test 83 은 읽지 않는다')
    parser.add_argument('--reference-stage2-eval', default=None,
                        help=f'가짜 test 의 성적을 대조할 evaluate_end_to_end_stage2.py 출력 디렉토리 '
                             f'({STAGE2_EVAL_FOLD_METRICS_CSV_NAME} 이 있는 자리)')
    parser.add_argument('--output-dir', default=None,
                        help=f'기본: {Config.BASE_OUTPUT_DIR}/<데이터셋 이름>/gated_end_to_end_stage2/<타임스탬프>')
    args = parser.parse_args()
    if (args.gt_features is None) != (args.gt_base_dir is None):
        parser.error('--gt-features 와 --gt-base-dir 는 같이 준다')
    if args.reference_stage2_eval is not None and args.fake_test_fold is None:
        parser.error('--reference-stage2-eval 은 --fake-test-fold 와 같이 쓴다')
    return args


def split_frames(features_df, fold_of_case, fake_test_fold):
    """`(development, test)` 프레임. 가짜 test 면 development 안에서 가르고 진짜 test 행은 버린다."""
    development_df, test_df = split_by_source(features_df)
    if fake_test_fold is None:
        return development_df, test_df

    folds = development_df['case_id'].map(fold_of_case)
    if fake_test_fold not in set(folds):
        raise ValueError(f"배정에 없는 fold {fake_test_fold} 을 test 자리에 두라고 받았다")
    print(f"  가짜 test: development fold {fake_test_fold} 를 test 자리에 둔다 — 진짜 test {len(test_df)}행은 읽지 않는다")
    return development_df[folds != fake_test_fold].copy(), development_df[folds == fake_test_fold].copy()


def align_gt_frame(gt_df, test_df):
    """GT 벌에서 test 프레임과 같은 케이스를 같은 순서로. 라벨이 하나라도 다르면 다른 환자를 짝지은 것이다."""
    wanted = list(test_df['case_id'])
    absent = sorted(set(wanted) - set(gt_df['case_id']))
    if absent:
        raise ValueError(f"GT 벌에 test 케이스 {len(absent)}건이 없다: {absent[:5]}")
    aligned = gt_df.set_index('case_id').loc[wanted].reset_index()
    mismatched = aligned.loc[aligned['severity'].to_numpy() != test_df['severity'].to_numpy(), 'case_id'].tolist()
    if mismatched:
        raise ValueError(f"GT 벌과 test 프레임의 라벨이 {len(mismatched)}건 다르다: {mismatched[:5]}")
    return aligned


def fit_stage2(model, X_development, y_development, anchor_c):
    """development 표현으로 표준화와 수축 회귀를 맞춘다. 돌려준 둘은 test 프레임을 transform 만 하는 데 쓴다."""
    scaler = StandardScaler().fit(X_development)
    anchor = scaled_head_anchor(head_layer(model), X_development, np.arange(len(X_development)))
    classifier = HeadAnchoredLogisticRegression(*anchor, C=anchor_c).fit(scaler.transform(X_development),
                                                                           y_development)
    return scaler, classifier


def write_predictions(output_dir, case_ids, y_true, y_proba, label):
    os.makedirs(output_dir, exist_ok=True)
    save_test_predictions(output_dir, case_ids, y_true, y_proba, model_name=MODEL_NAME)
    summary = pd.DataFrame({MODEL_NAME: summarize_predictions(y_true, y_proba)}).T
    summary.index.name = 'Model'
    summary.to_csv(os.path.join(output_dir, SUMMARY_CSV_NAME))
    print(f"\n--- {label} {len(case_ids)}행 ---")
    print(summary.to_string())
    print(f"  {os.path.join(output_dir, PREDICTIONS_CSV_NAME)}")
    return summary


def compare_with_reference(reference_dir, fold, anchor_c, y_true, y_proba):
    """가짜 test 의 성적을 bank 위의 계측이 같은 fold 에 낸 값과 대조한다. 어긋나면 이 진입점이 계측과 다른 것을 재고 있다."""
    path = os.path.join(reference_dir, STAGE2_EVAL_FOLD_METRICS_CSV_NAME)
    if not os.path.exists(path):
        raise FileNotFoundError(f"대조할 계측 기록이 없다: {path}")
    reference = pd.read_csv(path)
    name = candidate_name('within', STAGE2_INPUT, 'none', anchor_name(anchor_c))
    row = reference[(reference['model'] == name) & (reference['fold'] == fold)]
    if len(row) != 1:
        raise ValueError(f"{path} 에 '{name}' 의 fold {fold} 행이 {len(row)}개다")

    overall = metrics_from_predictions(y_true, y_proba)['overall']
    rows = []
    for metric in ('accuracy', 'macro_f1', 'macro_auroc'):
        rows.append({'metric': metric, 'entry_point': float(overall[metric]),
                     'stage2_eval': float(row.iloc[0][metric])})
        rows[-1]['delta'] = rows[-1]['entry_point'] - rows[-1]['stage2_eval']
    return pd.DataFrame(rows)


def run_settings(args, checkpoint, development_df, test_df):
    return {
        'model': MODEL_NAME,
        'checkpoint': os.path.abspath(checkpoint),
        'checkpoint_sha256': file_sha256(checkpoint),
        'features': os.path.abspath(args.features),
        'features_sha256': file_sha256(args.features),
        'gt_features': os.path.abspath(args.gt_features) if args.gt_features else '',
        'gt_features_sha256': file_sha256(args.gt_features) if args.gt_features else '',
        'gt_base_dir': os.path.abspath(args.gt_base_dir) if args.gt_base_dir else '',
        'stage2_input': STAGE2_INPUT,
        'anchor_c': args.anchor_c,
        'fake_test_fold': '' if args.fake_test_fold is None else args.fake_test_fold,
        'n_development': len(development_df),
        'n_test': len(test_df),
    }


def run(args, output_dir):
    spec = get_branch('gated')
    features_df = load_features(args.features, spec)
    assignment_path = args.fold_assignment or Config.get_dl_fold_assignment_path()
    fold_of_case = load_fold_assignment(assignment_path)
    stage1_probabilities = check_checkpoint_provenance(args.checkpoint_dir, args.features, fold_of_case)

    development_df, test_df = split_frames(features_df, fold_of_case, args.fake_test_fold)
    if test_df.empty:
        raise ValueError("test 행이 없다")
    tag = REFIT_TAG if args.fake_test_fold is None else args.fake_test_fold
    checkpoint = (os.path.join(args.checkpoint_dir, 'refit_model.pth') if args.fake_test_fold is None
                  else checkpoint_path(args.checkpoint_dir, args.fake_test_fold))
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"체크포인트가 없다: {checkpoint}")
    print(f"  체크포인트: {checkpoint}")
    print(f"  development {len(development_df)}행으로 맞추고 test {len(test_df)}행을 추론한다 · stage 2 C={args.anchor_c:g}")
    if args.fake_test_fold is None:
        print("  **진짜 test 를 연다 — RUN_LOG 의 관측 횟수를 올린다.**")
    pd.DataFrame([run_settings(args, checkpoint, development_df, test_df)]).to_csv(
        os.path.join(output_dir, SETTINGS_CSV_NAME), index=False)

    gt_test_df = None
    if args.gt_features is not None:
        gt_test_df = align_gt_frame(load_features(args.gt_features, spec), test_df)
        print(f"  GT 벌 test 프레임 {len(gt_test_df)}행 · 영상은 {args.gt_base_dir}")

    trainer = EndToEndGatedTrainer(output_dir=output_dir, encoder_init='dl')
    development = trainer.prepare_data(development_df)
    moved = trainer.check_wiring(development)
    print(f"  배선 확인: 입력을 흔들었을 때 로짓이 움직인 폭 { {name: round(value, 4) for name, value in moved.items()} }")

    # 스케일러는 development 로만 맞추고, 아래 프레임들은 전부 transform 만 받는다.
    trainer.fit_scaler(development['X_radiomics'], tag)
    model = load_model(trainer, development, tag, checkpoint)
    frames = {'test': trainer.prepare_data(test_df, fit=False)}
    if gt_test_df is not None:
        frames['gt_test'] = trainer.prepare_data(gt_test_df, fit=False, base_dir=args.gt_base_dir)

    print(f"\n--- stage 1 표현 추출 ({STAGE2_INPUT}) ---", flush=True)
    sources = (STAGE2_INPUT, 'penultimate')
    X_development = extract_representations(trainer, model, development, sources)[STAGE2_INPUT]
    X_frames = {name: extract_representations(trainer, model, data, sources) for name, data in frames.items()}
    print(f"  development {X_development.shape} · " +
          " · ".join(f"{name} {values[STAGE2_INPUT].shape}" for name, values in X_frames.items()))

    if args.fake_test_fold is not None:
        # 그 fold 의 파일이 맞는지 — stage 1 이 남긴 held-out 확률을 test 자리의 표현으로 다시 내어 본다.
        delta = check_head_reproduces(model, X_frames['test']['penultimate'], frames['test']['case_ids'],
                                      stage1_probabilities, args.fake_test_fold)
        print(f"  체크포인트 확인: stage 1 이 남긴 held-out 확률과 최대 {delta:.1e} 차이")

    print(f"\n--- stage 2: development {len(X_development)}행으로 표준화와 수축 회귀를 맞춘다 ---")
    scaler, classifier = fit_stage2(model, X_development, development['y'], args.anchor_c)
    del model

    summaries = {}
    for name, data in frames.items():
        y_proba = classifier.predict_proba(scaler.transform(X_frames[name][STAGE2_INPUT]))
        target_dir = output_dir if name == 'test' else os.path.join(output_dir, GT_ARM_DIR_NAME)
        label = '예측 마스크 벌 test' if name == 'test' else 'GT 마스크 벌 test (같은 fit)'
        summaries[name] = (data['y'], y_proba, write_predictions(target_dir, data['case_ids'], data['y'], y_proba,
                                                                  label))

    if args.reference_stage2_eval is not None:
        y_true, y_proba, _ = summaries['test']
        comparison = compare_with_reference(args.reference_stage2_eval, args.fake_test_fold, args.anchor_c,
                                            y_true, y_proba)
        comparison.to_csv(os.path.join(output_dir, FAKE_CHECK_CSV_NAME), index=False)
        print(f"\n--- 가짜 test 대조: bank 위의 계측 fold {args.fake_test_fold} ---")
        print(comparison.to_string(index=False))
        worst = float(comparison['delta'].abs().max())
        if worst > FAKE_METRIC_TOLERANCE:
            raise RuntimeError(f"진입점의 성적이 계측과 최대 {worst:.2e} 갈린다 (허용 {FAKE_METRIC_TOLERANCE:g}) — "
                               f"같은 fold · 같은 후보를 재고 있지 않다")
        print(f"  최대 차 {worst:.2e} — 같은 후보를 재고 있다")


def main():
    args = parse_args()
    args.features = args.features or default_features_path(args.mode)
    if not os.path.exists(args.features):
        raise FileNotFoundError(f"특징 CSV 를 찾을 수 없다: {args.features} — extract_features.py 를 먼저 돌린다")

    dataset_name = os.path.basename(os.path.dirname(os.path.abspath(args.features)))
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    run_name = timestamp if args.fake_test_fold is None else f'fake_test_fold_{args.fake_test_fold}_{timestamp}'
    output_dir = args.output_dir or os.path.join(Config.BASE_OUTPUT_DIR, dataset_name, 'gated_end_to_end_stage2',
                                                 run_name)
    os.makedirs(output_dir, exist_ok=True)
    setup_logging(output_dir)

    try:
        print("--- 제안 모델 test 추론 시작 ---")
        Config.CLASSIFICATION_MODE = args.mode
        print(f"  출력: {output_dir}")
        run(args, output_dir)
        print("\n--- 제안 모델 test 추론 완료 ---")
    except Exception as error:
        print(f"오류 발생: {error}")
        # 이 log.txt 가 실행의 유일한 내력이라 스택이 빠지면 원인이 남지 않는다.
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        close_logging()


if __name__ == '__main__':
    main()
