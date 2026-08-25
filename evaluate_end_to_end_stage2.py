"""인코더까지 연 gated 모델 위에서 stage 2 가 받을 표현을 development 만 보고 고른다.

얼린 stage 1 에서 고른 값은 그대로 안 넘어온다 — 인코더가 같이 학습되면서 gate 에 들어가는 320차원 자체가 달라졌다.
fold k 체크포인트로 fold k 행을 예측하므로 성적이 held-out 이고, test 는 열지 않는다.
"""

import argparse
import datetime
import os
import sys
import traceback

import numpy as np
import pandas as pd
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from gated_models.end_to_end import (DEVELOPMENT_PROBS_CSV_NAME, FOLD_EPOCHS_CSV_NAME, PROBABILITY_COLUMNS,
                                     PROBABILITY_VALUE_COLUMNS, EndToEndGatedTrainer)
from gated_models.gated_feature_extractor import FEATURE_COLUMN_PREFIX
from trainer.branches import (GATED_STAGE2_INPUTS, build_fold_splits, default_features_path, file_sha256,
                              get_branch, load_features, load_fold_assignment, split_by_source)
from trainer.development_cv import (check_fold_agreement, fit_predict_fold, fold_metric_rows,
                                    paired_delta_rows, summarize)
from utils.logger import close_logging, setup_logging

# 원고 명세는 LR 이지만 stage 2 분류기는 제안 모델이 오르는 길이면 고칠 수 있는 자리다.
CLASSIFIERS = ('LR', 'MLP1')
SELECTIONS = ('lasso', 'none')

# stage 1 학습이 같은 자리에 fold_metrics.csv 를 두고 스키마까지 같아, 이름을 안 가르면 --output-dir 을 겹쳐 줬을 때
# 무엇이 덮였는지 사후에 못 가린다.
FOLD_METRICS_CSV_NAME = 'stage2_fold_metrics.csv'
SUMMARY_CSV_NAME = 'stage2_summary.csv'
PAIRED_CSV_NAME = 'stage2_paired.csv'
RUN_SETTINGS_CSV_NAME = 'stage2_run_settings.csv'

# float32 왕복에서 오는 폭보다 훨씬 크고, 다른 fold 의 체크포인트가 내는 차(0.6 이상)보다는 훨씬 작다.
HEAD_PROBABILITY_TOLERANCE = 1e-4


def parse_args():
    parser = argparse.ArgumentParser(description='end-to-end gated 모델 위에서 stage 2 입력을 고르는 계측기')
    parser.add_argument('--fold-checkpoints', required=True,
                        help='fold_{N}_best_model.pth 가 있는 train_gated_end_to_end.py 의 출력 디렉토리')
    parser.add_argument('--features', default=None,
                        help=f'특징 CSV (기본: {default_features_path(Config.CLASSIFICATION_MODE)})')
    parser.add_argument('--fold-assignment', default=None,
                        help='development 의 fold 배정 CSV (기본: DL 가중치 디렉토리의 cls_fold_assignment.csv)')
    parser.add_argument('--mode', default=Config.CLASSIFICATION_MODE,
                        choices=Config.get_available_classification_modes())
    parser.add_argument('--output-dir', default=None,
                        help=f'기본: {Config.BASE_OUTPUT_DIR}/<데이터셋 이름>/gated_stage2_eval/<타임스탬프>')
    return parser.parse_args()


def checkpoint_path(checkpoint_dir, fold):
    return os.path.join(checkpoint_dir, f'fold_{fold}_best_model.pth')


def run_settings(args):
    """이 계측이 무엇을 읽고 돈 것인지. 남기지 않으면 낸 표가 어느 체크포인트·어느 CSV 의 것인지 사후에 못 가린다."""
    assignment_path = args.fold_assignment or Config.get_dl_fold_assignment_path()
    return {
        'fold_checkpoints': os.path.abspath(args.fold_checkpoints),
        'features': os.path.abspath(args.features),
        'features_sha256': file_sha256(args.features),
        'fold_assignment': os.path.abspath(assignment_path),
        'fold_assignment_sha256': file_sha256(assignment_path),
        'mode': args.mode,
        'classifiers': ' '.join(CLASSIFIERS),
        'selections': ' '.join(SELECTIONS),
    }


def check_checkpoint_provenance(checkpoint_dir, features_path, fold_of_case):
    """체크포인트를 낸 실행이 이번과 같은 fold 배정·같은 특징 CSV 로 돌았는지 보고, stage 1 이 남긴 확률을 돌려준다.

    배정이 갈리면 그 fold 모델이 학습한 행을 채점해 macro-AUROC 이 1.0 에 붙고, 특징 CSV 가 갈리면 radiomics 스케일러가
    stage 1 통계가 아니게 돼 표현이 조용히 달라진다. 둘 다 낸 수만 보고는 못 가린다.
    """
    probabilities_path = os.path.join(checkpoint_dir, DEVELOPMENT_PROBS_CSV_NAME)
    if not os.path.exists(probabilities_path):
        raise FileNotFoundError(f"체크포인트가 어느 fold 를 held-out 으로 뒀는지 알 수 없다: {probabilities_path} 가 없다 — "
                                f"이 파일을 안 남기던 때의 실행이면 fold 를 다시 돌린다")
    probabilities = pd.read_csv(probabilities_path)
    absent = [column for column in ('case_id', 'fold') + PROBABILITY_COLUMNS
              if column not in probabilities.columns]
    if absent:
        raise ValueError(f"{probabilities_path}: 필요한 컬럼이 없다: {absent}")
    check_fold_agreement(probabilities, fold_of_case, probabilities_path)

    # fold 하나가 322행 GPU 추론이라, 없는 체크포인트를 돌다가 만나면 그 앞의 fold 를 헛돈다.
    missing = [fold for fold in sorted(set(fold_of_case.values()))
               if not os.path.exists(checkpoint_path(checkpoint_dir, fold))]
    if missing:
        raise FileNotFoundError(f"fold {missing} 의 체크포인트가 없다: {checkpoint_dir}")

    epochs_path = os.path.join(checkpoint_dir, FOLD_EPOCHS_CSV_NAME)
    if not os.path.exists(epochs_path):
        raise FileNotFoundError(f"체크포인트를 학습한 특징 CSV 를 알 수 없다: {epochs_path} 가 없다")
    recorded = pd.read_csv(epochs_path)
    if 'features_sha256' not in recorded.columns:
        raise ValueError(f"{epochs_path}: features_sha256 컬럼이 없다 — 내력을 안 남긴 옛 기록이므로 fold 를 다시 돌린다")
    # 행이 하나도 없으면 아래 대조가 빈 집합을 훑어 조용히 통과한다.
    if sorted(recorded['fold']) != sorted(set(fold_of_case.values())):
        raise ValueError(f"{epochs_path} 에 fold {sorted(recorded['fold'])} 만 있다 "
                         f"(기대 {sorted(set(fold_of_case.values()))})")

    # 경로가 아니라 내용으로 본다 — 같은 자리의 CSV 가 다른 설정으로 덮여도 경로는 그대로다.
    actual = file_sha256(features_path)
    differing = sorted({str(item) for item in recorded['features_sha256'] if str(item) != actual})
    if differing:
        raise ValueError(f"{epochs_path}: 체크포인트가 다른 특징 CSV 로 학습됐다 "
                         f"(기록 {[item[:12] + '…' for item in differing]} · 이번 --features {actual[:12]}…)")
    return probabilities


def check_head_reproduces(model, penultimate, case_ids, recorded, fold):
    """그 `.pth` 가 정말 이 fold 의 것인지, stage 1 이 남긴 held-out 확률을 다시 내어 본다.

    배정과 특징 CSV 가 맞아도 체크포인트 파일끼리 자리가 바뀌어 있으면 그 모델이 학습한 행을 채점하게 되는데,
    그것만은 CSV 셋을 아무리 대조해도 안 드러난다. 마지막 선형층만 더 태우면 되므로 추론을 새로 돌 필요가 없다.
    """
    with torch.no_grad():
        logits = model.fusion.classifier[-1](torch.as_tensor(penultimate, device=next(model.parameters()).device))
        reproduced = torch.softmax(logits, dim=1).cpu().numpy()

    position = {case_id: index for index, case_id in enumerate(case_ids)}
    held_out = recorded[recorded['fold'] == fold]
    delta = np.abs(reproduced[[position[case_id] for case_id in held_out['case_id']]]
                   - held_out[list(PROBABILITY_VALUE_COLUMNS)].to_numpy(dtype=float))
    if delta.max() > HEAD_PROBABILITY_TOLERANCE:
        raise RuntimeError(f"fold {fold} 체크포인트가 stage 1 때와 다른 확률을 낸다 (최대 차 {delta.max():.3g}) — "
                           f"그 fold 의 파일이 아니다")
    return float(delta.max())


def stage2_representations(trainer, model, data, indices):
    """`GATED_STAGE2_INPUTS` 마다 그 표현을 낸다. 영상을 인코더에 통과시켜야 하므로 두 표현을 한 번에 뽑는다."""
    loader = trainer._loader(data, indices, trainer.test_transform, shuffle=False)
    model.eval()

    collected = {source: [] for source in GATED_STAGE2_INPUTS}
    with torch.no_grad():
        for batch in loader:
            radiomics = batch['radiomics'].to(trainer.device)
            embedding = model.embedding_norm(model.backbone(batch['image'].to(trainer.device)))
            for source in GATED_STAGE2_INPUTS:
                collected[source].append(
                    model.fusion.extract_stage2_features(radiomics, embedding, source).cpu().numpy())
    return {source: np.concatenate(parts, axis=0) for source, parts in collected.items()}


def build_frame(source, features, case_ids, severities):
    """`fit_predict_fold` 가 받는 모양 — `case_id` 인덱스에 `severity` 한 열."""
    prefix = FEATURE_COLUMN_PREFIX[source]
    frame = pd.DataFrame(features, columns=[f'{prefix}{index + 1}' for index in range(features.shape[1])])
    frame.insert(0, 'severity', list(severities))
    frame.index = pd.Index(case_ids, name='case_id')
    return frame


def run(args, output_dir):
    print("--- end-to-end gated stage 2 계측기 시작 ---")
    print(f"  fold 체크포인트: {args.fold_checkpoints}")
    print(f"  출력: {output_dir}")

    features_df = load_features(args.features, get_branch('gated'))
    development_df, test_df = split_by_source(features_df)
    fold_of_case = load_fold_assignment(args.fold_assignment)
    stage1_probabilities = check_checkpoint_provenance(args.fold_checkpoints, args.features, fold_of_case)
    pd.DataFrame([run_settings(args)]).to_csv(os.path.join(output_dir, RUN_SETTINGS_CSV_NAME), index=False)
    print(f"  development {len(development_df)}행으로 고른다 (test {len(test_df)}행은 여기서 버린다)")
    print("  체크포인트 내력 확인: fold 배정과 특징 CSV 가 stage 1 을 학습할 때와 같다")

    trainer = EndToEndGatedTrainer(output_dir=output_dir, encoder_init='dl')
    data = trainer.prepare_data(development_df)
    severity = np.asarray(development_df['severity'], dtype=object)

    predictions = {(source, selection, classifier): []
                   for source in GATED_STAGE2_INPUTS for selection in SELECTIONS for classifier in CLASSIFIERS}
    for fold, (train_idx, val_idx) in build_fold_splits(development_df, fold_of_case):
        # 스케일러는 그 fold 의 train 으로만 맞춘다 — stage 1 을 학습할 때와 같은 통계여야 표현이 그때와 같다.
        trainer.fit_scaler(data['X_radiomics'][train_idx], fold)
        model = trainer._build_model(data, fold, load_encoder=False)
        model.load_state_dict(torch.load(checkpoint_path(args.fold_checkpoints, fold),
                                         map_location=trainer.device)['model_state_dict'])

        print(f"\n  === fold {fold}: train {len(train_idx)} / val {len(val_idx)} ===")
        every = np.arange(len(development_df))
        representations = stage2_representations(trainer, model, data, every)
        moved = check_head_reproduces(model, representations['penultimate'], data['case_ids'],
                                      stage1_probabilities, fold)
        print(f"    체크포인트 확인: stage 1 이 남긴 held-out 확률과 최대 {moved:.1e} 차이")
        del model

        for source, matrix in representations.items():
            print(f"    {source}: {matrix.shape[1]}차원")
            frame = build_frame(source, matrix, data['case_ids'], severity)
            for selection in SELECTIONS:
                Config.FEATURE_SELECTION_METHOD = selection
                fold_predictions = fit_predict_fold(frame.iloc[train_idx], frame.iloc[val_idx],
                                                    list(CLASSIFIERS), fold)
                for classifier in CLASSIFIERS:
                    predictions[(source, selection, classifier)].append(fold_predictions[classifier])

    rows = [row for key, fold_predictions in predictions.items()
            for row in fold_metric_rows(' → '.join(key), fold_predictions)]
    # 아래 요약이 빈 칸을 만나 멈추더라도 GPU 를 다시 태우지 않게, fold 별 값을 먼저 떨어뜨린다.
    pd.DataFrame(rows).to_csv(os.path.join(output_dir, FOLD_METRICS_CSV_NAME), index=False)

    summary = summarize(rows).sort_values('macro_auroc_mean', ascending=False)
    summary.to_csv(os.path.join(output_dir, SUMMARY_CSV_NAME), index=False)
    paired = pd.DataFrame(paired_delta_rows(rows))
    paired.to_csv(os.path.join(output_dir, PAIRED_CSV_NAME), index=False)

    print("\n--- stage 2 후보 (development held-out, mean ± sd) ---")
    print(summary.to_string(index=False))
    print("\n--- 1위와의 짝비교 (같은 fold · 같은 행) ---")
    print(paired.to_string(index=False))
    print("  Δ 평균이 그 sd 보다 작거나 1위가 fold 절반 가까이에서 지면, 그 순위는 이 계측으로 식별된 것이 아니다.")
    print("\n  stage 1 헤드 자신의 성적은 train_gated_end_to_end.py 가 낸 fold_metrics.csv 에 있다.")


def main():
    args = parse_args()
    args.features = args.features or default_features_path(args.mode)
    if not os.path.exists(args.features):
        raise FileNotFoundError(f"특징 CSV 를 찾을 수 없다: {args.features} — extract_features.py 를 먼저 돌린다")

    dataset_name = os.path.basename(os.path.dirname(os.path.abspath(args.features)))
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = args.output_dir or os.path.join(Config.BASE_OUTPUT_DIR, dataset_name,
                                                 'gated_stage2_eval', timestamp)
    # 체크포인트 디렉토리를 그대로 --output-dir 로 줄 수 있는 자리라, log.txt 를 위에 두면 다시 돌릴 때 앞 실행의 내력이 잘린다.
    log_dir = os.path.join(output_dir, 'logs', timestamp)
    os.makedirs(log_dir, exist_ok=True)
    setup_logging(log_dir)

    try:
        Config.CLASSIFICATION_MODE = args.mode
        run(args, output_dir)
        print("\n--- end-to-end gated stage 2 계측기 완료 ---")
    except Exception as error:
        print(f"오류 발생: {error}")
        # 이 log.txt 가 계측의 유일한 내력이라 스택이 빠지면 원인이 남지 않는다.
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        close_logging()


if __name__ == '__main__':
    main()
