"""특징 CSV 의 development embedding 이 한 좌표계에서 나왔는지 본다. test 는 열지 않는다.

배선이 어긋나면 행마다 다른 fold 모델의 embedding 이 섞여 융합 갈래가 통째로 무너지는데, 성적만 보고는 원인을 가릴 수 없다.
embedding 만으로 fold 번호를 맞혀 보면 그 자리가 바로 드러난다 — 좌표계가 하나면 우연 수준(1/fold 수)이어야 한다.
같은 검사를 radiomics 에도 걸어 대조군으로 둔다 — DL 모델과 무관하므로 언제나 우연 수준이다.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from stats.metrics import CLASS_LABELS, metrics_from_predictions
from trainer.branches import (build_fold_splits, default_features_path, dl_columns, get_branch,
                              load_features, load_fold_assignment, radiomics_columns)

PROBE_MAX_ITER = 3000


def parse_args():
    parser = argparse.ArgumentParser(description='development embedding 의 출처가 한 벌인지 점검')
    parser.add_argument('--features', default=None,
                        help=f'특징 CSV (기본: {default_features_path(Config.CLASSIFICATION_MODE)})')
    parser.add_argument('--mode', default=Config.CLASSIFICATION_MODE,
                        choices=Config.get_available_classification_modes())
    parser.add_argument('--fold-assignment', default=None,
                        help='development 의 fold 배정 CSV (기본: DL 가중치 디렉토리의 cls_fold_assignment.csv)')
    parser.add_argument('--output', default=None, help='결과를 CSV 로도 낼 경로')
    return parser.parse_args()


def fold_predictability(features, folds):
    """embedding 만으로 fold 번호를 맞히는 5-fold 정확도.

    분할은 fold 번호를 라벨로 본 층화 교차검증이라 배정 CSV 의 분할과 무관하다 — 여기서 재는 것은 좌표계가 갈렸는지뿐이다.
    정규화를 분할 앞에 두면 검증 행의 통계가 학습에 섞여 우연 수준 쪽이 낙관적으로 나온다.
    """
    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=PROBE_MAX_ITER))
    return float(cross_val_score(probe, features, folds, cv=5).mean())


def probe_scores(features, labels, splits):
    """배정 CSV 의 분할로 선형 probe 를 돌려 세 지표의 fold 평균을 낸다."""
    scores = []
    for _, (train_idx, val_idx) in splits:
        scaler = StandardScaler().fit(features[train_idx])
        model = LogisticRegression(max_iter=PROBE_MAX_ITER).fit(scaler.transform(features[train_idx]),
                                                                labels[train_idx])
        proba = model.predict_proba(scaler.transform(features[val_idx]))
        scores.append(metrics_from_predictions(labels[val_idx], proba)['overall'])
    return {metric: float(np.mean([score[metric] for score in scores]))
            for metric in ('accuracy', 'macro_f1', 'macro_auroc')}


def main():
    args = parse_args()
    features_path = args.features or default_features_path(args.mode)
    Config.CLASSIFICATION_MODE = args.mode

    features_df = load_features(features_path, get_branch('concat'))
    development_df = features_df[features_df['data_source'] == 'train'].reset_index(drop=True)
    fold_of_case = load_fold_assignment(args.fold_assignment)
    splits = build_fold_splits(development_df, fold_of_case)

    folds = np.array([fold_of_case[case_id] for case_id in development_df['case_id']])
    labels = np.array([CLASS_LABELS.index(severity) for severity in development_df['severity']], dtype=int)
    radiomics = development_df[radiomics_columns(development_df)].to_numpy(dtype=float)
    embedding = development_df[dl_columns(development_df)].to_numpy(dtype=float)

    chance = 1.0 / Config.DL_NUM_FOLDS
    rows = [
        {'features': 'DL embedding', 'n_features': embedding.shape[1],
         'fold_accuracy': fold_predictability(embedding, folds), **probe_scores(embedding, labels, splits)},
        {'features': 'radiomics', 'n_features': radiomics.shape[1],
         'fold_accuracy': fold_predictability(radiomics, folds), **probe_scores(radiomics, labels, splits)},
    ]
    frame = pd.DataFrame(rows)

    print(f"\n--- development {len(development_df)}행의 embedding 출처 점검 ---")
    print(f"  특징 CSV: {features_path}")
    print(f"  fold 번호 맞히기 우연 수준: {chance:.4f}")
    print(frame.to_string(index=False))
    print("\n  fold_accuracy 가 우연 수준이면 좌표계가 한 벌이다. 1.0 에 가까우면 행마다 다른 fold 모델에서 나온 것이다.")
    print("  나머지 세 열은 그 특징 위의 선형 probe 성적이라 좌표계가 갈리면 같이 무너진다.")

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        frame.to_csv(args.output, index=False)
        print(f"\n  저장: {args.output}")


if __name__ == '__main__':
    main()
