"""표현 행렬 위에 거는 선형 probe — 좌표계가 한 벌인지, 그 표현이 라벨을 얼마나 담는지."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stats.metrics import metrics_from_predictions

PROBE_MAX_ITER = 3000


def fold_predictability(features, folds):
    """표현만으로 fold 번호를 맞히는 5-fold 정확도.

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
