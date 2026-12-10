"""두 modality 헤드가 엇갈리는 정도에 따라 계수가 달라지는 stage 2.

계수는 `W(d) = W₁ + d·V`, `b(d) = b₁ + d·c` 이고 `d` 는 radiomics 헤드와 영상 헤드 확률의 Jensen-Shannon divergence 를 학습 행으로 표준화한 값이다.
`W₁` 은 융합 헤드 쪽으로, `V` · `b₁` · `c` 는 0 쪽으로 수축시키므로 `C` 가 작을수록 융합 헤드의 확률 그대로다.
불일치는 확률에서 바로 나오는 값이라 fold 모델의 좌표계와 무관하고, 그래서 held-out 행을 fold 를 넘어 이어 붙일 수 있다.
"""

import numpy as np
import pandas as pd

from gated_models.head_anchored import HeadAnchoredLogisticRegression
from gated_models.stacking import C_ORDER, LOG_FLOOR, select_rows, stack_inputs
from stats.metrics import CLASS_LABELS
from trainer.development_cv import FoldPrediction, fold_metric_rows

HEAD_KEYS = ('head', 'radiomics_head', 'dl_head')


def candidate_name(regularization):
    return f'Adaptive(C={regularization:g})'


def _entropy(probabilities):
    return -np.sum(probabilities * np.log(np.clip(probabilities, LOG_FLOOR, 1.0)), axis=1)


def modality_disagreement(outputs):
    """radiomics 헤드와 영상 헤드 확률의 Jensen-Shannon divergence. 두 헤드가 같으면 0, 겹치는 등급이 없으면 ln 2 다."""
    radiomics, dl = outputs['radiomics_head'], outputs['dl_head']
    return _entropy(0.5 * (radiomics + dl)) - 0.5 * (_entropy(radiomics) + _entropy(dl))


class AdaptiveStack:
    """불일치의 척도를 학습 행에서 잡아 두고 같은 척도로 예측하는 stage 2."""

    def __init__(self, regularization):
        self.regularization = regularization
        self.model = None
        self._center = None
        self._scale = None

    def _standardized(self, disagreement):
        return (np.asarray(disagreement, dtype=float) - self._center) / self._scale

    def _inputs(self, outputs):
        base = stack_inputs(outputs['head'], [outputs['radiomics_head'], outputs['dl_head']])
        modulator = self._standardized(modality_disagreement(outputs))[:, None]
        return np.hstack([base, modulator * base, modulator])

    def fit(self, outputs):
        disagreement = modality_disagreement(outputs)
        # 벌점이 `V` 의 크기에 걸리므로 불일치의 단위가 그대로면 그 단위가 수축의 세기를 정한다.
        self._center, self._scale = float(disagreement.mean()), float(disagreement.std())
        if self._scale == 0:
            raise ValueError("학습 행의 불일치가 한 값뿐이라 계수를 불일치에 따라 달리 둘 수 없다")

        X = self._inputs(outputs)
        n_classes = len(CLASS_LABELS)
        anchor = np.hstack([np.eye(n_classes), np.zeros((n_classes, X.shape[1] - n_classes))])
        self.model = HeadAnchoredLogisticRegression(anchor, np.zeros(n_classes),
                                                    C=self.regularization).fit(X, outputs['y'])
        return self

    def predict_proba(self, outputs):
        if self.model is None:
            raise RuntimeError("fit 을 먼저 부른다")
        return self.model.predict_proba(self._inputs(outputs))

    def coefficients_at(self, disagreement):
        """불일치가 `disagreement` (표준화 전의 값) 인 환자에게 걸리는 `(W, b)`. `W` 의 열은 세 헤드의 등급별 log-확률이다."""
        if self.model is None:
            raise RuntimeError("fit 을 먼저 부른다")
        n_base = len(HEAD_KEYS) * len(CLASS_LABELS)
        modulator = float(self._standardized(disagreement))
        coef = self.model.coef_
        return (coef[:, :n_base] + modulator * coef[:, n_base:2 * n_base],
                self.model.intercept_ + modulator * coef[:, 2 * n_base])


def fit_and_predict_adaptive(training, target, regularization):
    """`training` 의 held-out 출력 전부로 맞춰 `target` 행의 확률을 낸다. `target` 의 라벨은 쓰지 않는다."""
    return AdaptiveStack(regularization).fit(training).predict_proba(target)


def adaptive_cross_fit(outputs, regularization):
    """fold 마다 나머지 fold 의 행으로 맞춰 그 fold 를 예측한다."""
    predictions = []
    for fold in sorted(set(outputs['folds'].tolist())):
        held_out = outputs['folds'] == fold
        target = select_rows(outputs, held_out)
        probabilities = fit_and_predict_adaptive(select_rows(outputs, ~held_out), target, regularization)
        predictions.append(FoldPrediction(fold, target['case_ids'], target['y'], probabilities))
    return predictions


def evaluate_adaptive_candidates(outputs, c_order=C_ORDER):
    """`C` 후보를 같은 fold 로 잰다. `(fold 별 지표 행, {후보 이름: fold 예측}, 후보 표)` 를 돌려준다.

    후보 표의 순서가 동률을 가르는 순서다.
    """
    rows, predictions, candidates = [], {}, []
    for regularization in c_order:
        name = candidate_name(regularization)
        predictions[name] = adaptive_cross_fit(outputs, regularization)
        rows += fold_metric_rows(name, predictions[name])
        candidates.append({'model': name, 'C': regularization})
    return rows, predictions, pd.DataFrame(candidates)
