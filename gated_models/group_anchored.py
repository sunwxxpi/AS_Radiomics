"""융합 헤드에서 벗어난 정도에 group lasso 를 건 다항 로지스틱 회귀와, 그것으로 망의 세 헤드를 쌓는 stage 2.

제곱 벌점은 모든 헤드의 계수를 조금씩 움직이지만 group lasso 는 묶음을 통째로 0 에 두므로, stage 2 가 어느 헤드를 쓰는지가 계수에 그대로 남는다.
"""

import numpy as np
from scipy.special import softmax

from gated_models.stacking import stack_inputs
from stats.metrics import CLASS_LABELS

# 묶음의 순서. 앞의 셋은 그 헤드의 log-확률 칸들이고 마지막은 절편이다.
STACK_GROUPS = ('head', 'radiomics_head', 'dl_head', 'intercept')
# 동률이면 앞선 후보를 고르므로 벌점이 센 쪽, 곧 묶음이 더 많이 0 인 쪽이 이긴다.
STRENGTH_ORDER = (0.7, 0.5, 0.3, 0.2, 0.1, 0.05)
# stage 1 출력 dict 에서 fold 모델과 무관한 원본 특징 행렬이 놓이는 키.
RAW_KEY = 'raw'
GROUP_MAX_ITER = 200000
GROUP_TOLERANCE = 1e-6


class GroupAnchoredLogisticRegression:
    """`W − W₀` 의 입력 묶음마다, 그리고 절편의 벗어남에 group lasso 를 건 다항 로지스틱 회귀.

    목적함수는 `Σ CE + λ·Σ_g √|g|·‖Δ_g‖` 이고 `λ = strength × λ_max` 다.
    `λ_max` 는 그 학습 행에서 모든 묶음이 0 이 되는 가장 작은 벌점이라 `strength ≥ 1` 이면 `(weight, bias)` 와 정확히 같다.
    절편도 묶음으로 벌점에 넣는다. 빼면 벌점이 아무리 세도 절편이 움직여 헤드와 같아지지 않는다.
    """

    def __init__(self, weight, bias, groups, strength, max_iter=GROUP_MAX_ITER):
        self.weight = np.asarray(weight, dtype=float)
        self.bias = np.asarray(bias, dtype=float)
        if self.weight.ndim != 2 or self.bias.shape != (self.weight.shape[0],):
            raise ValueError(f"헤드 가중치가 {self.weight.shape} 인데 절편이 {self.bias.shape} 다")
        n_features = self.weight.shape[1]
        self.groups = [np.asarray(columns, dtype=int) for columns in groups]
        if sorted(np.concatenate(self.groups).tolist()) != list(range(n_features)):
            raise ValueError(f"묶음이 입력 {n_features}칸을 한 번씩 덮지 않는다")
        if strength <= 0:
            raise ValueError(f"strength 가 {strength} 다")

        self.strength = strength
        self.max_iter = max_iter
        self.classes_ = np.arange(self.weight.shape[0])
        # 절편을 설계 행렬의 마지막 칸으로 두어 한 묶음으로 다룬다.
        self._groups = self.groups + [np.array([n_features])]
        self._group_weights = np.array([np.sqrt(self.weight.shape[0] * len(columns)) for columns in self._groups])
        self.coef_ = None
        self.intercept_ = None
        self.penalty_ = None
        self.group_norms_ = None

    def _group_norms(self, matrix):
        return np.array([np.linalg.norm(matrix[:, columns]) for columns in self._groups])

    def _shrink(self, matrix, threshold):
        shrunk = np.zeros_like(matrix)
        for columns, norm, limit in zip(self._groups, self._group_norms(matrix), threshold * self._group_weights):
            if norm > limit:
                shrunk[:, columns] = matrix[:, columns] * (1.0 - limit / norm)
        return shrunk

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        n_classes, n_features = self.weight.shape
        if X.shape[1] != n_features:
            raise ValueError(f"입력이 {X.shape[1]}차원인데 헤드는 {n_features}차원을 받는다")
        unknown = sorted(set(y.tolist()) - set(range(n_classes)))
        if unknown:
            raise ValueError(f"헤드가 모르는 라벨 {unknown} 이 있다 (기대 0~{n_classes - 1})")

        design = np.hstack([X, np.ones((len(X), 1))])
        anchor = np.hstack([self.weight, self.bias[:, None]])
        onehot = np.zeros((len(y), n_classes))
        onehot[np.arange(len(y)), y] = 1.0

        def gradient(deviation):
            return (softmax(design @ (anchor + deviation).T, axis=1) - onehot).T @ design

        current = np.zeros_like(anchor)
        self.penalty_ = self.strength * float(np.max(self._group_norms(gradient(current)) / self._group_weights))
        if self.strength < 1:
            current = self._solve(gradient, current, 0.5 * np.linalg.norm(design, 2) ** 2)

        self.coef_, self.intercept_ = anchor[:, :-1] + current[:, :-1], anchor[:, -1] + current[:, -1]
        self.group_norms_ = self._group_norms(current)
        return self

    def _solve(self, gradient, start, lipschitz):
        """가속 근위 경사법. 진행 방향이 되돌아가면 가속을 처음부터 다시 건다 — log-확률 칸들이 서로 강하게 상관돼 그냥 두면 진동한다."""
        current, lookahead, momentum = start, start, 1.0
        for _ in range(self.max_iter):
            updated = self._shrink(lookahead - gradient(lookahead) / lipschitz, self.penalty_ / lipschitz)
            if lipschitz * np.linalg.norm(lookahead - updated) <= GROUP_TOLERANCE * self.penalty_:
                return updated
            if np.sum((lookahead - updated) * (updated - current)) > 0:
                momentum = 1.0
            next_momentum = (1.0 + np.sqrt(1.0 + 4.0 * momentum ** 2)) / 2.0
            lookahead = updated + (momentum - 1.0) / next_momentum * (updated - current)
            current, momentum = updated, next_momentum
        # 수렴 못 한 계수도 확률은 내므로, 안 막으면 어느 후보가 덜 맞춰진 것인지 성적만 보고는 못 가린다.
        raise RuntimeError(f"group lasso 회귀가 {self.max_iter}회 안에 수렴하지 않았다 (strength={self.strength})")

    def predict_proba(self, X):
        if self.coef_ is None:
            raise RuntimeError("fit 을 먼저 부른다")
        return softmax(np.asarray(X, dtype=float) @ self.coef_.T + self.intercept_, axis=1)


def stack_groups(n_classes, n_raw=0):
    """융합 헤드 · radiomics 헤드 · 영상 헤드의 log-확률 칸 묶음과, 그 뒤 원본 특징 하나에 묶음 하나씩."""
    heads = len(STACK_GROUPS) - 1
    return ([np.arange(index * n_classes, (index + 1) * n_classes) for index in range(heads)]
            + [np.array([heads * n_classes + index]) for index in range(n_raw)])


def fit_group_stack(X, y, strength):
    """융합 헤드 칸은 단위행렬, 나머지 칸은 0 에서 벗어난 정도에 group lasso 를 건 다항 LR. 헤드 세 칸 뒤의 열은 원본 특징으로 본다."""
    n_classes = len(CLASS_LABELS)
    n_heads = (len(STACK_GROUPS) - 1) * n_classes
    anchor = np.hstack([np.eye(n_classes), np.zeros((n_classes, X.shape[1] - n_classes))])
    return GroupAnchoredLogisticRegression(anchor, np.zeros(n_classes), stack_groups(n_classes, X.shape[1] - n_heads),
                                           strength).fit(X, y)


def network_inputs(outputs):
    return stack_inputs(outputs['head'], [outputs['radiomics_head'], outputs['dl_head']])


class GroupStack:
    """세 헤드의 log-확률과, `outputs` 에 `RAW_KEY` 가 있으면 그 원본 특징까지 받는 group lasso stage 2.

    원본 특징은 fold 모델과 무관한 값이라 held-out 행을 fold 를 넘어 이어 붙일 수 있다. 망의 표현은 fold 모델마다 좌표계가 달라 그럴 수 없다.
    """

    def __init__(self, strength):
        self.strength = strength
        self.model = None
        self._center = None
        self._scale = None

    def _inputs(self, outputs):
        X = network_inputs(outputs)
        if self._center is None:
            return X
        return np.hstack([X, (outputs[RAW_KEY] - self._center) / self._scale])

    def fit(self, outputs):
        if RAW_KEY in outputs:
            # 벌점이 계수 크기에 걸리므로 단위가 다른 특징을 그대로 넣으면 단위가 선택을 정한다.
            self._center, self._scale = outputs[RAW_KEY].mean(axis=0), outputs[RAW_KEY].std(axis=0)
            if np.any(self._scale == 0):
                raise ValueError(f"학습 행에서 값이 하나뿐인 원본 특징이 {int(np.sum(self._scale == 0))}개 있다")
        self.model = fit_group_stack(self._inputs(outputs), outputs['y'], self.strength)
        return self

    def predict_proba(self, outputs):
        if self.model is None:
            raise RuntimeError("fit 을 먼저 부른다")
        return self.model.predict_proba(self._inputs(outputs))


def fit_and_predict_group(training, target, strength):
    """`training` 의 held-out 출력 전부로 맞춰 `target` 행의 확률을 낸다. `target` 의 라벨은 쓰지 않는다."""
    return GroupStack(strength).fit(training).predict_proba(target)
