"""등급 순서를 쓰는 stage 2: 융합 헤드 쪽으로 수축시킨 연속비(continuation-ratio) 로짓.

normal → nonsevere → severe 를 'AS 가 있는가' 와 'AS 라면 severe 인가' 두 이진 단계로 나눠, 둘째 단계는 AS 행으로만 맞춘다.
입력을 각 헤드의 단계별 로짓으로 바꾸면 융합 헤드 칸이 단위 계수일 때 헤드 확률이 그대로 나와, 정칙화를 세게 걸수록 헤드로 수렴한다.
누적 로짓(proportional odds)은 한 방향 점수라 3클래스 softmax 헤드를 재현하지 못해 이 수렴을 잃는다.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from gated_models.stacking import LOG_FLOOR

# matched: 단계마다 세 헤드의 그 단계 로짓, all: 세 헤드의 두 단계 로짓 여섯 개 전부.
ORDINAL_INPUT_SETS = ('matched', 'all')
HEAD_STREAMS = ('head', 'radiomics_head', 'dl_head')
N_STEPS = 2
ORDINAL_MAX_ITER = 1000


def step_logits(proba):
    """3클래스 확률을 `[log((p1+p2)/p0), log(p2/p1)]` 로 바꾼다."""
    p = np.clip(np.asarray(proba, dtype=float), LOG_FLOOR, 1.0)
    return np.column_stack([np.log(p[:, 1] + p[:, 2]) - np.log(p[:, 0]), np.log(p[:, 2]) - np.log(p[:, 1])])


def continuation_inputs(outputs, input_set):
    """단계별 입력 행렬 두 개. 첫 열이 융합 헤드의 그 단계 로짓이라 수축의 목표가 거기에 걸린다."""
    logits = [step_logits(outputs[stream]) for stream in HEAD_STREAMS]
    if input_set == 'matched':
        return [np.column_stack([block[:, step] for block in logits]) for step in range(N_STEPS)]
    if input_set == 'all':
        return [np.column_stack([logits[0][:, step], logits[0][:, 1 - step], *(block for block in logits[1:])])
                for step in range(N_STEPS)]
    raise ValueError(f"모르는 ordinal 입력 {input_set} (가능: {', '.join(ORDINAL_INPUT_SETS)})")


class AnchoredBinaryLogit:
    """목적함수 `Σ BCE + (1/2C)·(‖w − w₀‖² + b²)` 의 이진 로지스틱 회귀. 절편도 벌점에 넣어야 `C → 0` 에서 앵커로 간다."""

    def __init__(self, weight, C=1.0, max_iter=ORDINAL_MAX_ITER):
        if C <= 0:
            raise ValueError(f"C 가 {C} 다")
        self.weight = np.asarray(weight, dtype=float)
        self.C = C
        self.max_iter = max_iter
        self.coef_ = None
        self.intercept_ = None

    def _objective(self, theta, X, y):
        coef, intercept = theta[:-1], theta[-1]
        eta = X @ coef + intercept
        loss = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        residual = coef - self.weight
        loss += (float(residual @ residual) + intercept ** 2) / (2.0 * self.C)
        error = expit(eta) - y
        return loss, np.concatenate([X.T @ error + residual / self.C, [error.sum() + intercept / self.C]])

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        if X.shape[1] != len(self.weight):
            raise ValueError(f"입력이 {X.shape[1]}차원인데 앵커는 {len(self.weight)}차원이다")
        start = np.concatenate([self.weight, [0.0]])
        result = minimize(self._objective, start, args=(X, np.asarray(y, dtype=float)), method='L-BFGS-B', jac=True,
                          options={'maxiter': self.max_iter})
        if not result.success:
            raise RuntimeError(f"단계 회귀가 수렴하지 않았다 (C={self.C}): {result.message}")
        self.coef_, self.intercept_ = result.x[:-1], float(result.x[-1])
        return self

    def decision_function(self, X):
        if self.coef_ is None:
            raise RuntimeError("fit 을 먼저 부른다")
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


class HeadAnchoredContinuationRatio:
    """두 단계 각각을 융합 헤드의 그 단계 로짓 쪽으로 수축시킨 연속비 모형. 어떤 계수에서도 확률이 일관된다."""

    def __init__(self, input_set, C=1.0):
        if input_set not in ORDINAL_INPUT_SETS:
            raise ValueError(f"모르는 ordinal 입력 {input_set} (가능: {', '.join(ORDINAL_INPUT_SETS)})")
        self.input_set = input_set
        self.C = C
        self.steps_ = None

    def fit(self, steps, y):
        y = np.asarray(y, dtype=int)
        unknown = sorted(set(y.tolist()) - {0, 1, 2})
        if unknown:
            raise ValueError(f"모르는 라벨 {unknown} (기대 0~2)")
        has_as = y >= 1
        self.steps_ = []
        for X, rows, target in ((steps[0], slice(None), has_as), (steps[1], has_as, y[has_as] == 2)):
            anchor = np.zeros(X.shape[1])
            anchor[0] = 1.0
            self.steps_.append(AnchoredBinaryLogit(anchor, C=self.C).fit(X[rows], target.astype(int)))
        return self

    def predict_proba(self, steps):
        if self.steps_ is None:
            raise RuntimeError("fit 을 먼저 부른다")
        any_as = expit(self.steps_[0].decision_function(steps[0]))
        severe = expit(self.steps_[1].decision_function(steps[1]))
        return np.column_stack([1.0 - any_as, any_as * (1.0 - severe), any_as * severe])


def fit_and_predict_ordinal(training, target, input_set, regularization):
    """`training` 의 held-out 출력으로 맞춰 `target` 행의 확률을 낸다. `target` 의 라벨은 쓰지 않는다."""
    model = HeadAnchoredContinuationRatio(input_set, C=regularization)
    model.fit(continuation_inputs(training, input_set), training['y'])
    return model.predict_proba(continuation_inputs(target, input_set))
