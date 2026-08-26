"""분류 헤드의 마지막 선형층으로 수축시킨 다항 로지스틱 회귀.

stage 2 는 헤드가 낸 표현 위에서 분류기를 처음부터 다시 맞추므로 헤드보다 못한 것이 기본값이다.
계수를 헤드 쪽으로 당겨 두면 정칙화를 세게 걸수록 헤드에 수렴해, 고른 값이 무엇이든 헤드 아래로는 안 내려간다.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

ANCHORED_MAX_ITER = 1000


def scale_anchor(weight, bias, mean, scale):
    """원래 좌표계의 `(weight, bias)` 를 `StandardScaler` 가 옮긴 좌표계로 바꾼다.

    stage 2 분류기는 표준화된 특징을 받는데 헤드의 가중치는 표준화 전 표현에 걸려 있어, 그대로 두면 다른 함수를 가리킨다.
    `scale` 이 1 로 놓이는 분산 0 특징은 표준화가 상수 0 을 내므로 그 몫이 절편으로 넘어간다.
    """
    weight = np.asarray(weight, dtype=float)
    return weight * np.asarray(scale, dtype=float), np.asarray(bias, dtype=float) + weight @ np.asarray(mean,
                                                                                                        dtype=float)


class HeadAnchoredLogisticRegression:
    """계수를 `(weight, bias)` 쪽으로 수축시킨 다항 로지스틱 회귀.

    목적함수가 `Σ CE + (1/2C)·(‖W − W₀‖² + ‖b − b₀‖²)` 라 `C` 의 뜻이 sklearn 과 같다 — 작을수록 세게 건다.
    sklearn 과 달리 절편도 벌점에 넣는다. 빼면 `C → 0` 에서 절편만 자유로워 헤드로 수렴하지 않는다.
    softmax 를 쓰는 것은 헤드 자신이 softmax 라서다 — 다른 갈래의 LR 이 쓰는 one-vs-rest 로는 헤드를 재현할 수 없다.
    """

    def __init__(self, weight, bias, C=1.0, max_iter=ANCHORED_MAX_ITER):
        self.weight = np.asarray(weight, dtype=float)
        self.bias = np.asarray(bias, dtype=float)
        if self.weight.ndim != 2 or self.bias.shape != (self.weight.shape[0],):
            raise ValueError(f"헤드 가중치가 {self.weight.shape} 인데 절편이 {self.bias.shape} 다")
        if C <= 0:
            raise ValueError(f"C 가 {C} 다")

        self.C = C
        self.max_iter = max_iter
        self.classes_ = np.arange(self.weight.shape[0])
        self.coef_ = None
        self.intercept_ = None

    def _unpack(self, theta):
        n_classes, n_features = self.weight.shape
        return theta[:n_classes * n_features].reshape(n_classes, n_features), theta[n_classes * n_features:]

    def _objective(self, theta, X, onehot):
        coef, intercept = self._unpack(theta)
        logits = X @ coef.T + intercept
        loss = float(np.sum(logsumexp(logits, axis=1) - np.sum(logits * onehot, axis=1)))
        residual_coef, residual_intercept = coef - self.weight, intercept - self.bias
        loss += (float(np.sum(residual_coef ** 2)) + float(np.sum(residual_intercept ** 2))) / (2.0 * self.C)

        error = softmax(logits, axis=1) - onehot
        gradient_coef = error.T @ X + residual_coef / self.C
        gradient_intercept = error.sum(axis=0) + residual_intercept / self.C
        return loss, np.concatenate([gradient_coef.ravel(), gradient_intercept])

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        n_classes, n_features = self.weight.shape
        if X.shape[1] != n_features:
            raise ValueError(f"입력이 {X.shape[1]}차원인데 헤드는 {n_features}차원을 받는다 — "
                             f"특징 선택이 걸렸거나 다른 표현이다")
        unknown = sorted(set(y.tolist()) - set(range(n_classes)))
        if unknown:
            raise ValueError(f"헤드가 모르는 라벨 {unknown} 이 있다 (기대 0~{n_classes - 1})")

        onehot = np.zeros((len(y), n_classes))
        onehot[np.arange(len(y)), y] = 1.0
        start = np.concatenate([self.weight.ravel(), self.bias])
        result = minimize(self._objective, start, args=(X, onehot), method='L-BFGS-B', jac=True,
                          options={'maxiter': self.max_iter})
        # 수렴 못 한 계수도 확률은 내므로, 안 막으면 어느 후보가 덜 맞춰진 것인지 성적만 보고는 못 가린다.
        if not result.success:
            raise RuntimeError(f"수축 회귀가 수렴하지 않았다 (C={self.C}): {result.message}")

        self.coef_, self.intercept_ = self._unpack(result.x)
        return self

    def predict_proba(self, X):
        if self.coef_ is None:
            raise RuntimeError("fit 을 먼저 부른다")
        return softmax(np.asarray(X, dtype=float) @ self.coef_.T + self.intercept_, axis=1)
