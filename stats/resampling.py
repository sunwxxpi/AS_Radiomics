"""부트스트랩 재표본과 그 위에서 도는 구간추정·짝비교·다중비교 보정."""

import numpy as np


def stratified_resample_indices(y_true, n_bootstrap, random_state):
    """정답 클래스별 표본 수를 유지한 채 환자 단위로 복원추출한 인덱스 `(n_bootstrap, n)`.

    모든 갈래가 이 배열 하나를 같이 써야 Δ 검정이 동일 재표본 위에서 이뤄지고,
    accuracy 와 exact agreement 처럼 정의가 같은 지표의 구간도 서로 어긋나지 않는다.
    """
    generator = np.random.default_rng(random_state)
    strata = [np.flatnonzero(y_true == label) for label in np.unique(y_true)]
    drawn = [stratum[generator.integers(0, stratum.size, size=(n_bootstrap, stratum.size))]
             for stratum in strata]
    return np.concatenate(drawn, axis=1)


def percentile_ci(samples, confidence=0.95):
    """percentile 방식 신뢰구간."""
    tail = (1.0 - confidence) / 2.0 * 100.0
    return float(np.percentile(samples, tail)), float(np.percentile(samples, 100.0 - tail))


def two_sided_p_value(differences):
    """부트스트랩 차이 분포를 0 에 견준 양측 p 값.

    한쪽 꼬리에 하나도 안 걸린 경우까지 0 으로 보고하지 않게 `(r+1)/(B+1)` 로 센다.
    """
    differences = np.asarray(differences, dtype=float)
    # NaN 은 양쪽 꼬리 어디에도 안 걸려 가장 작은 p 를 내므로, 정의되지 않은 지표가 최대 유의로 보고된다.
    if not np.isfinite(differences).all():
        raise ValueError('부트스트랩 차이에 NaN 이나 무한대가 있다')
    total = differences.size
    at_or_below = np.count_nonzero(differences <= 0)
    at_or_above = np.count_nonzero(differences >= 0)
    tail = min((at_or_below + 1) / (total + 1), (at_or_above + 1) / (total + 1))
    return float(min(1.0, 2.0 * tail))


def holm_bonferroni(p_values):
    """Holm–Bonferroni 조정 p 값을 입력 순서 그대로 돌려준다."""
    p_values = np.asarray(p_values, dtype=float)
    # max(running, nan) 이 running 을 돌려줘 NaN 이 조용히 사라지고 유의한 값으로 바뀐다.
    if not np.isfinite(p_values).all():
        raise ValueError('p 값에 NaN 이나 무한대가 있다')
    order = np.argsort(p_values, kind='stable')
    adjusted = np.empty(p_values.size, dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (p_values.size - rank) * p_values[index])
        adjusted[index] = min(running, 1.0)
    return adjusted
