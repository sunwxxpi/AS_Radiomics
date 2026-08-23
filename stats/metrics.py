"""저장된 예측 확률에서 논문 표가 요구하는 지표를 계산한다.

AUROC 는 one-vs-rest 이고 macro 는 클래스별 값의 산술평균이다 — `trainer/train.py` 의 평가 규약과 같다.
예측 라벨은 확률의 argmax 로 정하므로 부트스트랩 재표본마다 모델을 다시 부를 일이 없다.
"""

import numpy as np
from sklearn.metrics import roc_auc_score

# 이 순서가 곧 서열이라 quadratic weighted kappa 의 penalty 가 여기에 걸린다.
CLASS_LABELS = ('normal', 'nonsevere', 'severe')

N_CLASSES = len(CLASS_LABELS)


def predicted_indices(y_proba):
    """확률 행렬에서 예측 클래스 인덱스."""
    return np.argmax(y_proba, axis=1)


def confusion_counts(y_true, y_pred):
    """행이 정답, 열이 예측인 혼동행렬."""
    flat = np.bincount(y_true * N_CLASSES + y_pred, minlength=N_CLASSES * N_CLASSES)
    return flat.reshape(N_CLASSES, N_CLASSES)


def _safe_divide(numerator, denominator):
    """분모가 0 인 자리는 0 으로 둔다 — sklearn 의 `zero_division=0` 과 같다."""
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def classwise_from_confusion(confusion):
    """혼동행렬에서 클래스별 one-vs-rest 지표."""
    total = confusion.sum()
    true_positive = np.diag(confusion).astype(float)
    false_negative = confusion.sum(axis=1) - true_positive
    false_positive = confusion.sum(axis=0) - true_positive
    true_negative = total - true_positive - false_negative - false_positive

    return {
        'sensitivity': _safe_divide(true_positive, true_positive + false_negative),
        'specificity': _safe_divide(true_negative, true_negative + false_positive),
        'precision': _safe_divide(true_positive, true_positive + false_positive),
        'f1': _safe_divide(2 * true_positive, 2 * true_positive + false_positive + false_negative),
    }


def one_vs_rest_auroc(y_true, y_proba):
    """클래스마다 나머지 전부를 음성으로 둔 AUROC.

    한 클래스만 있는 정답에서는 sklearn 이 경고와 함께 NaN 을 돌려준다 — 계층 부트스트랩이 클래스별 표본 수를 유지하고,
    애초에 클래스가 다 있는지는 확률을 읽는 자리에서 막는 이유다.
    """
    return np.array([roc_auc_score((y_true == index).astype(int), y_proba[:, index])
                     for index in range(N_CLASSES)], dtype=float)


def _kappa(observed, expected, weights):
    """가중치 행렬로 정의한 kappa. 가중치가 모두 0 인 기대표는 kappa 가 정의되지 않는다."""
    denominator = float((weights * expected).sum())
    if denominator == 0.0:
        return float('nan')
    return 1.0 - float((weights * observed).sum()) / denominator


def agreement_from_confusion(confusion):
    """TTE 기준과의 일치도 — exact agreement 와 두 kappa."""
    total = confusion.sum()
    expected = np.outer(confusion.sum(axis=1), confusion.sum(axis=0)) / total
    index = np.arange(N_CLASSES)
    disagreement = (index[:, None] != index[None, :]).astype(float)
    quadratic = (index[:, None] - index[None, :]) ** 2 / (N_CLASSES - 1) ** 2

    return {
        'exact_agreement': float(np.trace(confusion)) / total,
        'cohen_kappa': _kappa(confusion, expected, disagreement),
        'quadratic_weighted_kappa': _kappa(confusion, expected, quadratic),
    }


def metrics_from_predictions(y_true, y_proba):
    """정답·확률 한 벌에서 표가 요구하는 지표를 한 번에 낸다.

    `overall` · `classwise` · `agreement` 세 묶음을 같은 혼동행렬 위에서 계산하므로
    Table 3 의 accuracy 와 Table 5 의 exact agreement 가 갈릴 수 없다.
    """
    confusion = confusion_counts(y_true, predicted_indices(y_proba))
    classwise = classwise_from_confusion(confusion)
    classwise['auroc'] = one_vs_rest_auroc(y_true, y_proba)

    return {
        'overall': {
            'accuracy': float(np.trace(confusion)) / confusion.sum(),
            'macro_f1': float(classwise['f1'].mean()),
            'macro_auroc': float(classwise['auroc'].mean()),
        },
        'classwise': classwise,
        'agreement': agreement_from_confusion(confusion),
    }
