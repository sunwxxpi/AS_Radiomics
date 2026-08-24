"""갈래마다 다른 확률 CSV 를 `case_id` · 정답 · 확률 세 가지로 통일한다.

저장된 CSV 만 읽으므로 이 계층은 test 영상을 다시 열지 않는다.
"""

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from stats.metrics import CLASS_LABELS, N_CLASSES, predicted_indices

LAYOUTS = ('dl', 'radiomics', 'ensemble', 'gated_mlp')

# 정규화되지 않은 값은 합이 1 에서 크게 벗어나므로 이 폭이면 걸린다. 소수점 몇 자리로 반올림해 저장한 CSV 는 통과해야 해서 더 좁히지 않는다.
PROBABILITY_TOLERANCE = 1e-3


@dataclass(frozen=True)
class SourceSpec:
    """확률 CSV 한 벌이 어느 갈래의 어느 열에 있는지.

    `model` 은 한 CSV 가 분류기 여러 개의 확률을 담는 `radiomics` · `ensemble` 레이아웃에서 열 이름의 접두사가 된다.
    `features` 는 `case_id` 가 없는 `gated_mlp` 레이아웃에서 행 순서를 되살릴 특징 CSV 경로다.
    """

    name: str
    layout: str
    path: str
    model: str = None
    features: str = None


@dataclass(frozen=True)
class ProbabilityTable:
    """한 갈래의 test 예측. 행은 `case_id` 오름차순이다."""

    name: str
    case_ids: np.ndarray
    y_true: np.ndarray
    y_proba: np.ndarray


def _read_csv(path, spec):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{spec.name}: 확률 CSV 를 찾을 수 없다: {path}")
    return pd.read_csv(path)


def _require_columns(frame, columns, spec, path):
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{spec.name}: {path} 에 필요한 컬럼이 없다: {', '.join(missing)}")


def _require_model(spec):
    if not spec.model:
        raise ValueError(f"{spec.name}: {spec.layout} 레이아웃은 어느 분류기의 열을 읽을지 model 이 있어야 한다")
    return spec.model


def _read_dl(spec):
    """`dl_cls_test.py` 가 남긴 `probs/{run}.csv`."""
    frame = _read_csv(spec.path, spec)
    columns = [f'proba_{label}' for label in CLASS_LABELS]
    _require_columns(frame, ['case_id', 'true_label_str'] + columns, spec, spec.path)
    return frame['case_id'], frame['true_label_str'], frame[columns].to_numpy(dtype=float), None


def _read_radiomics(spec):
    """`file_handler.save_prediction_results` 가 남긴 `test_cases_prediction_results.csv`."""
    frame = _read_csv(spec.path, spec)
    model = _require_model(spec)
    columns = [f'{model}_{label}_probability' for label in CLASS_LABELS]
    _require_columns(frame, ['case_id', 'actual_label', f'{model}_predicted'] + columns, spec, spec.path)
    return (frame['case_id'], frame['actual_label'], frame[columns].to_numpy(dtype=float),
            frame[f'{model}_predicted'])


def _read_ensemble(spec):
    """`utils/ensemble.py` 가 남긴 `ensemble_results_fold_{fold}.csv`."""
    frame = _read_csv(spec.path, spec)
    model = _require_model(spec)
    columns = [f'{model}_proba_{label}' for label in CLASS_LABELS]
    _require_columns(frame, ['case_id', 'true_label_str', f'{model}_predicted'] + columns, spec, spec.path)
    return (frame['case_id'], frame['true_label_str'], frame[columns].to_numpy(dtype=float),
            frame[f'{model}_predicted'])


def _read_gated_mlp(spec):
    """`gated_pipeline.py` 가 남긴 `gated_fusion_predictions.csv`.

    `case_id` 가 없는 옛 실행의 CSV 는 특징 CSV 의 test 행 순서로 되살리는데, 되살린 짝은 정답 라벨 전량 대조로만 확인할 수 있어 한 건이라도 어긋나면 멈춘다.
    """
    frame = _read_csv(spec.path, spec)
    columns = [f'prob_{label}' for label in CLASS_LABELS]
    _require_columns(frame, ['true_label', 'predicted_label'] + columns, spec, spec.path)

    if 'case_id' in frame.columns:
        return frame['case_id'], frame['true_label'], frame[columns].to_numpy(dtype=float), frame['predicted_label']

    if not spec.features:
        raise ValueError(f"{spec.name}: case_id 가 없는 CSV 는 행 순서를 되살릴 특징 CSV 경로(features)가 있어야 한다")

    features = _read_csv(spec.features, spec)
    _require_columns(features, ['case_id', 'severity'], spec, spec.features)

    if len(features) != len(frame):
        raise ValueError(
            f"{spec.name}: 확률 {len(frame)} 행과 특징 {len(features)} 행의 수가 달라 행 순서로 짝지을 수 없다"
        )

    mismatched = np.flatnonzero(features['severity'].to_numpy() != frame['true_label'].to_numpy())
    if mismatched.size:
        examples = [f"{features['case_id'].iat[i]}: 특징={features['severity'].iat[i]} vs 확률={frame['true_label'].iat[i]}"
                    for i in mismatched[:5]]
        raise ValueError(
            f"{spec.name}: 특징 CSV 의 test 행 순서로 붙인 정답이 {mismatched.size}건 어긋난다 ({'; '.join(examples)})"
        )

    return features['case_id'], frame['true_label'], frame[columns].to_numpy(dtype=float), frame['predicted_label']


_READERS = {
    'dl': _read_dl,
    'radiomics': _read_radiomics,
    'ensemble': _read_ensemble,
    'gated_mlp': _read_gated_mlp,
}


def _encode_labels(labels, spec, what):
    unknown = sorted({str(label) for label in labels} - set(CLASS_LABELS))
    if unknown:
        raise ValueError(f"{spec.name}: {what} 에 모르는 클래스가 있다: {', '.join(unknown)}")
    return np.array([CLASS_LABELS.index(label) for label in labels], dtype=int)


def load_source(spec):
    """확률 CSV 한 벌을 읽어 표준형으로 돌려준다."""
    if spec.layout not in LAYOUTS:
        raise ValueError(f"{spec.name}: 알 수 없는 레이아웃 {spec.layout} (가능: {', '.join(LAYOUTS)})")

    case_ids, labels, y_proba, stored_predictions = _READERS[spec.layout](spec)

    case_ids = np.asarray(case_ids, dtype=object)
    duplicated = pd.Index(case_ids).duplicated()
    if duplicated.any():
        raise ValueError(f"{spec.name}: case_id 가 중복된다: {', '.join(sorted(set(case_ids[duplicated])))}")

    if not np.isfinite(y_proba).all():
        raise ValueError(f"{spec.name}: 확률에 결측이나 무한대가 있다")

    # 로짓을 그대로 저장한 갈래는 argmax 가 같아 accuracy 는 멀쩡한데, 행마다 다른 만큼 밀려 있어 열 안의 순위가 깨지고 AUROC 만 조용히 어긋난다.
    outside = np.flatnonzero(((y_proba < -PROBABILITY_TOLERANCE) | (y_proba > 1.0 + PROBABILITY_TOLERANCE)).any(axis=1))
    if outside.size:
        raise ValueError(f"{spec.name}: 확률이 [0, 1] 밖인 행이 {outside.size}건 있다 (예: {case_ids[outside[0]]})")

    row_sums = y_proba.sum(axis=1)
    worst = int(np.argmax(np.abs(row_sums - 1.0)))
    if abs(row_sums[worst] - 1.0) > PROBABILITY_TOLERANCE:
        raise ValueError(f"{spec.name}: 행별 확률 합이 1 이 아니다 (예: {case_ids[worst]} 합={row_sums[worst]:.9g})")

    y_true = _encode_labels(labels, spec, '정답 라벨')

    # 클래스가 빠진 코호트에서는 one-vs-rest AUROC 가 NaN 이고, 그 NaN 이 Δ 검정에서 가장 작은 p 로 보고된다.
    absent = [CLASS_LABELS[index] for index in range(N_CLASSES) if not np.any(y_true == index)]
    if absent:
        raise ValueError(f"{spec.name}: 정답에 한 건도 없는 클래스가 있다: {', '.join(absent)}")

    y_pred = predicted_indices(y_proba)

    # 저장된 예측 라벨과 argmax 가 갈리면, 재표본마다 argmax 를 다시 잡는 이 계층의 수치가 원본 요약과 어긋난다.
    if stored_predictions is not None:
        disagreeing = np.flatnonzero(_encode_labels(stored_predictions, spec, '예측 라벨') != y_pred)
        if disagreeing.size:
            examples = [f"{case_ids[i]}: 저장={stored_predictions.iat[i]} vs argmax={CLASS_LABELS[y_pred[i]]}"
                        for i in disagreeing[:5]]
            raise ValueError(
                f"{spec.name}: 저장된 예측 라벨이 확률의 argmax 와 {disagreeing.size}건 다르다 ({'; '.join(examples)})"
            )

    order = np.argsort(case_ids)
    return ProbabilityTable(spec.name, case_ids[order], y_true[order], y_proba[order])


def load_sources(specs):
    """여러 갈래를 읽고 `case_id` 집합과 정답이 전부 같은지 대조한다.

    갈래끼리 짝지어 견주려면 같은 케이스 집합 위에 서 있어야 하므로 하나라도 어긋나면 멈춘다.
    """
    if not specs:
        raise ValueError("읽을 확률 CSV 가 하나도 없다")

    tables = [load_source(spec) for spec in specs]
    reference = tables[0]

    for table in tables[1:]:
        if not np.array_equal(table.case_ids, reference.case_ids):
            only_here = sorted(set(table.case_ids) - set(reference.case_ids))
            only_there = sorted(set(reference.case_ids) - set(table.case_ids))
            raise ValueError(
                f"{table.name} 과 {reference.name} 의 case_id 가 다르다: "
                f"{table.name} 에만 {len(only_here)}건 (예: {only_here[:5]}), "
                f"{reference.name} 에만 {len(only_there)}건 (예: {only_there[:5]})"
            )
        differing = np.flatnonzero(table.y_true != reference.y_true)
        if differing.size:
            examples = [f"{table.case_ids[i]}: {table.name}={CLASS_LABELS[table.y_true[i]]} vs "
                        f"{reference.name}={CLASS_LABELS[reference.y_true[i]]}" for i in differing[:5]]
            raise ValueError(f"{table.name} 과 {reference.name} 의 정답 라벨이 {differing.size}건 다르다 ({'; '.join(examples)})")

    return tables
