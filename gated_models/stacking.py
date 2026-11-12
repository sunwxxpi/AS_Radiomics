"""stage 1 의 held-out 출력 위에서 융합 헤드 쪽으로 수축시킨 다항 LR 을 맞추는 cross-fitted stacking.

stage 2 의 입력은 fold 모델이 학습에 안 쓴 케이스에 낸 클래스 log-확률이다.
fold 모델마다 표현의 좌표계가 달라 표현 자체는 fold 를 넘어 이어 붙일 수 없고, 학습 행의 표현은 그 행을 외운 값이다.
"""

import os

import numpy as np
import pandas as pd

from gated_models.end_to_end import (AUXILIARY_VALUE_COLUMNS, DEVELOPMENT_GATE_OUTPUTS_CSV_NAME,
                                     DEVELOPMENT_PROBS_CSV_NAME, GATE_MEAN_COLUMN, PROBABILITY_VALUE_COLUMNS)
from gated_models.head_anchored import HeadAnchoredLogisticRegression
from stats.metrics import CLASS_LABELS
from trainer.development_cv import (FoldPrediction, check_fold_agreement, fold_metric_rows, paired_delta_rows,
                                    select_classifier, summarize)

# `network` 는 망 안의 세 헤드만 받고, `external` 은 융합 헤드에 따로 학습한 Radiomics-only 분류기를 붙인다.
# 동률이면 앞선 후보를 고르므로 이 순서와 `C_ORDER` 가 선택 규칙의 일부다.
INPUT_SETS = ('network', 'external')
C_ORDER = (1e-3, 1e-4, 1e-2, 1e-1, 1.0)
STAGE1_HEAD_NAME = 'Stage1Head'
LOG_FLOOR = 1e-7


def candidate_name(input_set, regularization):
    return f'Stacking[{input_set}](C={regularization:g})'


def stack_inputs(head, extras):
    """융합 헤드 확률 뒤에 나머지 흐름의 확률을 붙인 log-확률 행렬. 앞 칸들이 융합 헤드라 수축의 목표가 거기에 걸린다."""
    return np.hstack([np.log(np.clip(block, LOG_FLOOR, 1.0)) for block in (head, *extras)])


def fit_stack(X, y, regularization):
    """융합 헤드 칸은 단위행렬, 나머지 칸은 0 쪽으로 수축시킨 다항 LR. `C` 가 작을수록 융합 헤드의 확률 그대로다."""
    n_classes = len(CLASS_LABELS)
    anchor = np.hstack([np.eye(n_classes), np.zeros((n_classes, X.shape[1] - n_classes))])
    return HeadAnchoredLogisticRegression(anchor, np.zeros(n_classes), C=regularization).fit(X, y)


def cross_fit(X, y, folds, case_ids, regularization):
    """fold 마다 나머지 fold 의 행으로 맞춰 그 fold 를 예측한다."""
    predictions = []
    for fold in sorted(set(folds.tolist())):
        held_out = folds == fold
        model = fit_stack(X[~held_out], y[~held_out], regularization)
        predictions.append(FoldPrediction(fold, case_ids[held_out], y[held_out], model.predict_proba(X[held_out])))
    return predictions


def select_rows(outputs, mask):
    """`outputs` 의 모든 흐름에서 같은 행만 남긴다."""
    return {key: value[mask] for key, value in outputs.items()}


def fit_and_predict(training, target, input_set, regularization, training_radiomics_only=None,
                    target_radiomics_only=None):
    """`training` 의 held-out 출력 전부로 stage 2 를 맞춰 `target` 행의 확률을 낸다. `target` 의 라벨은 쓰지 않는다."""
    X = stack_inputs(training['head'], extra_streams(training, input_set, training_radiomics_only))
    model = fit_stack(X, training['y'], regularization)
    return model.predict_proba(stack_inputs(target['head'], extra_streams(target, input_set, target_radiomics_only)))


def load_stage1_outputs(directory, fold_of_case):
    """stage 1 한 실행의 fold held-out 출력을 `case_id` 순으로 읽는다.

    fold 가 다 돌아 배정의 전 케이스가 있어야 한다. 융합 헤드 확률과 gate 출력은 다른 파일이라, 둘이 같은 케이스 · 같은 fold · 같은 라벨을 가리키는지도 본다.
    """
    frames = {}
    for name in (DEVELOPMENT_PROBS_CSV_NAME, DEVELOPMENT_GATE_OUTPUTS_CSV_NAME):
        path = os.path.join(directory, name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"stage 1 의 held-out 출력을 찾을 수 없다: {path}")
        frame = pd.read_csv(path)
        check_fold_agreement(frame, fold_of_case, path)
        frames[name] = frame.sort_values('case_id').reset_index(drop=True)

    head, gate = frames[DEVELOPMENT_PROBS_CSV_NAME], frames[DEVELOPMENT_GATE_OUTPUTS_CSV_NAME]
    keys = ['case_id', 'fold', 'true_label']
    if not head[keys].equals(gate[keys]):
        raise RuntimeError(f"{directory}: 융합 헤드 확률과 gate 출력의 케이스 · fold · 라벨이 다르다")
    unknown = sorted(set(head['true_label']) - set(CLASS_LABELS))
    if unknown:
        raise ValueError(f"{directory}: 모르는 라벨 {unknown}")

    return {
        'case_ids': head['case_id'].to_numpy(dtype=object),
        'folds': head['fold'].to_numpy(dtype=int),
        'y': head['true_label'].map({label: index for index, label in enumerate(CLASS_LABELS)}).to_numpy(dtype=int),
        'head': head[list(PROBABILITY_VALUE_COLUMNS)].to_numpy(dtype=float),
        'radiomics_head': gate[list(AUXILIARY_VALUE_COLUMNS['radiomics'])].to_numpy(dtype=float),
        'dl_head': gate[list(AUXILIARY_VALUE_COLUMNS['dl'])].to_numpy(dtype=float),
        'gate_mean': gate[GATE_MEAN_COLUMN].to_numpy(dtype=float),
    }


def extra_streams(outputs, input_set, radiomics_only=None):
    """그 입력 묶음이 융합 헤드 뒤에 붙이는 확률들. `radiomics_only` 는 `outputs` 와 같은 행 순서의 Radiomics-only held-out 확률이다."""
    if input_set == 'network':
        return [outputs['radiomics_head'], outputs['dl_head']]
    if input_set == 'external':
        if radiomics_only is None:
            raise ValueError("external 입력에는 Radiomics-only 의 held-out 확률이 필요하다")
        return [radiomics_only]
    raise ValueError(f"모르는 stage 2 입력 {input_set} (가능: {', '.join(INPUT_SETS)})")


def head_predictions(outputs):
    """stage 1 융합 헤드의 fold held-out 예측."""
    return [FoldPrediction(fold, outputs['case_ids'][outputs['folds'] == fold], outputs['y'][outputs['folds'] == fold],
                           outputs['head'][outputs['folds'] == fold])
            for fold in sorted(set(outputs['folds'].tolist()))]


def evaluate_candidates(outputs, input_sets, radiomics_only=None, c_order=C_ORDER):
    """입력 묶음 × `C` 후보를 같은 fold 로 잰다. `(fold 별 지표 행, {후보 이름: fold 예측}, 후보 표)` 를 돌려준다.

    후보 표의 순서가 동률을 가르는 순서다.
    """
    rows, predictions, candidates = [], {}, []
    for input_set in input_sets:
        X = stack_inputs(outputs['head'], extra_streams(outputs, input_set, radiomics_only))
        for regularization in c_order:
            name = candidate_name(input_set, regularization)
            predictions[name] = cross_fit(X, outputs['y'], outputs['folds'], outputs['case_ids'], regularization)
            rows += fold_metric_rows(name, predictions[name])
            candidates.append({'model': name, 'input_set': input_set, 'C': regularization})
    return rows, predictions, pd.DataFrame(candidates)


def select_candidate(rows, candidates):
    """fold 평균 macro-AUROC 가 가장 높은 후보를 고른다. `(표, 고른 후보의 행)` 을 돌려준다."""
    names = candidates['model'].tolist()
    chosen = select_classifier(rows, names)
    deltas = pd.DataFrame(paired_delta_rows(rows))[['model', 'macro_auroc_delta_mean', 'folds_ahead_of_best']]
    table = candidates.merge(summarize(rows), on='model').merge(deltas, on='model')
    table = table.set_index('model').loc[names].reset_index()
    table['selected'] = table['model'] == chosen
    return table, table.loc[table['selected']].iloc[0]
