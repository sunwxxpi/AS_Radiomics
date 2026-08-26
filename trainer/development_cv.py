"""development 322 을 DL 학습과 같은 5-fold 로 갈라 분류기를 학습·예측한다.

test 를 열지 않고 조절 근거와 분류기 선택 근거를 만드는 자리다 — 학습 진입점은 development 로 fit 한 뒤 곧바로 test 를 평가하므로
여기서 나온 fold 별 성적 말고는 test 를 보지 않고 후보를 고를 방법이 없다.
"""

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import Config
from data.preprocessor import DataPreprocessor
from stats.metrics import CLASS_LABELS, N_CLASSES, metrics_from_predictions
from trainer.branches import build_fold_splits
from trainer.model_factory import ModelFactory

FOLD_METRICS = ('accuracy', 'macro_f1', 'macro_auroc')


@dataclass(frozen=True)
class FoldPrediction:
    """held-out fold 하나에 대한 예측. 행 순서는 그 fold 의 원래 순서다."""

    fold: int
    case_ids: np.ndarray
    y_true: np.ndarray
    y_proba: np.ndarray


def _check_class_order(label_encoder, model):
    """라벨 인코딩과 `predict_proba` 의 열 순서가 고정 순서와 같은지 본다.

    부분집합에 인코더를 다시 맞추거나 fold 에 클래스가 빠지면 열이 통째로 밀려 AUROC 만 조용히 어긋난다.
    """
    if list(label_encoder.classes_) != list(CLASS_LABELS):
        raise RuntimeError(f"클래스 순서가 {list(label_encoder.classes_)} 다 (기대 {list(CLASS_LABELS)})")
    if list(getattr(model, 'classes_', [])) != list(range(N_CLASSES)):
        raise RuntimeError(f"분류기가 학습한 클래스가 {list(model.classes_)} 다 (기대 {list(range(N_CLASSES))})")


def fit_predict_fold(train_df, val_df, model_names, fold, models=None):
    """fold 하나를 학습·예측해 `{분류기 이름: FoldPrediction}` 을 돌려준다.

    두 프레임은 `case_id` 를 인덱스로 갖고 `severity` 를 담고 있어야 한다.
    전처리(결측 대체·스케일링·특징 선택)는 `train_df` 로만 맞추고, 특징 선택 방법은 `Config.FEATURE_SELECTION_METHOD` 를 따른다.
    `models` 를 주면 그 분류기를 그대로 쓴다 — 후보마다 하이퍼파라미터가 다른 훑기는 `ModelFactory` 의 전역 설정으로 표현할 수 없다.
    """
    preprocessor = DataPreprocessor(Config)
    processed = preprocessor.prepare_data(train_df, val_df)

    models = dict(models) if models is not None else ModelFactory(Config).create_models(model_names)
    absent = [name for name in model_names if name not in models]
    if absent:
        raise RuntimeError(f"분류기를 만들 수 없다: {absent}")

    predictions = {}
    for name, model in models.items():
        model.fit(processed['x_train'], processed['y_train'])
        _check_class_order(preprocessor.label_encoder, model)
        predictions[name] = FoldPrediction(
            fold=fold,
            case_ids=np.asarray(processed['x_val'].index, dtype=object),
            y_true=np.asarray(processed['y_val'], dtype=int),
            y_proba=model.predict_proba(processed['x_val'])
        )
    return predictions


def cross_validate(development_df, fold_of_case, model_names, frame_of_fold=None):
    """fold 마다 학습·예측해 `{분류기 이름: [FoldPrediction, ...]}` 을 돌려준다.

    `frame_of_fold(fold)` 를 주면 fold 마다 그것이 돌려준 프레임으로 학습한다 — fold 모델별 embedding 을 갈아끼우는 자리다.
    분할은 `development_df` 로 한 번만 정하므로 돌려준 프레임의 `case_id` 순서가 그것과 같아야 한다.
    """
    splits = build_fold_splits(development_df, fold_of_case)

    predictions = {name: [] for name in model_names}
    for fold, (train_idx, val_idx) in splits:
        print(f"\n  === fold {fold}: train {len(train_idx)} / val {len(val_idx)} ===")
        frame = development_df if frame_of_fold is None else frame_of_fold(fold)
        if not np.array_equal(np.asarray(frame['case_id']), np.asarray(development_df['case_id'])):
            raise RuntimeError(f"fold {fold} 의 프레임이 원래와 다른 case_id 순서다 — 분할 위치가 다른 행을 가리킨다")
        indexed = frame.set_index('case_id')
        fold_predictions = fit_predict_fold(indexed.iloc[train_idx], indexed.iloc[val_idx], model_names, fold)
        for name, prediction in fold_predictions.items():
            predictions[name].append(prediction)

    return predictions


def align(predictions):
    """fold 별 예측을 `case_id` 오름차순으로 맞춘 `{fold: FoldPrediction}`."""
    aligned = {}
    for prediction in predictions:
        order = np.argsort(prediction.case_ids)
        aligned[prediction.fold] = FoldPrediction(
            fold=prediction.fold,
            case_ids=prediction.case_ids[order],
            y_true=prediction.y_true[order],
            y_proba=prediction.y_proba[order]
        )
    return aligned


def pooled(predictions):
    """fold 별 held-out 예측을 `case_id` 오름차순 한 벌로 이어 붙여 `(case_ids, folds, y_true, y_proba)` 로.

    fold 가 겹치면 같은 케이스가 두 번 들어가 평균이 그 케이스에 두 배 가중되므로 멈춘다.
    """
    aligned = align(predictions)
    case_ids = np.concatenate([aligned[fold].case_ids for fold in sorted(aligned)])
    folds = np.concatenate([np.full(len(aligned[fold].case_ids), fold) for fold in sorted(aligned)])
    y_true = np.concatenate([aligned[fold].y_true for fold in sorted(aligned)])
    y_proba = np.concatenate([aligned[fold].y_proba for fold in sorted(aligned)], axis=0)

    duplicated = sorted({case_id for case_id in case_ids[pd.Index(case_ids).duplicated()]})
    if duplicated:
        raise ValueError(f"fold 들이 같은 케이스를 {len(duplicated)}건 겹쳐 냈다: {duplicated[:5]}")

    order = np.argsort(case_ids)
    return case_ids[order], folds[order], y_true[order], y_proba[order]


def check_fold_agreement(frame, fold_of_case, path):
    """확률 CSV 한 벌의 케이스와 fold 가 배정과 같은지 본다.

    fold 가 갈리면 그 fold 를 학습에 쓴 모델이 그 행을 채점하게 돼 성적이 1.0 에 붙고, 결과만 보고는 어느 쪽이 맞는지 못 가린다.
    `fold` 열이 없는 CSV 는 케이스 집합까지만 본다.
    """
    duplicated = frame.loc[frame['case_id'].duplicated(), 'case_id'].tolist()
    if duplicated:
        raise ValueError(f"{path}: case_id 가 {len(duplicated)}건 겹친다: {duplicated[:5]}")

    if set(frame['case_id']) != set(fold_of_case):
        only_frame = sorted(set(frame['case_id']) - set(fold_of_case))
        only_assignment = sorted(set(fold_of_case) - set(frame['case_id']))
        raise ValueError(
            f"{path}: fold 배정과 케이스가 다르다 (확률에만 {len(only_frame)}건 {only_frame[:5]}, "
            f"배정에만 {len(only_assignment)}건 {only_assignment[:5]})"
        )

    if 'fold' in frame.columns:
        recorded = dict(zip(frame['case_id'], frame['fold'].astype(int)))
        moved = sorted(case_id for case_id, fold in recorded.items() if fold != fold_of_case[case_id])
        if moved:
            raise ValueError(f"{path}: fold 가 배정과 다른 케이스가 {len(moved)}건 있다: {moved[:5]}")


def check_split_agreement(frame, fold_of_case, path):
    """표에 든 fold 들이 이번 배정과 같은 분할 위의 것인지 본다. 그 fold 에 배정된 케이스가 다 있고 그것만 있어야 한다.

    fold 를 나눠 돌리는 사이 배정이 바뀌면 케이스가 겹치거나(두 배 가중) 어느 fold 에도 안 들어간 채 사라지는데,
    합친 표는 어느 쪽이든 행 수만 달라 보인다. 아직 안 돌린 fold 를 뺀 나머지에 걸어야 부분 실행에서도 뜻이 있다.
    """
    if frame.empty:
        return
    present = set(frame['fold'])
    check_fold_agreement(frame, {case_id: fold for case_id, fold in fold_of_case.items() if fold in present}, path)


def load_dl_predictions(path, fold_of_case):
    """DL 팔이 남긴 확률 CSV 를 fold 별 held-out 예측으로 가른다.

    fold 는 CSV 가 아니라 배정 CSV 를 따른다 — 두 파일이 갈리면 어느 쪽이 맞는지 결과만 보고는 가릴 수 없다.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"DL 팔의 확률을 찾을 수 없다: {path} — dl_cls_test.py 를 --stage development 로 먼저 돌린다"
        )

    frame = pd.read_csv(path)
    columns = [f'proba_{label}' for label in CLASS_LABELS]
    absent = [column for column in ['case_id', 'true_label_str'] + columns if column not in frame.columns]
    if absent:
        raise ValueError(f"{path}: 필요한 컬럼이 없다: {absent}")

    check_fold_agreement(frame, fold_of_case, path)

    unknown = sorted(set(frame['true_label_str']) - set(CLASS_LABELS))
    if unknown:
        raise ValueError(f"{path}: 모르는 클래스가 있다: {unknown}")

    frame = frame.assign(fold=[fold_of_case[case_id] for case_id in frame['case_id']])
    predictions = []
    for fold, group in frame.groupby('fold', sort=True):
        group = group.sort_values('case_id')
        predictions.append(FoldPrediction(
            fold=int(fold),
            case_ids=np.asarray(group['case_id'], dtype=object),
            y_true=np.array([CLASS_LABELS.index(label) for label in group['true_label_str']], dtype=int),
            y_proba=group[columns].to_numpy(dtype=float)
        ))
    return predictions


def blend_predictions(left, right, weight_of_fold):
    """두 갈래의 확률을 fold 마다 `w · left + (1-w) · right` 로 섞는다."""
    left_by_fold = align(left)
    right_by_fold = align(right)
    if set(left_by_fold) != set(right_by_fold):
        raise ValueError(f"fold 가 다르다: {sorted(left_by_fold)} vs {sorted(right_by_fold)}")

    blended = []
    for fold in sorted(left_by_fold):
        first, second = left_by_fold[fold], right_by_fold[fold]
        if not np.array_equal(first.case_ids, second.case_ids):
            raise ValueError(f"fold {fold}: 두 갈래의 case_id 가 다르다")
        if not np.array_equal(first.y_true, second.y_true):
            raise ValueError(f"fold {fold}: 두 갈래의 정답 라벨이 다르다")
        weight = weight_of_fold[fold]
        blended.append(FoldPrediction(fold, first.case_ids, first.y_true,
                                      weight * first.y_proba + (1.0 - weight) * second.y_proba))
    return blended


def fold_metric_rows(name, predictions):
    """fold 별 세 지표를 tidy 행으로."""
    rows = []
    for prediction in predictions:
        computed = metrics_from_predictions(prediction.y_true, prediction.y_proba)['overall']
        rows.append({'model': name, 'fold': prediction.fold, 'n': len(prediction.case_ids),
                     **{metric: computed[metric] for metric in FOLD_METRICS}})
    return rows


def check_complete_metrics(fold_rows):
    """fold 별 지표에 빈 칸이 없는지 본다.

    NaN 은 groupby 평균에서도 min·max 에서도 조용히 빠져, 한 fold 가 빈 후보가 남은 fold 의 평균으로 1위가 될 수 있다.
    held-out fold 에 클래스가 하나라도 빠지면 macro-AUROC 이 그렇게 된다.
    """
    frame = pd.DataFrame(fold_rows)
    blank = [(row['model'], row['fold'], metric) for _, row in frame.iterrows()
             for metric in FOLD_METRICS if pd.isna(row[metric])]
    if blank:
        raise RuntimeError(f"fold 별 지표에 빈 칸이 있다: {blank[:5]}")


def summarize(fold_rows):
    """fold 별 행에서 후보마다 지표 mean ± sd 를 낸다. 빈 칸이 하나라도 있으면 멈춘다."""
    check_complete_metrics(fold_rows)
    frame = pd.DataFrame(fold_rows)
    grouped = frame.groupby('model', sort=False)[list(FOLD_METRICS)]
    summary = grouped.mean().add_suffix('_mean').join(grouped.std(ddof=1).add_suffix('_sd'))
    return summary.reset_index()


def paired_delta_rows(fold_rows, metric='macro_auroc'):
    """1위 후보와의 fold 별 Δ. 후보들이 같은 fold·같은 행을 공유하므로 짝지어 뺄 수 있다.

    mean ± sd 만으로는 fold 사이 진폭에 후보 사이 차이가 묻혀, 순위가 식별된 것인지 아닌지를 못 본다.
    """
    check_complete_metrics(fold_rows)
    frame = pd.DataFrame(fold_rows).pivot(index='fold', columns='model', values=metric)
    best = frame.mean().idxmax()

    rows = []
    for model in frame.columns:
        delta = frame[best] - frame[model]
        rows.append({'model': model, 'versus': best, 'n_folds': int(delta.count()),
                     f'{metric}_delta_mean': float(delta.mean()),
                     f'{metric}_delta_sd': float(delta.std(ddof=1)),
                     'folds_ahead_of_best': int((delta < 0).sum())})
    return sorted(rows, key=lambda row: row[f'{metric}_delta_mean'])


def select_classifier(fold_rows, candidates):
    """development 5-fold 의 macro-AUROC 평균이 가장 높은 후보. 동점이면 후보 리스트에서 앞선 것.

    후보마다 fold 수가 다르면 평균을 견줄 수 없으므로 멈춘다.
    """
    check_complete_metrics(fold_rows)
    frame = pd.DataFrame(fold_rows)

    counts = frame.groupby('model')['fold'].count().to_dict()
    if len(set(counts.values())) != 1:
        raise RuntimeError(f"후보마다 fold 수가 다르다: {counts}")

    means = frame.groupby('model')['macro_auroc'].mean()
    best = means.max()
    for name in candidates:
        if name in means.index and means[name] == best:
            return name
    raise RuntimeError(f"후보 {candidates} 중 고를 수 있는 것이 없다 (평균 {means.to_dict()})")
