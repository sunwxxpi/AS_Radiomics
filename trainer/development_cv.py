"""development 322 을 DL 학습과 같은 5-fold 로 갈라 분류기를 학습·예측한다.

test 를 열지 않고 조절 근거와 분류기 선택 근거를 만드는 자리다 — 학습 진입점은 development 로 fit 한 뒤 곧바로 test 를 평가하므로
여기서 나온 fold 별 성적 말고는 test 를 보지 않고 후보를 고를 방법이 없다.
"""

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


def fit_predict_fold(train_df, val_df, model_names, fold):
    """fold 하나를 학습·예측해 `{분류기 이름: FoldPrediction}` 을 돌려준다.

    두 프레임은 `case_id` 를 인덱스로 갖고 `severity` 를 담고 있어야 한다.
    전처리(결측 대체·스케일링·특징 선택)는 `train_df` 로만 맞추고, 특징 선택 방법은 `Config.FEATURE_SELECTION_METHOD` 를 따른다.
    """
    preprocessor = DataPreprocessor(Config)
    processed = preprocessor.prepare_data(train_df, val_df)

    models = ModelFactory(Config).create_models(model_names)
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


def cross_validate(development_df, fold_of_case, model_names):
    """fold 마다 학습·예측해 `{분류기 이름: [FoldPrediction, ...]}` 을 돌려준다."""
    splits = build_fold_splits(development_df, fold_of_case)
    indexed = development_df.set_index('case_id')

    predictions = {name: [] for name in model_names}
    for fold, (train_idx, val_idx) in splits:
        print(f"\n  === fold {fold}: train {len(train_idx)} / val {len(val_idx)} ===")
        fold_predictions = fit_predict_fold(indexed.iloc[train_idx], indexed.iloc[val_idx], model_names, fold)
        for name, prediction in fold_predictions.items():
            predictions[name].append(prediction)

    return predictions


def fold_metric_rows(name, predictions):
    """fold 별 세 지표를 tidy 행으로."""
    rows = []
    for prediction in predictions:
        computed = metrics_from_predictions(prediction.y_true, prediction.y_proba)['overall']
        rows.append({'model': name, 'fold': prediction.fold, 'n': len(prediction.case_ids),
                     **{metric: computed[metric] for metric in FOLD_METRICS}})
    return rows


def summarize(fold_rows):
    """fold 별 행에서 후보마다 지표 mean ± sd 를 낸다."""
    frame = pd.DataFrame(fold_rows)
    grouped = frame.groupby('model', sort=False)[list(FOLD_METRICS)]
    summary = grouped.mean().add_suffix('_mean').join(grouped.std(ddof=1).add_suffix('_sd'))
    return summary.reset_index()


def select_classifier(fold_rows, candidates):
    """development 5-fold 의 macro-AUROC 평균이 가장 높은 후보. 동점이면 후보 리스트에서 앞선 것.

    후보마다 fold 수가 다르면 평균을 견줄 수 없으므로 멈춘다.
    """
    frame = pd.DataFrame(fold_rows)
    # groupby 평균은 NaN 을 빼고 세므로, 한 fold 가 비면 그 후보만 4-fold 평균으로 겨루게 된다.
    blank = [(row['model'], row['fold']) for _, row in frame[frame['macro_auroc'].isna()].iterrows()]
    if blank:
        raise RuntimeError(f"macro-AUROC 가 없는 fold 가 있어 후보를 고를 수 없다: {blank[:5]}")

    counts = frame.groupby('model')['fold'].count().to_dict()
    if len(set(counts.values())) != 1:
        raise RuntimeError(f"후보마다 fold 수가 다르다: {counts}")

    means = frame.groupby('model')['macro_auroc'].mean()
    best = means.max()
    for name in candidates:
        if name in means.index and means[name] == best:
            return name
    raise RuntimeError(f"후보 {candidates} 중 고를 수 있는 것이 없다 (평균 {means.to_dict()})")
