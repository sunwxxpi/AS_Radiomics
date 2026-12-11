"""자동 마스크에서 Agatston 점수를 계산하고, 그 점수만 받는 3클래스 LR 의 development held-out 확률과 test 확률을 낸다.

점수는 마스크 안 130 HU 이상 화소를 slice 마다 8-연결 병변으로 묶어, 1 mm² 이상인 병변의 면적 × 밀도 가중치를 합한 값이다.
분류기는 log(1 + 점수) 를 받고, 성별 포함 여부 · `C` · `class_weight` 를 development 5-fold 평균 macro-AUROC 로 고른 뒤 development 전체로 refit 한다.
crop 한 데이터셋은 창 밖의 석회화를 잃으므로 crop 전 해상도의 영상과 마스크를 읽는다.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import sys

import numpy as np
import pandas as pd
from scipy import ndimage
import SimpleITK as sitk
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from stats.metrics import CLASS_LABELS, N_CLASSES, metrics_from_predictions, predicted_indices

DATASET_DIR = './data/datasets/Dataset005_pred'
OUTPUT_DIR = './classification_runs/Dataset005_pred_cropped_refit/agatston'
SCORES_CSV_NAME = 'agatston_scores.csv'
SELECTION_CSV_NAME = 'selection.csv'
DEVELOPMENT_PROBS_CSV_NAME = 'development_probabilities.csv'
TEST_PREDICTIONS_CSV_NAME = 'test_cases_prediction_results.csv'
MODEL_NAME = 'Agatston'

CALCIUM_THRESHOLD_HU = 130
# 가중치 1–4 의 아래 경계.
DENSITY_BOUNDS_HU = (130, 200, 300, 400)
MIN_LESION_AREA_MM2 = 1.0
# Agatston 은 3 mm slice 에서 정의됐다. 다른 두께는 면적 합이 두께만큼 달라져 같은 점수가 아니다.
SLICE_THICKNESS_MM = 3.0
EIGHT_CONNECTED = np.ones((3, 3), dtype=int)

SPLIT_DIRS = {'train': ('imagesTr', 'labelsTr'), 'val': ('imagesVal', 'labelsVal')}
IMAGE_SUFFIX = '_0000.nii.gz'
SEX_COLUMN = '성별'
SEXES = ('F', 'M')
FOLD_METRICS = ('accuracy', 'macro_f1', 'macro_auroc')
# 각 축의 첫 값이 기본값이다. 동률이면 앞선 후보를 고르므로 이 순서가 선택 규칙의 일부다.
SEARCH_SPACE = {'with_sex': (False, True), 'lr_c': (1.0, 1e-4, 1e-3, 1e-2, 1e-1, 10.0),
                'lr_class_weight': (None, 'balanced')}


def parse_args():
    parser = argparse.ArgumentParser(description='자동 마스크의 Agatston 점수와 그 점수만 받는 3클래스 분류기')
    parser.add_argument('--dataset-dir', default=DATASET_DIR, help='crop 전 영상과 예측 마스크를 담은 데이터셋 디렉토리')
    parser.add_argument('--cohort', default=Config.COHORT_CSV)
    parser.add_argument('--crf', default=Config.LABEL_FILE, help='성별을 읽는 CRF')
    parser.add_argument('--output-dir', default=OUTPUT_DIR)
    parser.add_argument('--scores', default=None, help=f'이미 계산해 둔 {SCORES_CSV_NAME}. 주면 영상을 다시 읽지 않는다')
    parser.add_argument('--workers', type=int, default=8)
    return parser.parse_args()


def density_weight(peak_hu):
    """병변의 peak HU 로 정하는 가중치 1–4."""
    return np.searchsorted(DENSITY_BOUNDS_HU, peak_hu, side='right')


def agatston_score(hu, mask, spacing_xy):
    """`(z, y, x)` 영상과 마스크에서 Agatston 점수. `spacing_xy` 는 in-plane 화소 간격(mm)이다."""
    pixel_area = float(spacing_xy[0]) * float(spacing_xy[1])
    calcium = np.asarray(mask, dtype=bool) & (hu >= CALCIUM_THRESHOLD_HU)
    total = 0.0
    for z in np.flatnonzero(calcium.any(axis=(1, 2))):
        lesions, count = ndimage.label(calcium[z], structure=EIGHT_CONNECTED)
        index = np.arange(1, count + 1)
        area = ndimage.sum(calcium[z], lesions, index) * pixel_area
        weight = density_weight(ndimage.maximum(hu[z], lesions, index))
        total += float((area * weight)[area >= MIN_LESION_AREA_MM2].sum())
    return total


def score_case(paths):
    image_path, mask_path = paths
    image, mask = sitk.ReadImage(image_path), sitk.ReadImage(mask_path)
    if image.GetSize() != mask.GetSize():
        raise ValueError(f"영상과 마스크의 크기가 다르다: {os.path.basename(mask_path)}")
    spacing = image.GetSpacing()
    if not np.isclose(spacing[2], SLICE_THICKNESS_MM):
        raise ValueError(f"slice 간격이 {spacing[2]:g} mm 다 (기대 {SLICE_THICKNESS_MM:g}): {os.path.basename(image_path)}")
    return agatston_score(sitk.GetArrayFromImage(image), sitk.GetArrayFromImage(mask) > 0, spacing[:2])


def load_cohort(path):
    """케이스마다 분할 · 등급 · development fold. test 행의 fold 는 비어 있다."""
    cohort = pd.read_csv(path)
    cohort['case_id'] = cohort['new_img_file'].str.removesuffix(IMAGE_SUFFIX)
    unknown = sorted(set(cohort['split']) - set(SPLIT_DIRS))
    if unknown:
        raise ValueError(f"모르는 분할: {unknown}")
    return cohort


def compute_scores(cohort, dataset_dir, workers):
    paths = [(os.path.join(dataset_dir, SPLIT_DIRS[split][0], image), os.path.join(dataset_dir, SPLIT_DIRS[split][1], label))
             for split, image, label in zip(cohort['split'], cohort['new_img_file'], cohort['new_label_file'])]
    missing = [os.path.basename(path) for pair in paths for path in pair if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(f"파일 {len(missing)}개가 없다 (예: {missing[0]})")
    with ProcessPoolExecutor(workers) as executor:
        scores = list(executor.map(score_case, paths, chunksize=4))
    return cohort[['case_id', 'split', 'severity', 'fold']].assign(agatston=scores)


def attach_sex(scores, cohort, crf_csv):
    """CRF 의 성별을 연구번호로 1:1 조인해 붙인다. 성별은 메모리에서만 쓰고 저장하지 않는다."""
    crf = pd.read_csv(crf_csv)
    crf = crf.rename(columns={crf.columns[0]: 'patient_id'})
    crf = crf[crf['patient_id'].notna()]
    sex = cohort[['case_id', 'patient_id']].merge(crf[['patient_id', SEX_COLUMN]], on='patient_id', how='left',
                                                  validate='one_to_one')
    sex['sex'] = sex[SEX_COLUMN].astype(str).str.strip()
    return scores.merge(sex[['case_id', 'sex']], on='case_id', how='left', validate='one_to_one')


def design(frame, with_sex):
    columns = [np.log1p(frame['agatston'].to_numpy(dtype=float))]
    if with_sex:
        unknown = sorted(set(frame['sex']) - set(SEXES))
        if unknown:
            raise ValueError(f"성별이 {SEXES} 밖이다: {unknown}")
        columns.append((frame['sex'] == 'M').to_numpy(dtype=float))
    return np.column_stack(columns)


def candidates():
    return [{'with_sex': with_sex, 'lr_c': c, 'lr_class_weight': weight}
            for with_sex in SEARCH_SPACE['with_sex'] for c in SEARCH_SPACE['lr_c']
            for weight in SEARCH_SPACE['lr_class_weight']]


def encode(frame):
    return frame['severity'].map({label: index for index, label in enumerate(CLASS_LABELS)}).to_numpy(dtype=int)


def fit(frame, candidate):
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(C=candidate['lr_c'], class_weight=candidate['lr_class_weight'],
                                             max_iter=Config.MAX_ITER, random_state=Config.RANDOM_STATE))
    model.fit(design(frame, candidate['with_sex']), encode(frame))
    # 학습 fold 에 클래스가 빠지면 `predict_proba` 의 열이 밀려 AUROC 만 조용히 어긋난다.
    if list(model.classes_) != list(range(N_CLASSES)):
        raise RuntimeError(f"분류기가 학습한 클래스가 {list(model.classes_)} 다")
    return model


def predict(model, frame, candidate):
    return model.predict_proba(design(frame, candidate['with_sex']))


def cross_fit(development, candidate):
    """development 행마다 그 행의 fold 를 빼고 학습한 모델의 확률."""
    proba = np.empty((len(development), N_CLASSES))
    for fold in sorted(development['fold'].unique()):
        held_out = (development['fold'] == fold).to_numpy()
        proba[held_out] = predict(fit(development[~held_out], candidate), development[held_out], candidate)
    return proba


def fold_summary(development, proba):
    """fold 별 세 지표의 평균과 표준편차."""
    y_true, folds = encode(development), development['fold'].to_numpy()
    rows = pd.DataFrame([metrics_from_predictions(y_true[folds == fold], proba[folds == fold])['overall']
                         for fold in np.unique(folds)])[list(FOLD_METRICS)]
    if rows.isna().any().any():
        raise RuntimeError("fold 별 지표에 빈 칸이 있다")
    return {**rows.mean().add_suffix('_mean').to_dict(), **rows.std(ddof=1).add_suffix('_sd').to_dict()}


def select_candidate(summary):
    """fold 평균 macro-AUROC 가 가장 높은 후보의 위치. 동률이면 앞선 후보다."""
    return int(np.argmax(summary['macro_auroc_mean'].to_numpy()))


def development_probability_frame(development, proba):
    frame = pd.DataFrame({'case_id': development['case_id'].to_numpy(), 'fold': development['fold'].to_numpy(dtype=int),
                          'true_label': development['severity'].to_numpy()})
    for index, label in enumerate(CLASS_LABELS):
        frame[f'{MODEL_NAME}_proba_{label}'] = proba[:, index]
    return frame


def test_prediction_frame(test, proba):
    frame = pd.DataFrame({'case_id': test['case_id'].to_numpy(), 'actual_label': test['severity'].to_numpy(),
                          f'{MODEL_NAME}_predicted': np.asarray(CLASS_LABELS, dtype=object)[predicted_indices(proba)]})
    for index, label in enumerate(CLASS_LABELS):
        frame[f'{MODEL_NAME}_{label}_probability'] = proba[:, index]
    return frame


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    cohort = load_cohort(args.cohort)

    if args.scores:
        scores = pd.read_csv(args.scores)
        if set(scores['case_id']) != set(cohort['case_id']) or scores['case_id'].duplicated().any():
            raise ValueError(f"{args.scores} 의 케이스가 코호트와 다르다")
    else:
        scores = compute_scores(cohort, args.dataset_dir, args.workers)
    scores.to_csv(os.path.join(args.output_dir, SCORES_CSV_NAME), index=False)

    frame = attach_sex(scores, cohort, args.crf)
    development = frame[frame['split'] == 'train'].reset_index(drop=True)
    test = frame[frame['split'] == 'val'].reset_index(drop=True)

    search = candidates()
    held_out = [cross_fit(development, candidate) for candidate in search]
    summary = pd.DataFrame([{**candidate, **fold_summary(development, proba)}
                            for candidate, proba in zip(search, held_out)])
    chosen = select_candidate(summary)
    summary['lr_class_weight'] = summary['lr_class_weight'].fillna('none')
    summary['selected'] = np.arange(len(summary)) == chosen
    summary.to_csv(os.path.join(args.output_dir, SELECTION_CSV_NAME), index=False)

    development_probability_frame(development, held_out[chosen]).to_csv(
        os.path.join(args.output_dir, DEVELOPMENT_PROBS_CSV_NAME), index=False)
    refit = fit(development, search[chosen])
    test_proba = predict(refit, test, search[chosen])
    test_prediction_frame(test, test_proba).to_csv(os.path.join(args.output_dir, TEST_PREDICTIONS_CSV_NAME), index=False)

    print(f"development {len(development)}건 · test {len(test)}건 · 후보 {len(search)}개")
    print(summary.loc[[chosen]].drop(columns='selected').to_string(index=False))
    for name, y_true, proba in (('development (held-out)', encode(development), held_out[chosen]),
                                ('test', encode(test), test_proba)):
        overall = metrics_from_predictions(y_true, proba)['overall']
        print(f"  {name}: " + ' · '.join(f"{metric} {overall[metric]:.3f}" for metric in FOLD_METRICS))


if __name__ == '__main__':
    main()
