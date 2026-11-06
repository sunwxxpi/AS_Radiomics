"""코호트 393건의 예측 마스크로 `Dataset005_pred` 를 만든다.

development 는 자기 fold 모델 1개로, test 는 5-fold 앙상블로 추론한다. dev GT 166 에게 자기 fold 모델은 그 케이스를 검증으로 뺀 모델이다.
예측이 비면 그 마스크를 낸 모델의 전경 확률 상위 K 복셀로 채운다. 다른 fold 나 GT 로 갈아끼우면 마스크 출처가 GT 유무 · 클래스와 엮인다.
test GT 는 읽지 않는다.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd
import SimpleITK as sitk

from make_ablation_pred_masks import (GEOMETRY_TOLERANCE, MAX_LOW_DICE_CASES, MIN_MEAN_DICE_VS_VALIDATION, case_id_of,
                                      dice, image_subdir, label_subdir)
from make_cohort_393 import VerificationError, link_files

COHORT_DIR = '/home/psw/AS_Radiomics/data/datasets/Dataset005_gt'
PRED_DIR = '/home/psw/AS_Radiomics/data/datasets/Dataset005_pred'
SPLITS_JSON = '/home/psw/nnUNet/data/nnUNet_preprocessed/Dataset005_KMU_AVC_DEV166/splits_final.json'
RAW_IMAGE_DIR = '/home/psw/nnUNet/data/nnUNet_raw/Dataset005_KMU_AVC_DEV166/imagesTr'
MODEL_DIR = ('/home/psw/nnUNet/data/nnUNet_results/Dataset005_KMU_AVC_DEV166/'
             'nnUNetTrainerTverskyCE__nnUNetResEncUNetLPlans__3d_fullres')
N_FOLDS = 5
ENSEMBLE = 'ensemble'
MODELS = [f'fold_{fold}' for fold in range(N_FOLDS)] + [ENSEMBLE]
FILL_PERCENTILE = 5
EXPECTED_CASES = 393
SOURCE_COLUMNS = ['patient_id', 'split', 'has_gt', 'fold', 'model', 'source', 'n_voxel']


def inference_cases(cohort):
    """코호트에 추론 모델 열 `model` 을 붙인다. development 는 `fold_<cohort fold − 1>`, test 는 앙상블이다."""
    cases = cohort.copy()
    dev = cases['split'] == 'train'
    folds = cases.loc[dev, 'fold']
    if folds.isna().any() or not folds.astype(int).between(1, N_FOLDS).all() or cases.loc[~dev, 'fold'].notna().any():
        raise VerificationError(f'development 는 fold 가 1–{N_FOLDS} 이고 test 는 fold 가 비어 있어야 한다')
    cases['model'] = ENSEMBLE
    cases.loc[dev, 'model'] = 'fold_' + (folds.astype(int) - 1).astype(str)
    return cases


def model_folds(model):
    return list(range(N_FOLDS)) if model == ENSEMBLE else [int(model.removeprefix('fold_'))]


def development_gt(cases):
    return cases[(cases['split'] == 'train') & cases['has_gt']]


def verify_against_splits(cases, splits):
    """dev GT 의 추론 모델이 splits_final 에서 그 케이스를 검증으로 뺀 fold 인지 정확히 대조한다."""
    if len(splits) != N_FOLDS:
        raise VerificationError(f"fold 수 불일치: {len(splits)} != {N_FOLDS}")
    gt = development_gt(cases)
    for fold, split in enumerate(splits):
        assigned = set(gt.loc[gt['model'] == f'fold_{fold}', 'new_img_file'].map(case_id_of))
        if assigned != set(split['val']):
            raise VerificationError(f"fold_{fold}: 배정 dev GT 가 splits_final val 과 다르다 "
                                    f"(누락 {len(set(split['val']) - assigned)}, 초과 {len(assigned - set(split['val']))})")


def verify_training_images(cases, cohort_dir, raw_image_dir):
    """dev GT 영상이 분할 학습에 쓴 raw 파일과 같은 파일(hard link)인지 확인한다."""
    for name in development_gt(cases)['new_img_file']:
        if not os.path.samefile(Path(cohort_dir) / 'imagesTr' / name, Path(raw_image_dir) / name):
            raise VerificationError(f"{name}: 분할 학습 영상과 다른 파일이다")


def fill_voxel_count(counts, percentile=FILL_PERCENTILE):
    """빈 예측을 채울 복셀 수 K. 반올림은 .5 를 올린다."""
    return int(np.floor(np.percentile(counts, percentile) + 0.5))


def development_gt_voxel_counts(cases, cohort_dir):
    """dev GT 마스크의 원본 해상도 복셀 수. test GT 는 열지 않는다."""
    return [int((sitk.GetArrayFromImage(sitk.ReadImage(str(Path(cohort_dir) / 'labelsTr' / name))) == 1).sum())
            for name in development_gt(cases)['new_label_file']]


def top_k_mask(probability, k):
    """전경 확률이 높은 순으로 k 복셀. 동률은 앞선 복셀이 먼저다."""
    mask = np.zeros(probability.size, dtype=np.uint8)
    mask[np.argsort(-probability, axis=None, kind='stable')[:k]] = 1
    return mask.reshape(probability.shape)


def group_dir(work_dir, model):
    return Path(work_dir) / model


def run_predict(model, input_dir, output_dir, model_dir, device, force):
    if force and output_dir.is_dir():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # `nnUNetv2_predict -d -tr -p` 대신 모델 폴더를 받는 진입점이라, 대조하는 검증 출력과 추론 가중치가 같은 폴더에서 나온다.
    cmd = ['nnUNetv2_predict_from_modelfolder', '-i', str(input_dir), '-o', str(output_dir), '-m', str(model_dir),
           '-f', *map(str, model_folds(model)), '--save_probabilities', '--disable_progress_bar']
    if not force:
        cmd.append('--continue_prediction')
    env = os.environ.copy()
    if device is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(device)
    print(f"\n$ {' '.join(cmd)}" + (f"   (CUDA_VISIBLE_DEVICES={device})" if device is not None else ''), flush=True)
    subprocess.run(cmd, check=True, env=env)


def verify_model_output(cases, model, output_dir):
    """마스크와 확률이 배정 케이스마다 하나씩 있는지 확인한다."""
    expected = set(cases.loc[cases['model'] == model, 'new_img_file'].map(case_id_of))
    for ending in ('.nii.gz', '.npz'):
        found = {name.removesuffix(ending) for name in os.listdir(output_dir) if name.endswith(ending)}
        if found != expected:
            raise VerificationError(f"{model} 출력 {ending}: 누락 {len(expected - found)}건, 초과 {len(found - expected)}건")


def load_foreground_probability(npz_path, shape):
    probabilities = np.load(npz_path)['probabilities']
    if probabilities.shape != (2, *shape):
        raise VerificationError(f"{npz_path}: 확률 shape {probabilities.shape} 이 마스크 {shape} 와 맞지 않는다")
    return probabilities[1]


def collect(cases, cohort_dir, work_dir, pred_dir, k):
    """영상은 hard link 하고 마스크는 빈 예측만 채워 쓴다. 케이스별 출처 표를 낸다."""
    cohort_dir, pred_dir = Path(cohort_dir), Path(pred_dir)
    images = {'imagesTr': {}, 'imagesVal': {}}
    for row in cases.itertuples():
        images[image_subdir(row.split)][row.new_img_file] = cohort_dir / image_subdir(row.split) / row.new_img_file
    link_files(images, pred_dir)

    labels = {'labelsTr': set(), 'labelsVal': set()}
    records = []
    for row in cases.itertuples():
        output = group_dir(work_dir, row.model) / 'output' / case_id_of(row.new_img_file)
        segmentation_image = sitk.ReadImage(f'{output}.nii.gz')
        segmentation = sitk.GetArrayFromImage(segmentation_image)
        sub = label_subdir(row.split)
        (pred_dir / sub).mkdir(parents=True, exist_ok=True)
        destination = pred_dir / sub / row.new_label_file
        if segmentation.any():
            shutil.copyfile(f'{output}.nii.gz', destination)
            source, n_voxel = 'argmax', int((segmentation == 1).sum())
        else:
            mask = top_k_mask(load_foreground_probability(f'{output}.npz', segmentation.shape), k)
            filled = sitk.GetImageFromArray(mask)
            filled.CopyInformation(segmentation_image)
            sitk.WriteImage(filled, str(destination), useCompression=True)
            source, n_voxel = 'top_k', int(mask.sum())
        labels[sub].add(row.new_label_file)
        records.append({'patient_id': row.patient_id, 'split': row.split, 'has_gt': row.has_gt, 'fold': row.fold,
                        'model': row.model, 'source': source, 'n_voxel': n_voxel})

    for sub, names in labels.items():
        present = set(os.listdir(pred_dir / sub)) if (pred_dir / sub).is_dir() else set()
        if present != names:
            raise VerificationError(f"{sub}: 목록 밖 {sorted(present - names)[:3]} · 누락 {sorted(names - present)[:3]}")
    shutil.copyfile(cohort_dir / 'cohort.csv', pred_dir / 'cohort.csv')
    sources = pd.DataFrame(records, columns=SOURCE_COLUMNS)
    sources['fold'] = sources['fold'].astype('Int64')
    sources.to_csv(pred_dir / 'mask_source.csv', index=False)
    return sources


def verify_vs_validation(cases, work_dir, model_dir):
    """dev GT 의 재추론(채우기 전)을 학습 때 낸 fold 검증 출력과 대조한다. 반환은 (평균 Dice, Dice < 0.9 건수)."""
    scores = []
    for row in development_gt(cases).itertuples():
        name = f'{case_id_of(row.new_img_file)}.nii.gz'
        reference = sitk.GetArrayFromImage(sitk.ReadImage(str(Path(model_dir) / row.model / 'validation' / name))) == 1
        new = sitk.GetArrayFromImage(sitk.ReadImage(str(group_dir(work_dir, row.model) / 'output' / name))) == 1
        if reference.shape != new.shape:
            raise VerificationError(f"{name}: shape {reference.shape} vs {new.shape}")
        scores.append(dice(reference, new))
    scores = np.array(scores)
    mean, n_low = float(scores.mean()), int((scores < 0.9).sum())
    if mean < MIN_MEAN_DICE_VS_VALIDATION or n_low > MAX_LOW_DICE_CASES:
        raise VerificationError(f"검증 출력과 평균 Dice {mean:.4f} (>= {MIN_MEAN_DICE_VS_VALIDATION}), "
                                f"Dice < 0.9 {n_low}건 (<= {MAX_LOW_DICE_CASES}) — fold 배정이나 파일명 매핑을 의심한다")
    return mean, n_low


def verify_dataset(cases, pred_dir):
    """393 마스크가 비지 않고 라벨이 {0, 1} 이며 영상과 geometry 가 같은지 확인한다."""
    reader = sitk.ImageFileReader()
    for row in cases.itertuples():
        reader.SetFileName(str(Path(pred_dir) / image_subdir(row.split) / row.new_img_file))
        reader.ReadImageInformation()
        image_meta = (reader.GetSize(), reader.GetSpacing(), reader.GetOrigin(), reader.GetDirection())
        mask = sitk.ReadImage(str(Path(pred_dir) / label_subdir(row.split) / row.new_label_file))
        if mask.GetSize() != image_meta[0]:
            raise VerificationError(f"{row.new_label_file}: size {mask.GetSize()} vs 영상 {image_meta[0]}")
        for field, a, b in zip(('spacing', 'origin', 'direction'), image_meta[1:],
                               (mask.GetSpacing(), mask.GetOrigin(), mask.GetDirection())):
            if any(abs(x - y) > GEOMETRY_TOLERANCE for x, y in zip(a, b)):
                raise VerificationError(f"{row.new_label_file}: {field} 이 영상과 다르다")
        values = set(np.unique(sitk.GetArrayFromImage(mask)).tolist())
        if values != {0, 1}:
            raise VerificationError(f"{row.new_label_file}: 라벨값 {sorted(values)} — 비었거나 {{0, 1}} 밖이다")


def main():
    parser = argparse.ArgumentParser(description='Dataset005_pred 생성 (추론 → 수집 · 검증)')
    parser.add_argument('--cohort_dir', default=COHORT_DIR)
    parser.add_argument('--pred_dir', default=PRED_DIR)
    parser.add_argument('--model_dir', default=MODEL_DIR)
    parser.add_argument('--splits_json', default=SPLITS_JSON)
    parser.add_argument('--raw_image_dir', default=RAW_IMAGE_DIR)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS,
                        help='추론할 모델. GPU 를 나눠 쓸 때 나눠서 두 번 실행한다')
    parser.add_argument('--device', default=None, help='CUDA_VISIBLE_DEVICES 에 넣을 GPU 번호')
    parser.add_argument('--collect_only', action='store_true', help='추론 없이 수집 · 검증만. 모든 모델이 끝난 뒤 한 번 돈다')
    parser.add_argument('--force', action='store_true', help='기존 추론 출력을 지우고 다시 추론한다')
    args = parser.parse_args()

    cases = inference_cases(pd.read_csv(Path(args.cohort_dir) / 'cohort.csv'))
    if len(cases) != EXPECTED_CASES:
        raise VerificationError(f"코호트 {len(cases)}건 (기대 {EXPECTED_CASES}건)")
    with open(args.splits_json) as f:
        verify_against_splits(cases, json.load(f))
    verify_training_images(cases, args.cohort_dir, args.raw_image_dir)
    k = fill_voxel_count(development_gt_voxel_counts(cases, args.cohort_dir))
    print(f"모델별 케이스: {cases['model'].value_counts().sort_index().to_dict()} · 빈 예측을 채울 K = {k}", flush=True)

    work_dir = Path(args.pred_dir) / '_work'
    if not args.collect_only:
        for model in args.models:
            group = group_dir(work_dir, model)
            sub = cases[cases['model'] == model]
            link_files({'input': {name: Path(args.cohort_dir) / image_subdir(split) / name
                                  for name, split in zip(sub['new_img_file'], sub['split'])}}, group)
            run_predict(model, group / 'input', group / 'output', args.model_dir, args.device, args.force)
            verify_model_output(cases, model, group / 'output')
            print(f"  {model}: {len(sub)}건 완료", flush=True)
        return

    for model in MODELS:
        verify_model_output(cases, model, group_dir(work_dir, model) / 'output')
    mean, n_low = verify_vs_validation(cases, work_dir, args.model_dir)
    print(f"dev GT 166 재추론 vs 학습 검증 출력: 평균 Dice {mean:.6f}, Dice < 0.9 {n_low}건")
    sources = collect(cases, args.cohort_dir, work_dir, args.pred_dir, k)
    verify_dataset(cases, args.pred_dir)
    filled = sources[sources['source'] == 'top_k']
    print(f"빈 예측을 K = {k} 로 채운 건수: development {int((filled['split'] == 'train').sum())} · "
          f"test {int((filled['split'] == 'val').sum())}")
    print(f"저장: {args.pred_dir} (영상 · 마스크 {len(sources)}건, mask_source.csv, cohort.csv)")


if __name__ == '__main__':
    main()
