"""cohort.csv 의 fold 를 nnU-Net splits_final.json 으로 옮긴다. nnU-Net fold i 의 val 이 cohort fold i+1 의 GT 케이스다.

첫 nnUNetv2_train 실행 전에 써 넣어야 한다. 파일이 없으면 nnU-Net 이 층화 없는 KFold 로
자동 생성해 고정하고 (nnUNetTrainer.do_split), 이후 fold 들이 그 파일을 재사용하므로
나중에 바꾸려면 이미 돌린 학습을 버려야 한다.
분할과 분류가 같은 fold 경계를 써야 GT 없는 development 케이스의 예측 마스크를 자기 fold 모델이 낼 수 있다.
"""

import argparse
import json
import os

import pandas as pd

PREPROCESSED_DIR = '/home/psw/nnUNet/data/nnUNet_preprocessed/Dataset005_KMU_AVC_DEV166'
RESULTS_DIR = '/home/psw/nnUNet/data/nnUNet_results/Dataset005_KMU_AVC_DEV166'
COHORT_CSV = '/home/psw/AS_Radiomics/data/datasets/Dataset005_gt/cohort.csv'
CLASS_ORDER = ['normal', 'nonsevere', 'severe']
N_FOLDS = 5
LABEL_ENDING = '.nii.gz'


class VerificationError(Exception):
    """검증 실패. 잘못된 split 이 고정되지 않도록 즉시 중단시킨다."""


def load_identifiers(preprocessed_dir):
    """전처리된 케이스 식별자 목록. do_split 이 조회하는 키와 같은 문자열이어야 한다."""
    dataset_json = os.path.join(preprocessed_dir, 'dataset.json')
    if not os.path.isfile(dataset_json):
        raise VerificationError(f"dataset.json 없음: {dataset_json} — 전처리 먼저 돌려야 한다")
    with open(dataset_json) as f:
        file_ending = json.load(f)['file_ending']

    gt_dir = os.path.join(preprocessed_dir, 'gt_segmentations')
    if not os.path.isdir(gt_dir):
        raise VerificationError(f"gt_segmentations 없음: {gt_dir}")
    identifiers = sorted(f[:-len(file_ending)] for f in os.listdir(gt_dir)
                         if f.endswith(file_ending))
    if not identifiers:
        raise VerificationError(f"{gt_dir} 에 케이스가 없다")

    verify_config_folders(preprocessed_dir, identifiers)
    return identifiers


def verify_config_folders(preprocessed_dir, identifiers):
    """전처리 산출물 폴더의 식별자가 gt_segmentations 와 같은지 확인한다."""
    from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class

    checked = []
    for name in sorted(os.listdir(preprocessed_dir)):
        folder = os.path.join(preprocessed_dir, name)
        if name == 'gt_segmentations' or not os.path.isdir(folder):
            continue
        found = set(infer_dataset_class(folder).get_identifiers(folder))
        if found != set(identifiers):
            missing = sorted(set(identifiers) - found)[:5]
            extra = sorted(found - set(identifiers))[:5]
            raise VerificationError(
                f"{name} 의 식별자가 gt_segmentations 와 다르다 "
                f"(누락 {len(set(identifiers) - found)}건 {missing}, 초과 {len(found - set(identifiers))}건 {extra})")
        checked.append(f"{name}({len(found)})")
    print(f"  전처리 폴더 일치 확인: {', '.join(checked) if checked else '없음 (gt_segmentations 만 사용)'}")


def segmentation_folds(cohort):
    """development GT 케이스의 nnU-Net 식별자 → cohort fold."""
    cases = cohort[(cohort['split'] == 'train') & cohort['has_gt']]
    identifiers = cases['new_label_file'].str.removesuffix(LABEL_ENDING)
    return pd.Series(cases['fold'].astype(int).values, index=identifiers.values)


def splits_from_cohort(identifiers, cohort, n_folds):
    """식별자가 development GT 케이스와 정확히 같아야 한다. 목록은 식별자 순으로 정렬한다."""
    fold_of = segmentation_folds(cohort)
    if set(identifiers) != set(fold_of.index):
        raise VerificationError(f"전처리 케이스와 development GT 가 다르다 "
                                f"(전처리에만 {sorted(set(identifiers) - set(fold_of.index))[:3]}, "
                                f"코호트에만 {sorted(set(fold_of.index) - set(identifiers))[:3]})")
    ordered = sorted(identifiers)
    return [{'train': [c for c in ordered if fold_of[c] != fold + 1],
             'val': [c for c in ordered if fold_of[c] == fold + 1]} for fold in range(n_folds)]


def verify_splits(splits, identifiers, n_splits):
    if len(splits) != n_splits:
        raise VerificationError(f"fold 수 불일치: {len(splits)} != {n_splits}")

    all_cases = set(identifiers)
    seen_val = []
    for fold, split in enumerate(splits):
        train, val = set(split['train']), set(split['val'])
        if train & val:
            raise VerificationError(f"fold {fold}: train/val 교집합 {len(train & val)}건")
        if train | val != all_cases:
            raise VerificationError(f"fold {fold}: train+val 이 전체 {len(all_cases)}건과 다르다")
        if not val:
            raise VerificationError(f"fold {fold}: val 이 비어 있다")
        seen_val.extend(split['val'])

    if len(seen_val) != len(all_cases) or set(seen_val) != all_cases:
        raise VerificationError(
            f"val 합집합이 전체와 다르다 ({len(seen_val)}건, 중복 {len(seen_val) - len(set(seen_val))}건) "
            "— 케이스마다 자기가 held-out 인 fold 가 정확히 하나여야 3번 추론이 성립한다")


def report(splits, cohort):
    cases = cohort[(cohort['split'] == 'train') & cohort['has_gt']]
    label_of = dict(zip(cases['new_label_file'].str.removesuffix(LABEL_ENDING), cases['severity']))
    header = ' '.join(f"{cls:>10}" for cls in CLASS_ORDER)
    print(f"\n{'nnU-Net fold':>12} {'cohort fold':>11} {'train':>6} {'val':>4} | val {header}")
    for fold, split in enumerate(splits):
        counts = ' '.join(f"{sum(label_of[c] == cls for c in split['val']):>10d}" for cls in CLASS_ORDER)
        print(f"{fold:>12} {fold + 1:>11} {len(split['train']):>6} {len(split['val']):>4} |     {counts}")


def warn_if_trained(results_dir, n_splits):
    """이미 학습한 fold 가 있으면 split 을 바꾸는 순간 그 모델의 val 셋 의미가 달라진다."""
    trained = []
    for config in sorted(os.listdir(results_dir)):
        for fold in range(n_splits):
            if os.path.isdir(os.path.join(results_dir, config, f"fold_{fold}")):
                trained.append(f"{config}/fold_{fold}")
    if trained:
        print(f"\n  경고: 학습된 fold 가 이미 있다 ({', '.join(trained)}). "
              "split 을 바꾸면 그 모델들은 버려야 한다.")


def main():
    parser = argparse.ArgumentParser(description='cohort.csv 의 fold 로 splits_final.json 생성')
    parser.add_argument('--preprocessed_dir', default=PREPROCESSED_DIR)
    parser.add_argument('--results_dir', default=RESULTS_DIR, help='학습 이력 경고용')
    parser.add_argument('--cohort_csv', default=COHORT_CSV)
    parser.add_argument('--dry_run', action='store_true', help='쓰지 않고 분포만 출력')
    parser.add_argument('--force', action='store_true', help='기존 splits_final.json 덮어쓰기')
    args = parser.parse_args()

    out_path = os.path.join(args.preprocessed_dir, 'splits_final.json')
    if os.path.exists(out_path) and not (args.force or args.dry_run):
        raise VerificationError(
            f"이미 있다: {out_path} — 학습을 이미 돌렸다면 이 파일이 그 fold 구성이다. "
            "덮어쓰려면 --force")

    cohort = pd.read_csv(args.cohort_csv)
    print(f"\n전처리 디렉토리: {args.preprocessed_dir}")
    identifiers = load_identifiers(args.preprocessed_dir)
    print(f"  케이스 {len(identifiers)}건")

    splits = splits_from_cohort(identifiers, cohort, N_FOLDS)
    verify_splits(splits, identifiers, N_FOLDS)
    report(splits, cohort)

    if os.path.isdir(args.results_dir):
        warn_if_trained(args.results_dir, N_FOLDS)

    if args.dry_run:
        print(f"\n[dry-run] 쓰지 않음: {out_path}")
        return

    with open(out_path, 'w') as f:
        json.dump(splits, f, indent=4)
    with open(out_path) as f:
        verify_splits(json.load(f), identifiers, N_FOLDS)
    print(f"\n저장: {out_path} (재검증 통과)")


if __name__ == '__main__':
    main()
