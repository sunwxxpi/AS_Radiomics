"""dev GT 166 의 out-of-fold Dice 를 nnU-Net fold 별 `validation/` 출력으로 낸다.

케이스마다 자기를 검증으로 뺀 fold 모델 하나의 예측이다.
DSC 가 양봉이라 mean ± SD 와 함께 median (IQR) · DSC = 0 · DSC < 0.5 건수를 낸다.
"""

import argparse
import os
from pathlib import Path

import pandas as pd
import SimpleITK as sitk

from make_ablation_pred_masks import dice
from make_cohort_393 import CLASS_ORDER, VerificationError
from make_seg_splits import LABEL_ENDING, N_FOLDS, segmentation_folds

COHORT_DIR = '/home/psw/AS_Radiomics/data/datasets/Dataset005_gt'
MODEL_DIR = ('/home/psw/nnUNet/data/nnUNet_results/Dataset005_KMU_AVC_DEV166/'
             'nnUNetTrainerTverskyCE__nnUNetResEncUNetLPlans__3d_fullres')
EXPECTED_CASES = 166


def read_mask(path):
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path))) == 1


def oof_dice(cohort, cohort_dir, model_dir, n_folds=N_FOLDS):
    """케이스별 (patient_id, severity, cohort fold, dice). nnU-Net fold i 의 검증 출력이 cohort fold i+1 케이스와 정확히 같아야 한다."""
    fold_of = segmentation_folds(cohort)
    for fold in range(n_folds):
        folder = Path(model_dir) / f'fold_{fold}' / 'validation'
        found = {name.removesuffix(LABEL_ENDING) for name in os.listdir(folder) if name.endswith(LABEL_ENDING)}
        expected = set(fold_of.index[fold_of == fold + 1])
        if found != expected:
            raise VerificationError(f"fold_{fold} 검증 출력이 cohort fold {fold + 1} 와 다르다 "
                                    f"(누락 {len(expected - found)}건, 초과 {len(found - expected)}건)")

    cases = cohort[(cohort['split'] == 'train') & cohort['has_gt']].sort_values('new_label_file')
    records = []
    for row in cases.itertuples():
        fold = int(row.fold)
        prediction = read_mask(Path(model_dir) / f'fold_{fold - 1}' / 'validation' / row.new_label_file)
        reference = read_mask(Path(cohort_dir) / 'labelsTr' / row.new_label_file)
        if prediction.shape != reference.shape:
            raise VerificationError(f"{row.new_label_file}: shape {prediction.shape} vs GT {reference.shape}")
        records.append({'patient_id': row.patient_id, 'severity': row.severity, 'fold': fold,
                        'dice': dice(reference, prediction)})
    return pd.DataFrame(records)


def summarize(scores):
    q1, q3 = scores.quantile([0.25, 0.75])
    return {'n': len(scores), 'mean': scores.mean(), 'sd': scores.std(), 'median': scores.median(),
            'q1': q1, 'q3': q3, 'n_zero': int((scores == 0).sum()), 'n_below_half': int((scores < 0.5).sum())}


def format_summary(name, summary):
    return (f"  {name:<12} n={summary['n']:>3}  mean {summary['mean']:.3f} ± {summary['sd']:.3f}  "
            f"median {summary['median']:.3f} ({summary['q1']:.3f}–{summary['q3']:.3f})  "
            f"DSC=0 {summary['n_zero']}  DSC<0.5 {summary['n_below_half']}")


def main():
    parser = argparse.ArgumentParser(description='dev GT 166 out-of-fold Dice 집계')
    parser.add_argument('--cohort_dir', default=COHORT_DIR)
    parser.add_argument('--model_dir', default=MODEL_DIR)
    parser.add_argument('--out_csv', default=None, help='케이스별 Dice (기본: <model_dir>/oof_dice.csv)')
    args = parser.parse_args()

    frame = oof_dice(pd.read_csv(Path(args.cohort_dir) / 'cohort.csv'), args.cohort_dir, args.model_dir)
    if len(frame) != EXPECTED_CASES:
        raise VerificationError(f"dev GT {len(frame)}건 (기대 {EXPECTED_CASES}건)")

    print(f"=== dev GT {len(frame)} out-of-fold Dice ===")
    print(format_summary('전체', summarize(frame['dice'])))
    for fold, group in frame.groupby('fold'):
        print(format_summary(f'fold {fold}', summarize(group['dice'])))
    for severity in CLASS_ORDER:
        group = frame[frame['severity'] == severity]
        if len(group):
            print(format_summary(severity, summarize(group['dice'])))

    out_csv = args.out_csv or str(Path(args.model_dir) / 'oof_dice.csv')
    frame.to_csv(out_csv, index=False)
    print(f"\n저장: {out_csv}")


if __name__ == '__main__':
    main()
