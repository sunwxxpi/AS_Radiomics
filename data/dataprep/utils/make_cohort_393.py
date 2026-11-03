"""`Dataset004_gt` 의 406건에서 393 코호트를 고르고 fold 를 배정해 `Dataset005_gt` 를 만든다.

병원등록번호는 같은 사람을 묶는 그룹 키로 메모리에서만 쓰고 어떤 출력에도 쓰지 않는다.
분할 학습과 분류가 이 fold 한 벌을 함께 쓰므로, fold 가 바뀌면 분할 학습부터 다시 돌려야 한다.
"""

import argparse
import os
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import SimpleITK as sitk
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_ablation_pred_masks import image_subdir, label_subdir

DATASETS_DIR = '/home/psw/AS_Radiomics/data/datasets'
SOURCE = 'Dataset004_gt'
DEST = 'Dataset005_gt'
INFO_CSV = 'Dataset004_info.csv'
CRF_CSV = '/home/psw/AS_Radiomics/data/AS_CRF.csv'
CLASS_ORDER = ['normal', 'nonsevere', 'severe']
COHORT_COLUMNS = ['patient_id', 'severity', 'split', 'has_gt', 'fold', 'new_img_file', 'new_label_file']
EXCLUDE = {'KUDH0467': '조영증강 스캔 — 비조영 calcium-scoring 영상이 아니다'}
N_FOLDS = 5
SEEDS = range(500)
# 같은 촬영 복사본은 재구성 차이로 평균 2 HU 안쪽이고, geometry 가 같은데 이보다 크면 규칙이 판정할 수 없다.
COPY_MAX_MEAN_ABS_HU = 20.0
EXPECTED_COUNTS = {('train', True): [69, 1, 96], ('train', False): [0, 83, 61],
                   ('val', True): [18, 23, 42], ('val', False): [0, 0, 0]}
EXPECTED_PATIENTS = 392


class VerificationError(Exception):
    """코호트 규칙이 기대와 어긋나면 fold 를 고정하기 전에 중단한다."""


def load_patient_keys(crf_csv):
    """연구번호 → 병원등록번호. CRF 날짜 열과 달리 앞뒤 공백만 걷어 내면 된다."""
    crf = pd.read_csv(crf_csv, dtype=str)
    crf = crf.rename(columns={crf.columns[0]: 'patient_id'}).dropna(subset=['patient_id'])
    if crf['patient_id'].duplicated().any():
        raise VerificationError('CRF 에 연구번호가 겹치는 행이 있다')
    return crf.set_index('patient_id')['환자번호'].str.strip()


def select_cohort(info, patient_keys, exclude, same_acquisition):
    """제외 규칙 세 가지를 차례로 적용하고 (코호트, 제외 표) 를 낸다.

    같은 사람의 test 스캔이 있으면 development 쪽을 빼고, development 안에서 같은 촬영이면 GT 없는 쪽을 뺀다.
    코호트는 연구번호 순으로 정렬해 낸다 — fold 배정이 행 순서에 따라 달라진다.
    """
    unknown = set(exclude) - set(info['patient_id'])
    if unknown:
        raise VerificationError(f"원천 표에 없는 제외 대상: {sorted(unknown)}")
    frame = info.assign(patient_key=info['patient_id'].map(patient_keys))
    if frame['patient_key'].isna().any():
        raise VerificationError(f"병원등록번호가 없는 케이스 {int(frame['patient_key'].isna().sum())}건")

    dropped = {pid: ('criterion', reason) for pid, reason in exclude.items()}
    rest = frame[~frame['patient_id'].isin(dropped)]
    test = rest[rest['split'] == 'val']
    if test['patient_key'].duplicated().any():
        raise VerificationError('test 안에 같은 환자의 스캔이 둘 이상 있다')
    crossing = rest[(rest['split'] == 'train') & rest['patient_key'].isin(set(test['patient_key']))]
    dropped.update({pid: ('patient_in_test', 'test 환자와 같은 환자의 development 스캔')
                    for pid in crossing['patient_id']})

    dev = rest[(rest['split'] == 'train') & ~rest['patient_id'].isin(dropped)]
    for _, group in dev.groupby('patient_key'):
        if len(group) == 1:
            continue
        if len(group) > 2:
            raise VerificationError(f"같은 환자의 development 스캔이 {len(group)}건: {sorted(group['patient_id'])}")
        a, b = (row for _, row in group.iterrows())
        if not same_acquisition(a, b):
            continue
        if a['has_gt'] == b['has_gt']:
            raise VerificationError(f"같은 촬영 쌍의 GT 가 둘 다 있거나 둘 다 없다: {a['patient_id']}, {b['patient_id']}")
        keep, drop = (a, b) if a['has_gt'] else (b, a)
        dropped[drop['patient_id']] = ('same_acquisition', f"{keep['patient_id']} 와 같은 촬영 복사본 (GT 없는 쪽)")

    cohort = frame[~frame['patient_id'].isin(dropped)].sort_values('patient_id').reset_index(drop=True)
    excluded = info[info['patient_id'].isin(dropped)].assign(
        rule=lambda d: d['patient_id'].map(lambda pid: dropped[pid][0]),
        reason=lambda d: d['patient_id'].map(lambda pid: dropped[pid][1]))
    return cohort, excluded.reset_index(drop=True)


def same_acquisition_on_disk(source_dir):
    """같은 geometry 에 voxel 이 거의 같으면 같은 촬영으로 본다. 다른 날 재촬영은 geometry 부터 다르다."""
    def compare(a, b):
        images = [sitk.ReadImage(str(Path(source_dir) / image_subdir(r['split']) / r['new_img_file'])) for r in (a, b)]
        first, second = images
        if (first.GetSize() != second.GetSize()
                or not np.allclose(first.GetSpacing(), second.GetSpacing())
                or not np.allclose(first.GetOrigin(), second.GetOrigin())
                or not np.allclose(first.GetDirection(), second.GetDirection())):
            return False
        arrays = [sitk.GetArrayFromImage(image).astype(np.float32) for image in images]
        mean_abs = float(np.abs(arrays[0] - arrays[1]).mean())
        if mean_abs >= COPY_MAX_MEAN_ABS_HU:
            raise VerificationError(f"geometry 가 같은데 영상이 다르다 (평균 {mean_abs:.1f} HU): "
                                    f"{a['patient_id']}, {b['patient_id']}")
        return True
    return compare


def assign_folds(dev, seed):
    """층화 키는 severity × GT 유무, 그룹은 병원등록번호. fold 번호는 1부터다."""
    key = dev['severity'] + '_' + dev['has_gt'].astype(str)
    folds = np.zeros(len(dev), dtype=int)
    splitter = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        # development 의 nonsevere GT 가 1건이라 seed 마다 '5 미만 층' 경고가 나며, 그 1건은 어느 fold 든 하나에만 간다.
        warnings.filterwarnings('ignore', message='The least populated class in y', category=UserWarning)
        for number, (_, val) in enumerate(splitter.split(dev, key, dev['patient_key']), start=1):
            folds[val] = number
    return pd.Series(folds, index=dev.index, name='fold')


def fold_imbalance(dev, folds):
    """클래스별 fold 간 (최대 − 최소) 건수를 전체와 GT 보유분에서 각각 더한다."""
    all_folds = sorted(folds.unique())

    def spread(mask):
        table = pd.crosstab(folds[mask], dev.loc[mask, 'severity'])
        table = table.reindex(index=all_folds, columns=CLASS_ORDER, fill_value=0)
        return int((table.max() - table.min()).sum())

    everyone = pd.Series(True, index=dev.index)
    return spread(everyone) + spread(dev['has_gt'].astype(bool))


def choose_seed(dev, seeds):
    """불균형이 가장 작은 seed. 동률이면 앞선 seed 다."""
    return min(seeds, key=lambda seed: fold_imbalance(dev, assign_folds(dev, seed)))


def class_counts(frame):
    return [int((frame['severity'] == cls).sum()) for cls in CLASS_ORDER]


def verify_cohort(cohort, expected_counts, expected_patients):
    for (split, has_gt), want in expected_counts.items():
        got = class_counts(cohort[(cohort['split'] == split) & (cohort['has_gt'] == has_gt)])
        if got != want:
            raise VerificationError(f"split={split} has_gt={has_gt}: {got} (기대 {want})")
    patients = cohort['patient_key'].nunique()
    if patients != expected_patients:
        raise VerificationError(f"환자 {patients}명 (기대 {expected_patients}명)")
    if (cohort.groupby('patient_key')['split'].nunique() > 1).any():
        raise VerificationError('development 와 test 에 걸친 환자가 있다')
    dev = cohort[cohort['split'] == 'train']
    if dev['fold'].isna().any() or (dev.groupby('patient_key')['fold'].nunique() > 1).any():
        raise VerificationError('fold 가 없거나 두 fold 에 걸친 development 환자가 있다')


def cohort_table(cohort):
    """저장할 열만 남긴다. test 의 fold 는 비운다."""
    table = cohort[COHORT_COLUMNS].copy()
    table['fold'] = table['fold'].astype('Int64')
    return table.reset_index(drop=True)


def link_files(sources, dest_dir):
    """`{하위 폴더: {파일명: 원천 경로}}` 를 dest_dir 아래에 hard link 한다.

    다른 파일이 이미 같은 이름으로 있거나 목록 밖 파일이 남아 있으면 중단한다 — 이전 빌드와 섞이지 않게 한다.
    """
    dest_dir = Path(dest_dir)
    for sub, files in sources.items():
        (dest_dir / sub).mkdir(parents=True, exist_ok=True)
        for name, src in files.items():
            dst = dest_dir / sub / name
            if dst.exists():
                if not os.path.samefile(src, dst):
                    raise VerificationError(f"원천과 다른 파일이 이미 있다: {dst}")
                continue
            os.link(src, dst)
        present = set(os.listdir(dest_dir / sub))
        if present != set(files):
            raise VerificationError(f"{sub}: 목록 밖 {sorted(present - set(files))[:3]} · 누락 {sorted(set(files) - present)[:3]}")


def build_dataset(cohort, source_dir, dest_dir):
    """영상 전부와 GT 보유분의 마스크를 파일명 그대로 hard link 한다."""
    source_dir = Path(source_dir)
    sources = {sub: {} for sub in ('imagesTr', 'imagesVal', 'labelsTr', 'labelsVal')}
    for row in cohort.itertuples():
        targets = [(image_subdir(row.split), row.new_img_file)]
        if row.has_gt:
            targets.append((label_subdir(row.split), row.new_label_file))
        for sub, name in targets:
            sources[sub][name] = source_dir / sub / name
    link_files(sources, dest_dir)


def report(info, cohort, excluded, seed):
    def counts(frame):
        return ' / '.join(str(n) for n in class_counts(frame))

    print(f"\n=== 선정 (원천 {len(info)}건, N / NS / S) ===")
    for rule, group in excluded.groupby('rule', sort=False):
        print(f"  제외 {len(group)}건 ({counts(group)}, GT {int(group['has_gt'].sum())}건): {rule}")
    print(f"  코호트 {len(cohort)}건 ({counts(cohort)}) · 환자 {cohort['patient_key'].nunique()}명")
    for split, name in (('train', 'development'), ('val', 'test')):
        part = cohort[cohort['split'] == split]
        print(f"  {name} {len(part)}건 ({counts(part)}) · GT {int(part['has_gt'].sum())}건 ({counts(part[part['has_gt']])}) "
              f"· 환자 {part['patient_key'].nunique()}명")

    dev = cohort[cohort['split'] == 'train']
    print(f"\n=== fold (seed {seed}, 불균형 {fold_imbalance(dev, dev['fold'])}) ===")
    print('  fold | 분할 학습 GT | 분할 검증 GT | GT 없는 dev | 분류 학습 | 분류 검증 (N / NS / S)')
    for fold in range(1, N_FOLDS + 1):
        val, train = dev[dev['fold'] == fold], dev[dev['fold'] != fold]
        print(f"  {fold} | {int(train['has_gt'].sum())} | {int(val['has_gt'].sum())} | {int((~val['has_gt']).sum())} "
              f"| {len(train)} | {len(val)} ({counts(val)})")
    nonsevere_gt = dev[dev['has_gt'] & (dev['severity'] == 'nonsevere')]['fold'].tolist()
    print(f"  development nonsevere GT 의 fold: {nonsevere_gt}")


def main():
    parser = argparse.ArgumentParser(description='393 코호트 선정 · fold 배정 · Dataset005_gt 생성')
    parser.add_argument('--datasets_dir', default=DATASETS_DIR)
    parser.add_argument('--source', default=SOURCE)
    parser.add_argument('--dest', default=DEST)
    parser.add_argument('--crf_csv', default=CRF_CSV)
    args = parser.parse_args()

    source_dir = Path(args.datasets_dir) / args.source
    dest_dir = Path(args.datasets_dir) / args.dest
    info = pd.read_csv(source_dir / INFO_CSV)
    cohort, excluded = select_cohort(info, load_patient_keys(args.crf_csv), EXCLUDE,
                                     same_acquisition_on_disk(source_dir))

    dev_mask = cohort['split'] == 'train'
    seed = choose_seed(cohort[dev_mask], SEEDS)
    cohort['fold'] = assign_folds(cohort[dev_mask], seed).reindex(cohort.index).astype('Int64')
    verify_cohort(cohort, EXPECTED_COUNTS, EXPECTED_PATIENTS)

    build_dataset(cohort, source_dir, dest_dir)
    cohort_table(cohort).to_csv(dest_dir / 'cohort.csv', index=False)
    excluded[['patient_id', 'severity', 'split', 'has_gt', 'rule', 'reason']].to_csv(dest_dir / 'excluded.csv', index=False)
    report(info, cohort, excluded, seed)
    print(f"\n저장: {dest_dir / 'cohort.csv'} ({len(cohort)}행) · {dest_dir / 'excluded.csv'} ({len(excluded)}행)")


if __name__ == '__main__':
    main()
