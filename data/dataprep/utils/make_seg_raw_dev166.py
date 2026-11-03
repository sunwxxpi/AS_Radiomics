"""development GT 166건으로 nnU-Net raw `Dataset005_KMU_AVC_DEV166` 을 만든다.

test 83 은 넣지 않는다. planning 이 낸 강도 통계를 DL 팔의 정규화 상수로도 쓰므로, test 가 들어가면 그 상수에 test 가 섞인다.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from make_cohort_393 import VerificationError, link_files

COHORT_DIR = '/home/psw/AS_Radiomics/data/datasets/Dataset005_gt'
RAW_ROOT = '/home/psw/nnUNet/data/nnUNet_raw'
DATASET_NAME = 'Dataset005_KMU_AVC_DEV166'
EXPECTED_CASES = 166


def segmentation_cases(cohort):
    return cohort[(cohort['split'] == 'train') & cohort['has_gt']].reset_index(drop=True)


def build_raw_dataset(cases, source_dir, raw_dir):
    """영상과 GT 를 파일명 그대로 imagesTr · labelsTr 에 hard link 하고 dataset.json 을 쓴다."""
    source_dir, raw_dir = Path(source_dir), Path(raw_dir)
    link_files({'imagesTr': {name: source_dir / 'imagesTr' / name for name in cases['new_img_file']},
                'labelsTr': {name: source_dir / 'labelsTr' / name for name in cases['new_label_file']}}, raw_dir)
    dataset = {'channel_names': {'0': 'CT'},
               'labels': {'background': 0, 'aortic valve calcium': 1},
               'numTraining': len(cases),
               'file_ending': '.nii.gz'}
    (raw_dir / 'dataset.json').write_text(json.dumps(dataset, indent=4))


def main():
    parser = argparse.ArgumentParser(description='development GT 로 nnU-Net raw 데이터셋 생성')
    parser.add_argument('--cohort_dir', default=COHORT_DIR)
    parser.add_argument('--raw_dir', default=str(Path(RAW_ROOT) / DATASET_NAME))
    args = parser.parse_args()

    cases = segmentation_cases(pd.read_csv(Path(args.cohort_dir) / 'cohort.csv'))
    if len(cases) != EXPECTED_CASES:
        raise VerificationError(f"development GT {len(cases)}건 (기대 {EXPECTED_CASES}건)")
    build_raw_dataset(cases, args.cohort_dir, args.raw_dir)
    counts = cases['severity'].value_counts()
    print(f"저장: {args.raw_dir} ({len(cases)}건, " + ' / '.join(f"{c} {counts.get(c, 0)}" for c in
                                                             ('normal', 'nonsevere', 'severe')) + ')')


if __name__ == '__main__':
    main()
