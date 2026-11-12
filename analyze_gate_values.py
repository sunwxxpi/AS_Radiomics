"""fold held-out 환자별 영상 몫과 gate 가 그 몫을 옮긴 양을 클래스 · 마스크 품질과 견준다.

입력은 `extract_gate_values.py` 가 stage 1 실행마다 남긴 차원별 gate 값이다. 실행을 여러 개 주면 같은 표에 나란히 낸다.
마스크 품질은 crop 안 예측 마스크 부피, crop 창이 잘라낸 마스크 비율, 분할 OOF Dice(GT 가 있는 케이스만)다.
환자번호는 Dice 를 케이스에 잇는 데만 쓰고, 출력에는 케이스 단위 행이 없다. test 는 읽지 않는다.
"""

import argparse
import datetime
import os
import sys
import traceback

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from gated_models.gate_values import (GATE_VALUES_NPZ_NAME, association_rows, class_rows, dimension_association_rows,
                                      gate_shift, image_share)
from stats.metrics import CLASS_LABELS
from trainer.branches import default_features_path
from utils.logger import close_logging, setup_logging

CLASS_CSV_NAME = 'image_share_by_class.csv'
ASSOCIATIONS_CSV_NAME = 'patient_associations.csv'
DIMENSIONS_CSV_NAME = 'dimension_associations.csv'
VOLUME_COLUMN = 'original_shape_VoxelVolume'
IMAGE_SUFFIX = '_0000.nii.gz'


def parse_args():
    parser = argparse.ArgumentParser(description='환자별 영상 몫 · gate 이동과 클래스 · 마스크 품질의 관계 (development)')
    parser.add_argument('--run', nargs='+', required=True, metavar='이름=디렉토리',
                        help='extract_gate_values.py 를 돌린 stage 1 실행. 이름이 표의 run 열이 된다')
    parser.add_argument('--features', default=None,
                        help=f'예측 마스크 부피를 읽을 특징 CSV (기본: {default_features_path(Config.CLASSIFICATION_MODE)})')
    parser.add_argument('--crop-window', required=True, help='crop 데이터셋의 crop_window.csv')
    parser.add_argument('--cohort', required=True, help='환자번호와 영상 파일명을 잇는 cohort.csv')
    parser.add_argument('--oof-dice', required=True, help='분할 학습의 케이스별 OOF Dice CSV')
    parser.add_argument('--output-dir', required=True)
    return parser.parse_args()


def parse_runs(items):
    runs = {}
    for item in items:
        label, separator, directory = item.partition('=')
        if not separator or not label or not directory:
            raise ValueError(f"--run 은 이름=디렉토리 꼴이다: {item}")
        runs[label] = directory
    return runs


def case_of_file(names):
    return names.str.replace(IMAGE_SUFFIX, '', regex=False)


def load_targets(case_ids, features_path, crop_window_path, cohort_path, oof_dice_path):
    """`case_ids` 순서의 마스크 품질 배열들. OOF Dice 는 GT 가 없는 케이스에서 NaN 이다."""
    volume = pd.read_csv(features_path, usecols=['case_id', VOLUME_COLUMN]).set_index('case_id')[VOLUME_COLUMN]
    window = pd.read_csv(crop_window_path, usecols=['new_img_file', 'voxel_loss_ratio'])
    crop_loss = window.set_index(case_of_file(window['new_img_file']))['voxel_loss_ratio']
    cohort = pd.read_csv(cohort_path, usecols=['patient_id', 'new_img_file'])
    case_of_patient = dict(zip(cohort['patient_id'], case_of_file(cohort['new_img_file'])))
    dice = pd.read_csv(oof_dice_path, usecols=['patient_id', 'dice'])
    dice = dice.set_index(dice['patient_id'].map(case_of_patient))['dice']

    for name, series in (('특징 CSV', volume), ('crop_window', crop_loss)):
        absent = [case_id for case_id in case_ids if case_id not in series.index]
        if absent:
            raise RuntimeError(f"{name} 에 없는 케이스가 {len(absent)}건 있다")
    return {'predicted_volume': volume.reindex(case_ids).to_numpy(dtype=float),
            'crop_loss': crop_loss.reindex(case_ids).to_numpy(dtype=float),
            'oof_dice': dice.reindex(case_ids).to_numpy(dtype=float)}


def run(args, output_dir):
    by_class, patient, dimensions = [], [], []
    for label, directory in parse_runs(args.run).items():
        values = np.load(os.path.join(directory, GATE_VALUES_NPZ_NAME))
        case_ids, labels, folds = values['case_ids'].tolist(), values['true_labels'], values['folds']
        gate, h_r, h_d = values['gate'], values['radiomics_projection'], values['dl_projection']
        measures = {'image_share': image_share(gate, h_r, h_d), 'gate_shift': gate_shift(gate, h_r, h_d)}
        severity = np.array([CLASS_LABELS.index(item) for item in labels], dtype=float)
        targets = {'class': severity,
                   **load_targets(case_ids, args.features, args.crop_window, args.cohort, args.oof_dice)}

        by_class += [{'run': label, **row} for row in class_rows(labels, measures)]
        patient += [{'run': label, 'value': name, **row}
                    for name, measure in measures.items() for row in association_rows(measure, targets)]
        dimensions += [{'run': label, **row} for row in dimension_association_rows(gate, folds, targets)]
        print(f"  {label}: {len(case_ids)}건 · 영상 몫 {measures['image_share'].mean():.3f} ± {measures['image_share'].std():.3f}"
              f" · gate 이동 SD {measures['gate_shift'].std():.4f}")

    for name, rows in ((CLASS_CSV_NAME, by_class), (ASSOCIATIONS_CSV_NAME, patient), (DIMENSIONS_CSV_NAME, dimensions)):
        frame = pd.DataFrame(rows)
        frame.to_csv(os.path.join(output_dir, name), index=False)
        print(f"\n--- {name} ---")
        print(frame.to_string(index=False, float_format=lambda value: f'{value:.4f}'))


def main():
    args = parse_args()
    args.features = args.features or default_features_path(Config.CLASSIFICATION_MODE)
    log_dir = os.path.join(args.output_dir, 'logs', datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    os.makedirs(log_dir, exist_ok=True)
    setup_logging(log_dir)

    try:
        print("--- gate 분석 시작 ---")
        run(args, args.output_dir)
        print("\n--- gate 분석 완료 ---")
    except Exception as error:
        print(f"오류 발생: {error}")
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        close_logging()


if __name__ == '__main__':
    main()
