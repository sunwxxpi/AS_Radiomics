"""같은 test 케이스에서 예측 마스크 팔과 expert 마스크 팔의 환자별 영상 몫 · gate 이동을 짝지어 견준다.

입력은 `extract_gate_values.py --test` 가 stage 1 실행과 그 아래 `gt_arm/` 에 남긴 차원별 gate 값이다. 망은 두 팔이 같고 입력만 다르다.
두 팔의 crop 창이 같은 케이스는 영상 입력이 같아 radiomics 만 다르므로 따로 묶는다. 출력에는 케이스 단위 행이 없다.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from gated_models.gate_values import TEST_GATE_VALUES_NPZ_NAME, gate_shift, image_share
from stats.metrics import CLASS_LABELS

ARM_DIR_NAME = 'gt_arm'
OUTPUT_CSV_NAME = 'arm_comparison.csv'
MASK_FILE_SUFFIX = '.nii.gz'
WINDOW_COLUMNS = ['crop_start_x', 'crop_start_y', 'crop_start_z']


def parse_args():
    parser = argparse.ArgumentParser(description='test 에서 예측 팔과 expert 팔의 환자별 영상 몫 · gate 이동 짝비교')
    parser.add_argument('--run', nargs='+', required=True, metavar='이름=디렉토리',
                        help='extract_gate_values.py --test 를 두 팔 다 돌린 stage 1 실행. 이름이 표의 run 열이 된다')
    parser.add_argument('--crop-window-predicted', required=True, help='예측 팔 crop 데이터셋의 crop_window.csv')
    parser.add_argument('--crop-window-expert', required=True, help='expert 팔 crop 데이터셋의 crop_window.csv')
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


def load_measures(directory):
    """`case_id` 를 색인으로 한 환자별 영상 몫 · gate 이동과 정답 라벨."""
    values = np.load(os.path.join(directory, TEST_GATE_VALUES_NPZ_NAME))
    components = (values['gate'], values['radiomics_projection'], values['dl_projection'])
    return pd.DataFrame({'label': values['true_labels'], 'image_share': image_share(*components),
                         'gate_shift': gate_shift(*components)}, index=values['case_ids'])


def same_window(case_ids, predicted_path, expert_path):
    """케이스마다 두 팔의 crop 창 시작점이 같은지."""
    starts = []
    for path in (predicted_path, expert_path):
        frame = pd.read_csv(path)
        frame = frame.set_index(frame['new_label_file'].str.removesuffix(MASK_FILE_SUFFIX))
        absent = [case_id for case_id in case_ids if case_id not in frame.index]
        if absent:
            raise RuntimeError(f"{path} 에 없는 test 케이스가 {len(absent)}건 있다")
        starts.append(frame.loc[case_ids, WINDOW_COLUMNS].to_numpy())
    return (starts[0] == starts[1]).all(axis=1)


def group_rows(predicted, expert, groups):
    rows = []
    for measure in ('image_share', 'gate_shift'):
        for name, members in groups.items():
            a, b = predicted.loc[members, measure].to_numpy(), expert.loc[members, measure].to_numpy()
            difference = a - b
            # 차이가 전부 0 이면 부호순위검정이 정의되지 않는다.
            p_value = wilcoxon(a, b).pvalue if np.any(difference != 0) else float('nan')
            rows.append({'measure': measure, 'group': name, 'n': int(members.sum()),
                         'predicted_mean': a.mean(), 'predicted_sd': a.std(), 'expert_mean': b.mean(),
                         'expert_sd': b.std(), 'difference_mean': difference.mean(), 'difference_sd': difference.std(),
                         'p_value': p_value})
    return rows


def compare(runs, predicted_window_path, expert_window_path):
    rows = []
    for label, directory in runs.items():
        predicted = load_measures(directory)
        expert = load_measures(os.path.join(directory, ARM_DIR_NAME))
        if sorted(predicted.index) != sorted(expert.index):
            raise RuntimeError(f"{label}: 두 팔의 test 케이스가 다르다")
        expert = expert.loc[predicted.index]
        if predicted['label'].tolist() != expert['label'].tolist():
            raise RuntimeError(f"{label}: 두 팔의 정답 라벨이 다르다")
        same = same_window(list(predicted.index), predicted_window_path, expert_window_path)
        groups = {'all': np.ones(len(predicted), dtype=bool),
                  **{name: (predicted['label'] == name).to_numpy() for name in CLASS_LABELS},
                  'same window': same, 'different window': ~same}
        rows += [{'run': label, **row} for row in group_rows(predicted, expert, groups)]
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    frame = compare(parse_runs(args.run), args.crop_window_predicted, args.crop_window_expert)
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, OUTPUT_CSV_NAME)
    frame.to_csv(path, index=False)
    print(frame.to_string(index=False, float_format=lambda value: f'{value:.4f}'))
    print(f"저장: {path}")


if __name__ == '__main__':
    main()
