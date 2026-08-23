"""예측 팔과 GT 팔의 특징 CSV 를 대조한다 — 짝짓기 전제와 두 팔이 공유하는 DL embedding 의 규모.

`case_id` 로 바로 짝지으려면 컬럼과 test 83 의 라벨이 같아야 하고, GT development 167 이 예측 322 의 부분집합이어야 한다.
crop 창이 같은 케이스는 영상이 같아 DL embedding 도 바이트 동일이 되므로, 그 수가 곧 두 팔이 radiomics 로만 갈리는 케이스 수다.
"""

import argparse
import os
import sys

import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config

META_COLUMNS = ['case_id', 'severity', 'data_source']
SPLIT_LABELS = {'train': 'development', 'val': 'test'}
DL_COLUMN_PREFIX = 'dl_embedding_feature_'
CROP_WINDOW_COLUMNS = ['crop_start_x', 'crop_end_x', 'crop_start_y', 'crop_end_y', 'crop_start_z', 'crop_end_z']
GT_DATASET_DIR = './data/datasets/Dataset004_gt_cropped'


def parse_args():
    parser = argparse.ArgumentParser(description='두 팔의 특징 CSV 대조')
    parser.add_argument('--pred-dataset', default=Config.BASE_DIR, help='예측 마스크 팔 데이터셋 디렉토리')
    parser.add_argument('--gt-dataset', default=GT_DATASET_DIR, help='GT 마스크 팔 데이터셋 디렉토리')
    parser.add_argument('--pred-features', default=None,
                        help=f'기본: {Config.EXTRACTED_FEATURES_DIR}/<모드>/<예측 팔 이름>/features.csv')
    parser.add_argument('--gt-features', default=None,
                        help=f'기본: {Config.EXTRACTED_FEATURES_DIR}/<모드>/<GT 팔 이름>/features.csv')
    parser.add_argument('--output',
                        default=os.path.join(Config.EXTRACTED_FEATURES_DIR, Config.CLASSIFICATION_MODE, 'arm_comparison.csv'),
                        help='케이스별 대조 결과 CSV')
    return parser.parse_args()


def default_features_path(dataset_dir):
    return os.path.join(Config.EXTRACTED_FEATURES_DIR, Config.CLASSIFICATION_MODE,
                        os.path.basename(os.path.normpath(dataset_dir)), 'features.csv')


def load_features(path, arm):
    features_df = pd.read_csv(path)
    duplicated = features_df.loc[features_df['case_id'].duplicated(), 'case_id'].tolist()
    if duplicated:
        raise RuntimeError(f"{arm} 팔에 case_id 중복 {len(duplicated)}건 {duplicated[:5]}")
    print(f"  {arm} 팔: {path} ({len(features_df)}행 × {len(features_df.columns)}열)")
    return features_df


def load_crop_windows(dataset_dir):
    """`patient_id` 를 인덱스로 한 crop 창 좌표. 데이터셋마다 자기 마스크의 centroid 로 잡은 창이다."""
    path = os.path.join(dataset_dir, 'crop_window.csv')
    window_df = pd.read_csv(path)
    duplicated = window_df.loc[window_df['patient_id'].duplicated(), 'patient_id'].tolist()
    if duplicated:
        # 중복을 두면 뒤의 .loc 이 창을 여러 줄 꺼내 좌표 배열의 길이가 어긋난 broadcast 오류로만 드러난다.
        raise RuntimeError(f"{path} 에 patient_id 중복 {len(duplicated)}건 {duplicated[:5]}")
    return window_df.set_index('patient_id')[CROP_WINDOW_COLUMNS]


def check_feature_counts(features_df, arm):
    """특징 개수를 절댓값으로 대조한다.

    컬럼이 비어도 케이스별 대조의 `.all(axis=1)` 은 빈 배열을 전부 True 로 내므로, 개수를 안 보면 "전부 동일" 이라는 수치가 날조된다.
    """
    dl_count = sum(1 for column in features_df.columns if column.startswith(DL_COLUMN_PREFIX))
    radiomics_count = sum(1 for column in features_df.columns
                          if column not in META_COLUMNS and not column.startswith(DL_COLUMN_PREFIX))

    problems = []
    if dl_count != Config.DL_EMBEDDING_DIM:
        problems.append(f"{arm} 팔의 DL embedding 이 {dl_count}개다 (기대 {Config.DL_EMBEDDING_DIM})")
    if radiomics_count != Config.RADIOMICS_FEATURE_COUNT:
        problems.append(f"{arm} 팔의 radiomics 가 {radiomics_count}개다 (기대 {Config.RADIOMICS_FEATURE_COUNT})")
    return problems


def check_splits(features_df, arm):
    """`data_source` 가 train·val 둘뿐인지. 모르는 값이 섞이면 아래 집합 검사가 빈 집합끼리 견주며 통과한다."""
    present = set(features_df['data_source'])
    unknown = sorted(present - set(SPLIT_LABELS))
    if unknown:
        return [f"{arm} 팔에 모르는 data_source {unknown}"]
    missing = sorted(set(SPLIT_LABELS) - present)
    if missing:
        return [f"{arm} 팔에 {missing} 행이 한 건도 없다"]
    return []


def check_columns(pred_df, gt_df):
    """컬럼 이름과 순서가 같은지. 다르면 두 팔을 같은 특징 공간으로 볼 수 없다."""
    if list(pred_df.columns) == list(gt_df.columns):
        print(f"  컬럼: 이름·순서 동일 ({len(pred_df.columns)}열)")
        return []
    only_pred = [column for column in pred_df.columns if column not in set(gt_df.columns)]
    only_gt = [column for column in gt_df.columns if column not in set(pred_df.columns)]
    if only_pred or only_gt:
        return [f"컬럼 불일치 — 예측 팔만 {len(only_pred)}개 {only_pred[:5]}, GT 팔만 {len(only_gt)}개 {only_gt[:5]}"]
    return ["컬럼 이름은 같은데 순서가 다르다"]


def check_case_sets(pred_df, gt_df):
    """test 83 은 두 팔이 같은 집합이어야 하고 GT development 는 예측 development 의 부분집합이어야 한다."""
    problems = []
    pred_by_split = {split: frame for split, frame in pred_df.groupby('data_source')}
    gt_by_split = {split: frame for split, frame in gt_df.groupby('data_source')}

    for split, expect_equal in (('val', True), ('train', False)):
        pred_cases = set(pred_by_split.get(split, pd.DataFrame(columns=pred_df.columns))['case_id'])
        gt_cases = set(gt_by_split.get(split, pd.DataFrame(columns=gt_df.columns))['case_id'])
        label = SPLIT_LABELS[split]

        if expect_equal and pred_cases != gt_cases:
            problems.append(f"{label} case_id 집합이 다르다 — 예측 팔만 {len(pred_cases - gt_cases)}건, "
                            f"GT 팔만 {len(gt_cases - pred_cases)}건")
        elif not expect_equal and not gt_cases <= pred_cases:
            problems.append(f"GT {label} 이 예측 {label} 의 부분집합이 아니다 — {len(gt_cases - pred_cases)}건 초과")
        else:
            relation = '동일' if expect_equal else '부분집합'
            print(f"  {label}: 예측 {len(pred_cases)}건 / GT {len(gt_cases)}건 — {relation}")

    return problems


def check_labels(pred_df, gt_df):
    """공통 케이스의 `severity` 가 같은지. 어긋나면 두 팔의 표가 다른 정답을 쓴다."""
    merged = pred_df[['case_id', 'severity']].merge(gt_df[['case_id', 'severity']], on='case_id', suffixes=('_pred', '_gt'))
    mismatched = merged.loc[merged['severity_pred'] != merged['severity_gt'], 'case_id'].tolist()
    if mismatched:
        return [f"라벨이 다른 케이스 {len(mismatched)}건 {mismatched[:5]}"]
    print(f"  라벨: 공통 {len(merged)}건 전부 동일")
    return []


def compare_cases(pred_df, gt_df, pred_windows, gt_windows):
    """공통 케이스마다 crop 창 · DL embedding · radiomics 가 두 팔에서 같은지 표로 만든다."""
    dl_columns = [column for column in pred_df.columns if column.startswith(DL_COLUMN_PREFIX)]
    radiomics_columns = [column for column in pred_df.columns
                         if column not in META_COLUMNS and not column.startswith(DL_COLUMN_PREFIX)]

    common = sorted(set(pred_df['case_id']) & set(gt_df['case_id']))
    pred_common = pred_df.set_index('case_id').loc[common]
    gt_common = gt_df.set_index('case_id').loc[common]

    patient_ids = [case_id.rsplit('_', 1)[0] for case_id in common]
    window_same = (pred_windows.loc[patient_ids].to_numpy() == gt_windows.loc[patient_ids].to_numpy()).all(axis=1)

    return pd.DataFrame({
        'case_id': common,
        'patient_id': patient_ids,
        'split': pred_common['data_source'].to_numpy(),
        'severity': pred_common['severity'].to_numpy(),
        'crop_window_same': window_same,
        'dl_embedding_same': (pred_common[dl_columns].to_numpy() == gt_common[dl_columns].to_numpy()).all(axis=1),
        'radiomics_same': (pred_common[radiomics_columns].to_numpy() == gt_common[radiomics_columns].to_numpy()).all(axis=1),
    })


def report(comparison_df):
    """케이스별 표를 요약하고, 창과 embedding 이 따로 노는 케이스를 문제로 돌려준다."""
    if comparison_df.empty:
        return ["공통 케이스가 한 건도 없다"]

    print("\n--- 두 팔이 공유하는 것 ---")
    for column, label in (('crop_window_same', 'crop 창 동일'),
                          ('dl_embedding_same', 'DL embedding 바이트 동일'),
                          ('radiomics_same', 'radiomics 동일')):
        by_split = comparison_df.loc[comparison_df[column]].groupby('split').size().to_dict()
        print(f"  {label}: {int(comparison_df[column].sum())}건 / {len(comparison_df)}건 "
              f"(development {by_split.get('train', 0)} · test {by_split.get('val', 0)})")

    problems = []
    window_only = comparison_df.loc[comparison_df['crop_window_same'] & ~comparison_df['dl_embedding_same'], 'case_id'].tolist()
    embedding_only = comparison_df.loc[~comparison_df['crop_window_same'] & comparison_df['dl_embedding_same'], 'case_id'].tolist()
    if window_only:
        problems.append(f"crop 창이 같은데 DL embedding 이 다른 케이스 {len(window_only)}건 {window_only[:5]}")
    if embedding_only:
        problems.append(f"crop 창이 다른데 DL embedding 이 같은 케이스 {len(embedding_only)}건 {embedding_only[:5]}")
    if comparison_df['radiomics_same'].all():
        problems.append("공통 케이스의 radiomics 가 전부 같다 — 두 CSV 가 같은 팔에서 나왔을 수 있다")
    return problems


def main():
    args = parse_args()
    pred_path = args.pred_features or default_features_path(args.pred_dataset)
    gt_path = args.gt_features or default_features_path(args.gt_dataset)

    print("--- 두 팔 특징 CSV 대조 ---")
    pred_df = load_features(pred_path, '예측')
    gt_df = load_features(gt_path, 'GT')

    print("\n--- 짝짓기 전제 ---")
    problems = (check_feature_counts(pred_df, '예측') + check_feature_counts(gt_df, 'GT')
                + check_splits(pred_df, '예측') + check_splits(gt_df, 'GT')
                + check_columns(pred_df, gt_df) + check_case_sets(pred_df, gt_df) + check_labels(pred_df, gt_df))
    if problems:
        # 컬럼이나 케이스 집합이 어긋나면 아래 케이스별 대조는 다른 것끼리 견주는 것이 된다.
        print("\n대조 실패: " + " / ".join(problems))
        return 1

    comparison_df = compare_cases(pred_df, gt_df,
                                  load_crop_windows(args.pred_dataset), load_crop_windows(args.gt_dataset))
    problems = report(comparison_df)
    if problems:
        # 통과했을 때만 쓴다 — 실패한 실행이 덮어쓰면 지난 대조 결과가 사라진다.
        print("\n대조 실패 (결과를 쓰지 않았다): " + " / ".join(problems))
        return 1

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    comparison_df.to_csv(args.output, index=False)
    print(f"\n  저장: {args.output} ({len(comparison_df)}행)")
    print("\n--- 대조 완료 ---")
    return 0


if __name__ == "__main__":
    sys.exit(main())
