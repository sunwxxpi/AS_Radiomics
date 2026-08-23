"""마스크 출처별 특징 한 벌 추출 — radiomics + DL embedding 을 CSV 하나로 낸다.

학습(`main.py`)과 분리한 이유는 GT 팔이다. 추출과 학습이 한 몸이면 GT 팔에 돌릴 때 development 167 로 분류기까지 fit 한다.
DL 가중치는 예측 팔로 학습한 한 벌뿐이라 `--base-dir` 을 GT 팔로 바꿔도 그대로 쓴다.
"""

import argparse
import os
import sys
import traceback

import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from data.loader import DataLoader
from trainer.features_extractor import RadiomicsExtractor
from utils.logger import setup_logging, close_logging

FEATURES_CSV_NAME = 'features.csv'
META_COLUMNS = ['case_id', 'severity', 'data_source']
DL_COLUMN_PREFIX = 'dl_embedding_feature_'


def parse_args():
    parser = argparse.ArgumentParser(description='마스크 출처별 특징 추출 (radiomics + DL embedding)')
    parser.add_argument('--base-dir', default=Config.BASE_DIR,
                        help='imagesTr/labelsTr/imagesVal/labelsVal 을 담은 데이터셋 디렉토리')
    parser.add_argument('--output-dir', default=None,
                        help=f'{FEATURES_CSV_NAME} 와 log.txt 를 쓸 곳 '
                             f'(기본: {Config.EXTRACTED_FEATURES_DIR}/<모드>/<데이터셋 이름>)')
    parser.add_argument('--mode', default=Config.CLASSIFICATION_MODE,
                        choices=Config.get_available_classification_modes())
    return parser.parse_args()


def resolve_dl_artifacts():
    """fold 5개 + refit 가중치와 fold 배정 CSV 를 확인해 경로를 돌려준다.

    배정 CSV 는 존재만이 아니라 컬럼과 fold 값까지 여기서 본다 — 추출기는 radiomics 를 다 뽑은 뒤에야 이 파일을 파싱해서,
    거기서 깨지면 수 시간짜리 추출을 통째로 버린다.
    """
    model_paths = Config.get_dl_model_paths()
    model_paths['refit'] = Config.get_dl_refit_model_path()
    fold_assignment_path = Config.get_dl_fold_assignment_path()

    missing = [f"{source}: {path}" for source, path in model_paths.items() if not os.path.exists(path)]
    if not os.path.exists(fold_assignment_path):
        missing.append(f"fold 배정: {fold_assignment_path}")
    if missing:
        raise RuntimeError("DL 산출물을 찾을 수 없어 embedding 을 만들 수 없다:\n  - " + "\n  - ".join(missing))

    assignment = pd.read_csv(fold_assignment_path)
    absent = [column for column in ('case_id', 'fold') if column not in assignment.columns]
    if absent:
        raise RuntimeError(f"fold 배정 {fold_assignment_path} 에 {absent} 컬럼이 없다")
    try:
        assignment['fold'].astype(int)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"fold 배정 {fold_assignment_path} 의 fold 를 정수로 읽을 수 없다: {error}") from error

    return model_paths, fold_assignment_path


def apply_dataset_dirs(base_dir):
    """`Config` 의 데이터셋 경로를 갈아끼운다.

    파생 경로 4개가 클래스 정의 시점에 계산되므로 `BASE_DIR` 만 바꾸면 이전 데이터셋에서 추출한다.
    `DL_DATASET_TAG` 도 같은 시점에 고정돼 DL 가중치는 `config.py` 의 `BASE_DIR` 이 정한 학습본에 묶인 채로 남는다.
    """
    Config.BASE_DIR = base_dir
    Config.IMAGE_TR_DIR = os.path.join(base_dir, 'imagesTr')
    Config.LABEL_TR_DIR = os.path.join(base_dir, 'labelsTr')
    Config.IMAGE_VAL_DIR = os.path.join(base_dir, 'imagesVal')
    Config.LABEL_VAL_DIR = os.path.join(base_dir, 'labelsVal')


def apply_run_settings(mode):
    """이 진입점이 실제로 도는 설정을 `Config` 에 반영한다.

    embedding 없이는 돌지 않고 모드는 라벨 어휘를 가르므로, 두 값이 요약·로그와 어긋나면 남은 기록이 실행을 잘못 설명한다.
    """
    Config.CLASSIFICATION_MODE = mode
    Config.ENABLE_DL_EMBEDDING = True


def count_image_files():
    """development · test 영상 파일 수. 추출이 조용히 건너뛴 케이스를 잡는 기준이 된다."""
    counts = {}
    for split, image_dir in (('train', Config.IMAGE_TR_DIR), ('val', Config.IMAGE_VAL_DIR)):
        if not os.path.isdir(image_dir):
            raise NotADirectoryError(f"영상 디렉토리가 없다: {image_dir}")
        counts[split] = len([f for f in os.listdir(image_dir) if f.endswith('.nii.gz')])
    return counts


def extract(mode, model_paths, fold_assignment_path):
    """두 디렉토리에서 radiomics 를 뽑고 DL embedding 을 붙인 DataFrame 을 돌려준다.

    세트 이름 `"Train"`/`"Validation"` 이 `data_source` 를 train/val 로 가르므로 `main.py` 와 같은 문자열을 넘겨야 한다.
    """
    print("\n--- 1. 레이블 로딩 ---")
    patient_info_map = DataLoader(Config.LABEL_FILE).load_labels(mode)

    print("\n--- 2. 추출기 초기화 ---")
    extractor = RadiomicsExtractor(
        enable_dl_embedding=True,
        dl_model_paths=model_paths,
        dl_model_type=Config.DL_MODEL_TYPE,
        dl_nnunet_config=Config.DL_NNUNET_CONFIG if Config.DL_MODEL_TYPE == 'nnunet' else None,
        resampled_spacing=Config.RESAMPLED_SPACING,
        resample_interpolator=Config.RESAMPLE_INTERPOLATOR,
        enable_dilation=Config.ENABLE_DILATION,
        dilation_iterations=Config.DILATION_ITERATIONS,
        degenerate_dilation_iterations=Config.DEGENERATE_MASK_DILATION_ITERATIONS
    )

    print("\n--- 3. Radiomics 특징 추출 ---")
    train_df = extractor.extract_radiomics_features_for_set(
        Config.IMAGE_TR_DIR, Config.LABEL_TR_DIR, "Train", patient_info_map, mode)
    val_df = extractor.extract_radiomics_features_for_set(
        Config.IMAGE_VAL_DIR, Config.LABEL_VAL_DIR, "Validation", patient_info_map, mode)

    radiomics_df = pd.concat([train_df, val_df], axis=0)
    if radiomics_df.empty:
        raise RuntimeError(f"Radiomics 특징을 한 건도 추출하지 못했다: {Config.BASE_DIR}")
    print(f"\n  radiomics 병합: {len(radiomics_df)}건 (train {len(train_df)} / val {len(val_df)})")

    print("\n--- 4. DL Embedding 추가 (development OOF · test refit) ---")
    return extractor.add_oof_dl_features_to_radiomics(radiomics_df, fold_assignment_path)


def order_columns(features_df):
    """`case_id · severity · data_source` 다음에 radiomics 를 이름순, DL embedding 을 번호순으로 놓는다.

    두 팔의 컬럼 이름과 순서를 사후 검사가 아니라 구성으로 맞춰 `case_id` 만으로 짝지을 수 있게 한다.
    """
    missing_meta = [column for column in META_COLUMNS if column not in features_df.columns]
    if missing_meta:
        raise RuntimeError(f"필수 컬럼이 없다: {missing_meta}")

    dl_columns = sorted((column for column in features_df.columns if column.startswith(DL_COLUMN_PREFIX)),
                        key=lambda column: int(column[len(DL_COLUMN_PREFIX):]))
    radiomics_columns = sorted(column for column in features_df.columns
                               if column not in META_COLUMNS and not column.startswith(DL_COLUMN_PREFIX))

    ordered = features_df[META_COLUMNS + radiomics_columns + dl_columns].sort_values('case_id').reset_index(drop=True)
    return ordered, radiomics_columns, dl_columns


def validate(features_df, radiomics_columns, dl_columns, image_counts):
    """CSV 를 쓰기 전 특징 개수·행 수·중복·결측을 확인한다. 어긋나면 쓰지 않고 예외를 낸다.

    DL embedding 은 개수를 절댓값으로 대조한다 — 전 행이 똑같이 다른 차원이면 행 간 대조만으로는 통과하고,
    뒤 단계가 radiomics 107 을 concat 427 로 착각한 채 돈다.
    """
    print("\n--- 5. 검증 ---")
    print(f"  radiomics {len(radiomics_columns)}개 + DL embedding {len(dl_columns)}개 ({len(features_df)}행)")

    problems = []
    if len(dl_columns) != Config.DL_EMBEDDING_DIM:
        problems.append(f"DL embedding 이 {len(dl_columns)}개다 (기대 {Config.DL_EMBEDDING_DIM})")
    if len(radiomics_columns) != Config.RADIOMICS_FEATURE_COUNT:
        problems.append(f"radiomics 특징이 {len(radiomics_columns)}개다 (기대 {Config.RADIOMICS_FEATURE_COUNT})")

    duplicated = features_df.loc[features_df['case_id'].duplicated(), 'case_id'].tolist()
    if duplicated:
        problems.append(f"case_id 중복 {len(duplicated)}건 {duplicated[:5]}")

    extracted_counts = features_df['data_source'].value_counts().to_dict()
    for split, expected in image_counts.items():
        actual = extracted_counts.get(split, 0)
        if actual != expected:
            problems.append(f"{split} 행이 {actual}건인데 영상은 {expected}건이다 — 건너뛴 케이스가 있다")
    print("  행 수: " + ", ".join(f"{split} {extracted_counts.get(split, 0)}/{expected}"
                                 for split, expected in image_counts.items()))

    na_columns = features_df.columns[features_df.isna().any()].tolist()
    if na_columns:
        problems.append(f"결측이 있는 컬럼 {len(na_columns)}개 {na_columns[:5]}")

    if problems:
        raise RuntimeError("특징 CSV 를 쓸 수 없다: " + " / ".join(problems))
    print("  검증 통과")


def main():
    args = parse_args()
    base_dir = os.path.normpath(args.base_dir)
    if not os.path.isdir(base_dir):
        # 출력 디렉토리를 만들기 전에 막는다 — 뒤에서 걸리면 지난 실행의 log.txt 부터 날린다.
        raise NotADirectoryError(f"데이터셋 디렉토리가 없다: {base_dir}")

    apply_run_settings(args.mode)
    output_dir = args.output_dir or os.path.join(Config.EXTRACTED_FEATURES_DIR, args.mode, os.path.basename(base_dir))
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, FEATURES_CSV_NAME)
    setup_logging(output_dir)

    try:
        print("--- 특징 추출 시작 ---")
        model_paths, fold_assignment_path = resolve_dl_artifacts()
        apply_dataset_dirs(base_dir)

        Config.print_config_summary()
        print(f"  데이터셋: {base_dir}")
        print(f"  DL 가중치: {Config.DL_WEIGHTS_ROOT}/{Config.DL_COMMENT_WRITER}")
        print(f"  출력: {output_path}")

        image_counts = count_image_files()
        features_df = extract(args.mode, model_paths, fold_assignment_path)
        features_df, radiomics_columns, dl_columns = order_columns(features_df)
        validate(features_df, radiomics_columns, dl_columns, image_counts)

        # 쓰다 끊기면 구조는 멀쩡하고 행만 모자란 CSV 가 남아 뒤 단계가 그대로 읽는다.
        temp_path = output_path + '.tmp'
        features_df.to_csv(temp_path, index=False)
        os.replace(temp_path, output_path)
        print(f"\n  저장: {output_path} ({len(features_df)}행 × {len(features_df.columns)}열)")
        print("\n--- 특징 추출 완료 ---")

    except Exception as error:
        print(f"오류 발생: {error}")
        # main.py 와 달리 stdout 으로 보낸다 — 이 log.txt 가 추출의 유일한 내력이라 스택이 빠지면 원인이 남지 않는다.
        traceback.print_exc(file=sys.stdout)
        if os.path.exists(output_path):
            print(f"\n  경고: {output_path} 는 지난 실행 것이고 이번 실행의 결과가 아니다.")
        raise

    finally:
        close_logging()


if __name__ == "__main__":
    main()
