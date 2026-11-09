"""마스크 출처별 특징 한 벌 추출 — radiomics + DL embedding 을 CSV 하나로 낸다.

학습(`main.py`)과 분리한 이유는 GT 팔이다. 추출과 학습이 한 몸이면 GT 팔에 돌릴 때 development 166 으로 분류기까지 fit 한다.
DL 가중치는 예측 팔로 학습한 한 벌뿐이라 `--base-dir` 을 GT 팔로 바꿔도 그대로 쓴다.
"""

import argparse
import json
import os
import sys
import traceback

import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from data.loader import DataLoader
from trainer.branches import (FEATURES_CSV_NAME, PROVENANCE_JSON_NAME, features_dataset_name, file_sha256,
                              read_provenance)
from trainer.features_extractor import EMBEDDING_SOURCES, RadiomicsExtractor
from utils.logger import setup_logging, close_logging

META_COLUMNS = ['case_id', 'severity', 'data_source']
DL_COLUMN_PREFIX = 'dl_embedding_feature_'


def parse_args():
    parser = argparse.ArgumentParser(description='마스크 출처별 특징 추출 (radiomics + DL embedding)')
    parser.add_argument('--base-dir', default=Config.BASE_DIR,
                        help='imagesTr/labelsTr/imagesVal/labelsVal 을 담은 데이터셋 디렉토리')
    parser.add_argument('--output-dir', default=None,
                        help=f'{FEATURES_CSV_NAME} 와 log.txt 를 쓸 곳 '
                             f'(기본: {Config.EXTRACTED_FEATURES_DIR}/<모드>/<데이터셋 이름[_출처]>)')
    parser.add_argument('--mode', default=Config.CLASSIFICATION_MODE,
                        choices=Config.get_available_classification_modes())
    parser.add_argument('--embedding-source', default=Config.CANONICAL_EMBEDDING_SOURCE,
                        choices=list(EMBEDDING_SOURCES),
                        help='oof: development 행마다 그 행을 검증으로 뺀 fold 모델, refit: 393행 전부 refit 모델. '
                             '기본값이 정본 출처라 읽는 쪽의 기본 경로와 여기 출력 자리가 같다')
    parser.add_argument('--reuse-radiomics', default=None,
                        help='이미 뽑아 둔 특징 CSV. radiomics 열을 그대로 쓰고 DL embedding 만 다시 붙인다')
    return parser.parse_args()


def resolve_dl_artifacts(embedding_source):
    """이번 실행이 쓰는 가중치와 fold 배정 CSV 를 확인해 경로를 돌려준다.

    배정 CSV 는 존재만이 아니라 컬럼과 fold 값까지 여기서 본다 — 추출기는 radiomics 를 다 뽑은 뒤에야 이 파일을 파싱해서,
    거기서 깨지면 수 시간짜리 추출을 통째로 버린다.
    `'refit'` 은 fold 가중치를 안 쓰므로 싣지 않는다 — 추출기가 경로마다 인코더 한 벌을 GPU 에 올린다.
    """
    model_paths = {'refit': Config.get_dl_refit_model_path()}
    if embedding_source == 'oof':
        model_paths.update(Config.get_dl_model_paths())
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


def load_reused_radiomics(path, patient_info_map, mode):
    """이미 뽑아 둔 특징 CSV 에서 radiomics 열만 되살리고 `image_path` 와 `severity` 를 다시 세운다.

    `severity` 는 CSV 를 베끼지 않고 이번 `mode` 의 라벨 맵에서 다시 뽑는다 — 베끼면 multi CSV 를 재사용한 binary 실행이 multi 라벨을 달고 나온다.
    `data_source` 가 영상 디렉토리를 가르고 파일 이름은 `<case_id>_0000.nii.gz` 다. 한 건이라도 파일이 없으면 뒤 단계가 그 행만 조용히 빼므로 여기서 멈춘다.
    radiomics 값은 `round_trip` 으로 읽는다 — 기본 파서는 마지막 비트를 흘려 두 팔의 짝비교가 어긋난다.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"재사용할 특징 CSV 가 없다: {path}")

    reused = pd.read_csv(path, float_precision='round_trip')
    absent = [column for column in META_COLUMNS if column not in reused.columns]
    if absent:
        raise RuntimeError(f"재사용할 특징 CSV 에 {absent} 컬럼이 없다: {path}")

    provenance = read_provenance(path)
    if provenance is None:
        raise RuntimeError(f"{path} 에 내력 파일이 없어 어느 데이터셋에서 뽑은 radiomics 인지 확인할 수 없다 "
                           "— 사이드카를 같이 옮기거나 그 데이터셋에서 다시 뽑는다")
    recorded_base = provenance.get('base_dir')
    if not recorded_base or not isinstance(recorded_base, str):
        raise RuntimeError(f"{path} 의 내력에 base_dir 이 없다 — 어느 데이터셋에서 뽑은 radiomics 인지 확인할 수 없다")
    if os.path.realpath(recorded_base) != os.path.realpath(Config.BASE_DIR):
        raise RuntimeError(f"재사용할 radiomics 는 {recorded_base} 에서 뽑은 것이고 이번 실행은 {Config.BASE_DIR} 이다 "
                           "— 영상이 다르면 radiomics 와 embedding 이 서로 다른 벌에서 온 CSV 가 된다")

    radiomics_df = reused.drop(columns=[c for c in reused.columns if c.startswith(DL_COLUMN_PREFIX)])
    image_dirs = {'train': Config.IMAGE_TR_DIR, 'val': Config.IMAGE_VAL_DIR}
    unknown = sorted(set(radiomics_df['data_source']) - set(image_dirs), key=str)
    if unknown:
        raise RuntimeError(f"모르는 data_source {unknown}")

    patient_ids = [str(case_id).rsplit('_', 1)[0] for case_id in radiomics_df['case_id']]
    unlabelled = sorted({pid for pid in patient_ids if patient_info_map.get(pid) is None})
    if unlabelled:
        raise RuntimeError(f"{mode} 라벨 맵에 없는 환자 {len(unlabelled)}명 {unlabelled[:5]}")
    radiomics_df['severity'] = [patient_info_map[pid] for pid in patient_ids]

    radiomics_df['image_path'] = [os.path.join(image_dirs[source], f'{case_id}_0000.nii.gz')
                                  for source, case_id in zip(radiomics_df['data_source'], radiomics_df['case_id'])]
    missing = [p for p in radiomics_df['image_path'] if not os.path.exists(p)]
    if missing:
        raise RuntimeError(f"영상 파일이 없는 행 {len(missing)}건 {missing[:3]}")

    counts = radiomics_df['data_source'].value_counts().to_dict()
    print(f"  radiomics 재사용: {path} ({len(radiomics_df)}건, " +
          ", ".join(f"{source} {counts.get(source, 0)}" for source in image_dirs) + ")")
    return radiomics_df


def extract(mode, model_paths, fold_assignment_path, embedding_source, reuse_radiomics):
    """radiomics 에 DL embedding 을 붙인 DataFrame 을 돌려준다.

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

    print("\n--- 3. Radiomics 특징 ---")
    if reuse_radiomics:
        radiomics_df = load_reused_radiomics(reuse_radiomics, patient_info_map, mode)
    else:
        train_df = extractor.extract_radiomics_features_for_set(
            Config.IMAGE_TR_DIR, Config.LABEL_TR_DIR, "Train", patient_info_map, mode)
        val_df = extractor.extract_radiomics_features_for_set(
            Config.IMAGE_VAL_DIR, Config.LABEL_VAL_DIR, "Validation", patient_info_map, mode)

        radiomics_df = pd.concat([train_df, val_df], axis=0)
        print(f"\n  radiomics 병합: {len(radiomics_df)}건 (train {len(train_df)} / val {len(val_df)})")
    if radiomics_df.empty:
        raise RuntimeError(f"Radiomics 특징이 한 건도 없다: {Config.BASE_DIR}")

    print(f"\n--- 4. DL Embedding 추가 (출처 {embedding_source}) ---")
    return extractor.add_dl_embedding_to_radiomics(radiomics_df, fold_assignment_path, embedding_source)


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


def _same_directory(left, right):
    """두 경로가 같은 디렉토리를 가리키나. 링크·하드링크·bind mount 를 다 포함한다."""
    try:
        return os.path.samefile(left, right)
    except OSError:
        return False


def _describe_output_clash(output_path, base_dir, args):
    """출력 자리에 이번 실행과 다른 조건으로 뽑은 CSV 가 이미 있으면 그것을 한 줄로 설명한다.

    같은 조건의 재실행은 덮어써도 되므로 `None` 을 돌려준다. 내력을 못 읽으면 무엇이 덮이는지 모르는 것이라 설명을 돌려준다.
    """
    if not os.path.exists(output_path):
        return None
    try:
        provenance = read_provenance(output_path)
    except (OSError, ValueError, RuntimeError) as error:
        return f"내력을 읽을 수 없는 CSV ({error})"
    if provenance is None:
        return "내력 없는 CSV"

    current = {'base_dir': os.path.normpath(base_dir), 'mode': args.mode, 'embedding_source': args.embedding_source}
    differing = {key: provenance.get(key) for key, value in current.items() if provenance.get(key) != value}
    if not differing:
        return None
    return " · ".join(f"{key}={value}" for key, value in differing.items())


def main():
    args = parse_args()
    base_dir = os.path.normpath(args.base_dir)
    if not os.path.isdir(base_dir):
        # 출력 디렉토리를 만들기 전에 막는다 — 뒤에서 걸리면 지난 실행의 log.txt 부터 날린다.
        raise NotADirectoryError(f"데이터셋 디렉토리가 없다: {base_dir}")

    apply_run_settings(args.mode)
    # 출처를 디렉토리 이름에 넣는다 — 안 그러면 두 출처의 기본 출력 자리가 같아 뒤에 뽑은 쪽이 앞의 것을 겨눈다.
    output_dir = args.output_dir or os.path.join(Config.EXTRACTED_FEATURES_DIR, args.mode,
                                                 features_dataset_name(base_dir, args.embedding_source))
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, FEATURES_CSV_NAME)
    # 아래 세 검사는 전부 setup_logging 앞이라야 한다. 그 함수가 출력 디렉토리의 log.txt 를 잘라 여는다.
    if args.reuse_radiomics is not None and not args.reuse_radiomics.strip():
        # 쉘 변수가 안 잡히면 빈 문자열로 들어온다. 그대로 두면 재사용 검사를 다 건너뛰고 몇 시간짜리 전체 추출이 시작된다.
        raise RuntimeError("--reuse-radiomics 가 빈 값이다 — 경로를 주거나 인자를 빼고 돌린다")

    # 경로 문자열로 견주면 하드링크와 bind mount 가 같은 디렉토리를 두 이름으로 보여 그냥 통과한다.
    if args.reuse_radiomics and _same_directory(os.path.dirname(os.path.realpath(args.reuse_radiomics)), output_dir):
        raise RuntimeError(f"재사용할 CSV 가 출력 디렉토리 안에 있다: {output_dir} — --output-dir 로 다른 곳을 준다")

    # 옆 벌의 CSV 를 재사용해 같은 자리에 내면 원본이 사라진다. 출처가 다르면 디렉토리도 갈리지만 --output-dir 로 되돌릴 수 있다.
    clash = _describe_output_clash(output_path, base_dir, args)
    if clash:
        raise RuntimeError(f"{output_path} 에 이미 {clash} 로 뽑은 CSV 가 있다 — --output-dir 로 다른 곳을 준다")
    setup_logging(output_dir)

    try:
        print("--- 특징 추출 시작 ---")
        model_paths, fold_assignment_path = resolve_dl_artifacts(args.embedding_source)
        apply_dataset_dirs(base_dir)

        Config.print_config_summary()
        print(f"  데이터셋: {base_dir}")
        print(f"  DL 가중치: {Config.DL_WEIGHTS_ROOT}/{Config.DL_COMMENT_WRITER}")
        print(f"  DL embedding 출처: {args.embedding_source}")
        print(f"  출력: {output_path}")

        image_counts = count_image_files()
        features_df = extract(args.mode, model_paths, fold_assignment_path,
                              args.embedding_source, args.reuse_radiomics)
        features_df, radiomics_columns, dl_columns = order_columns(features_df)
        validate(features_df, radiomics_columns, dl_columns, image_counts)

        # 쓰다 끊기면 구조는 멀쩡하고 행만 모자란 CSV 가 남아 뒤 단계가 그대로 읽는다.
        temp_path = output_path + '.tmp'
        features_df.to_csv(temp_path, index=False)
        os.replace(temp_path, output_path)
        print(f"\n  저장: {output_path} ({len(features_df)}행 × {len(features_df.columns)}열)")

        # CSV 자체에는 어느 데이터셋·어느 가중치에서 나왔는지가 안 남아, 두 벌을 놓고 뒤에 가릴 방법이 없다.
        provenance_path = os.path.join(output_dir, PROVENANCE_JSON_NAME)
        provenance_temp = provenance_path + '.tmp'
        with open(provenance_temp, 'w', encoding='utf-8') as handle:
            json.dump({'base_dir': os.path.normpath(base_dir),
                       'mode': args.mode,
                       'embedding_source': args.embedding_source,
                       'reuse_radiomics': args.reuse_radiomics,
                       'dl_weights': f'{Config.DL_WEIGHTS_ROOT}/{Config.DL_COMMENT_WRITER}',
                       'features_sha256': file_sha256(output_path)},
                      handle, ensure_ascii=False, indent=2)
        os.replace(provenance_temp, provenance_path)
        print(f"  내력: {provenance_path}")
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
