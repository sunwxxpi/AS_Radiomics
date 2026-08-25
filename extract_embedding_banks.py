"""fold 모델 5개로 development 322행을 전부 뽑아 bank 한 벌씩 낸다. test 는 열지 않는다.

이 npz 가 test 조건 흉내의 입력이다 — `evaluate_development.py --embedding-banks` 가 이것을 받아 그 조건의 성적을 낸다.
fold k 모델은 fold k 를 학습에서 뺐으므로, bank k 안에서 fold k 행은 못 본 것이고 나머지는 외운 것이다.
"""

import argparse
import json
import os
import sys
import traceback

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from trainer.branches import (PROVENANCE_JSON_NAME, default_features_path, file_sha256, get_branch,
                              load_features, read_provenance)
from trainer.embedding_banks import BANKS_NPZ_NAME, extract_banks, load_banks, save_banks
from utils.logger import close_logging, setup_logging


def parse_args():
    parser = argparse.ArgumentParser(description='fold 모델별 development embedding bank 추출')
    parser.add_argument('--features', default=None,
                        help=f'케이스와 행 순서를 정하는 특징 CSV (기본: {default_features_path(Config.CLASSIFICATION_MODE)})')
    parser.add_argument('--mode', default=Config.CLASSIFICATION_MODE,
                        choices=Config.get_available_classification_modes())
    parser.add_argument('--base-dir', default=Config.BASE_DIR,
                        help='영상을 읽을 데이터셋 디렉토리. 특징 CSV 를 뽑은 그 데이터셋이어야 한다')
    parser.add_argument('--output', default=None,
                        help=f'낼 npz 경로 (기본: 특징 CSV 디렉토리 아래 embedding_banks/{BANKS_NPZ_NAME})')
    return parser.parse_args()


def resolve_model_paths():
    model_paths = Config.get_dl_model_paths()
    missing = [f"fold {fold}: {path}" for fold, path in sorted(model_paths.items()) if not os.path.exists(path)]
    if missing:
        raise RuntimeError("fold 가중치를 찾을 수 없다:\n  - " + "\n  - ".join(missing))
    return model_paths


def check_dataset_matches(features_path, base_dir):
    """특징 CSV 를 뽑은 데이터셋과 영상을 읽을 데이터셋이 같은지 본다.

    두 팔의 development 케이스가 부분집합 관계라 어긋나도 '영상이 없다' 가드에 안 걸린다 — 다른 팔의 영상으로 뽑은 bank 는 사후에 못 가린다.
    내력이 없는 CSV 는 대조할 것이 없어 경고만 남긴다.
    """
    try:
        provenance = read_provenance(features_path)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"    내력을 읽을 수 없어 데이터셋을 대조하지 못한다 — {error}")
        return
    if provenance is None or not provenance.get('base_dir'):
        print("    내력이 없어 어느 데이터셋에서 뽑은 CSV 인지 대조하지 못한다")
        return

    recorded = provenance['base_dir']
    if os.path.realpath(recorded) != os.path.realpath(base_dir):
        raise RuntimeError(f"특징 CSV 는 {recorded} 에서 뽑았는데 영상은 {base_dir} 에서 읽으려 한다 "
                           "— --base-dir 로 같은 데이터셋을 준다")


def run(args, output_path):
    features_df = load_features(args.features, get_branch('radiomics'))
    check_dataset_matches(args.features, args.base_dir)
    development_df = features_df[features_df['data_source'] == 'train'].reset_index(drop=True)
    if development_df.empty:
        raise ValueError(f"{args.features} 에 development 행이 없다")

    image_dir = os.path.join(args.base_dir, 'imagesTr')
    case_ids = list(development_df['case_id'])
    image_paths = [os.path.join(image_dir, f'{case_id}_0000.nii.gz') for case_id in case_ids]
    print(f"  development {len(case_ids)}행 (test 행은 여기서 버린다)")
    print(f"  영상: {image_dir}")
    print(f"  출력: {output_path}")

    banks = extract_banks(case_ids, image_paths, resolve_model_paths())

    temp_path = output_path + '.tmp.npz'
    save_banks(temp_path, case_ids, banks)
    os.replace(temp_path, output_path)

    # npz 안에는 어느 CSV·어느 가중치로 뽑은 것인지가 안 남아, 행 이름과 차원이 맞는 채로 값만 낡은 bank 를 못 가린다.
    provenance_path = os.path.join(os.path.dirname(os.path.abspath(output_path)), PROVENANCE_JSON_NAME)
    provenance_temp = provenance_path + '.tmp'
    with open(provenance_temp, 'w', encoding='utf-8') as handle:
        json.dump({'base_dir': os.path.normpath(args.base_dir),
                   'mode': args.mode,
                   'features': os.path.abspath(args.features),
                   'features_sha256': file_sha256(args.features),
                   'dl_weights': f'{Config.DL_WEIGHTS_ROOT}/{Config.DL_COMMENT_WRITER}',
                   'banks_sha256': file_sha256(output_path)},
                  handle, ensure_ascii=False, indent=2)
    os.replace(provenance_temp, provenance_path)
    print(f"  내력: {provenance_path}")

    # 쓴 것을 그대로 다시 읽어 행 수·차원·fold 를 본다. 여기서 안 걸리면 흉내 성적이 나온 뒤에야 어긋난 것을 안다.
    reloaded = load_banks(output_path, case_ids, args.features)
    print(f"\n  저장: {output_path} (fold {sorted(reloaded)} × {len(case_ids)}행 × {reloaded[1].shape[1]}차원)")


def main():
    args = parse_args()
    args.features = args.features or default_features_path(args.mode)
    if not os.path.exists(args.features):
        raise FileNotFoundError(f"특징 CSV 를 찾을 수 없다: {args.features} — extract_features.py 를 먼저 돌린다")

    output_path = args.output or os.path.join(os.path.dirname(os.path.abspath(args.features)),
                                              'embedding_banks', BANKS_NPZ_NAME)
    output_dir = os.path.dirname(os.path.abspath(output_path))
    # 로그가 이 디렉토리의 log.txt 를 잘라 연다. 남의 log.txt 가 있으면 그것이 그 실행의 유일한 내력이라 덮으면 안 된다
    # — 검증에 걸려 CSV 를 안 쓴 추출 디렉토리는 log.txt 만 남아 있고, 그 로그가 실패 원인의 유일한 기록이다.
    if os.path.exists(os.path.join(output_dir, 'log.txt')) and not os.path.exists(output_path):
        raise RuntimeError(f"{output_dir} 에 다른 실행의 log.txt 가 있다 — --output 으로 다른 디렉토리를 준다")
    os.makedirs(output_dir, exist_ok=True)
    setup_logging(output_dir)

    try:
        print("--- embedding bank 추출 시작 ---")
        Config.CLASSIFICATION_MODE = args.mode
        print(f"  DL 가중치: {Config.DL_WEIGHTS_ROOT}/{Config.DL_COMMENT_WRITER}")
        run(args, output_path)
        print("\n--- embedding bank 추출 완료 ---")
    except Exception as error:
        print(f"오류 발생: {error}")
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        close_logging()


if __name__ == '__main__':
    main()
