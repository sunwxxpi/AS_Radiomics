"""end-to-end gated 의 fold 체크포인트 5개로 development 322행의 stage 2 표현을 전부 뽑는다. test 는 열지 않는다.

이 npz 가 stage 2 후보 훑기의 입력이다 — 후보가 수백이라 표현을 매번 다시 뽑으면 GPU 가 훑기마다 다시 든다.
헤드의 마지막 선형층도 같이 담아, stage 2 를 그 가중치 쪽으로 수축시키는 후보가 표현만으로 못 서는 것을 막는다.
"""

import argparse
import json
import os
import sys
import traceback

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from gated_models.end_to_end import EndToEndGatedTrainer
from gated_models.stage2_banks import (STAGE2_BANKS_NPZ_NAME, check_checkpoint_provenance, extract_banks,
                                       load_banks, save_banks)
from trainer.branches import (GATED_STAGE2_INPUTS, PROVENANCE_JSON_NAME, default_features_path, file_sha256,
                              get_branch, load_features, load_fold_assignment, split_by_source)
from utils.logger import close_logging, setup_logging


def parse_args():
    parser = argparse.ArgumentParser(description='end-to-end gated fold 체크포인트별 stage 2 표현 bank 추출')
    parser.add_argument('--fold-checkpoints', required=True,
                        help='fold_{N}_best_model.pth 가 있는 train_gated_end_to_end.py 의 출력 디렉토리')
    parser.add_argument('--features', default=None,
                        help=f'특징 CSV (기본: {default_features_path(Config.CLASSIFICATION_MODE)})')
    parser.add_argument('--fold-assignment', default=None,
                        help='development 의 fold 배정 CSV (기본: DL 가중치 디렉토리의 cls_fold_assignment.csv)')
    parser.add_argument('--mode', default=Config.CLASSIFICATION_MODE,
                        choices=Config.get_available_classification_modes())
    parser.add_argument('--output', default=None,
                        help=f'낼 npz 경로 (기본: 체크포인트 디렉토리 아래 stage2_banks/{STAGE2_BANKS_NPZ_NAME})')
    return parser.parse_args()


def write_provenance(output_path, args, assignment_path):
    """npz 안에는 어느 체크포인트·어느 CSV 로 뽑은 것인지가 안 남아, 행 이름과 차원이 맞는 채로 값만 낡은 bank 를 못 가린다."""
    path = os.path.join(os.path.dirname(os.path.abspath(output_path)), PROVENANCE_JSON_NAME)
    temp_path = path + '.tmp'
    with open(temp_path, 'w', encoding='utf-8') as handle:
        json.dump({'fold_checkpoints': os.path.abspath(args.fold_checkpoints),
                   'mode': args.mode,
                   'features': os.path.abspath(args.features),
                   'features_sha256': file_sha256(args.features),
                   'fold_assignment': os.path.abspath(assignment_path),
                   'fold_assignment_sha256': file_sha256(assignment_path),
                   'sources': list(GATED_STAGE2_INPUTS),
                   'banks_sha256': file_sha256(output_path)},
                  handle, ensure_ascii=False, indent=2)
    os.replace(temp_path, path)
    return path


def run(args, output_path, work_dir):
    print("--- stage 2 표현 bank 추출 시작 ---")
    print(f"  fold 체크포인트: {args.fold_checkpoints}")
    print(f"  출력: {output_path}")

    features_df = load_features(args.features, get_branch('gated'))
    development_df, test_df = split_by_source(features_df)
    assignment_path = args.fold_assignment or Config.get_dl_fold_assignment_path()
    fold_of_case = load_fold_assignment(assignment_path)
    stage1_probabilities = check_checkpoint_provenance(args.fold_checkpoints, args.features, fold_of_case)
    print(f"  development {len(development_df)}행에서 뽑는다 (test {len(test_df)}행은 여기서 버린다)")
    print("  체크포인트 내력 확인: fold 배정과 특징 CSV 가 stage 1 을 학습할 때와 같다")

    trainer = EndToEndGatedTrainer(output_dir=work_dir, encoder_init='dl')
    case_ids, banks, heads = extract_banks(trainer, args.fold_checkpoints, development_df, fold_of_case,
                                           stage1_probabilities)

    temp_path = output_path + '.tmp.npz'
    save_banks(temp_path, case_ids, banks, heads)
    os.replace(temp_path, output_path)
    print(f"\n  내력: {write_provenance(output_path, args, assignment_path)}")

    # 쓴 것을 그대로 다시 읽어 행 수·차원·fold 를 본다. 여기서 안 걸리면 후보 훑기가 끝난 뒤에야 어긋난 것을 안다.
    reloaded, reloaded_heads = load_banks(output_path, case_ids, args.features, assignment_path)
    shapes = {source: reloaded[(1, source)].shape[1] for source in GATED_STAGE2_INPUTS}
    print(f"  저장: {output_path} (fold {sorted(reloaded_heads)} × {len(case_ids)}행 · 표현 {shapes})")


def main():
    args = parse_args()
    args.features = args.features or default_features_path(args.mode)
    if not os.path.exists(args.features):
        raise FileNotFoundError(f"특징 CSV 를 찾을 수 없다: {args.features} — extract_features.py 를 먼저 돌린다")

    output_path = args.output or os.path.join(os.path.abspath(args.fold_checkpoints), 'stage2_banks',
                                              STAGE2_BANKS_NPZ_NAME)
    output_dir = os.path.dirname(os.path.abspath(output_path))
    # 로그가 이 디렉토리의 log.txt 를 잘라 연다. 검증에 걸려 npz 를 안 쓴 추출은 log.txt 만 남아 있고 그것이 실패 원인의 유일한 기록이다.
    if os.path.exists(os.path.join(output_dir, 'log.txt')) and not os.path.exists(output_path):
        raise RuntimeError(f"{output_dir} 에 다른 실행의 log.txt 가 있다 — --output 으로 다른 디렉토리를 준다")
    os.makedirs(output_dir, exist_ok=True)
    setup_logging(output_dir)

    try:
        Config.CLASSIFICATION_MODE = args.mode
        # 학습하지 않는 추출이라 체크포인트를 이 디렉토리에 쓰지 않지만, 트레이너가 출력 자리를 요구한다.
        run(args, output_path, output_dir)
        print("\n--- stage 2 표현 bank 추출 완료 ---")
    except Exception as error:
        print(f"오류 발생: {error}")
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        close_logging()


if __name__ == '__main__':
    main()
