"""Gated fusion 을 인코더까지 열어 학습한다 — 제안 모델이 DL 헤드의 천장 밖으로 나가는 유일한 길.

fold 5개로 조기 종료 epoch 을 정하고 그 중앙값으로 development 전체를 다시 학습해, 그 한 벌로 test 를 추론한다.
낸 CSV 두 개는 `run_branch.py` 가 내는 것과 이름·컬럼이 같아 통계 계층이 그대로 읽는다.
`--smoke-test` 는 몇 케이스짜리 가짜 데이터와 작은 인코더로 한 바퀴 돌려 배선만 본다 — 성적에 뜻이 없다.
"""

import argparse
import datetime
import functools
import math
import os
import sys
import traceback

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from gated_models.end_to_end import (END_TO_END_TRAIN_CONFIG, ENCODER_INITS, EndToEndGatedTrainer,
                                     build_stub_encoder)
from gated_models.gated_trainer import refit_end_epoch
from stats.metrics import CLASS_LABELS, metrics_from_predictions
from trainer.branches import (default_features_path, get_branch, load_features, load_fold_assignment,
                              split_by_source)
from utils.logger import close_logging, setup_logging

MODEL_NAME = 'GatedEndToEnd'
FOLD_EPOCHS_CSV_NAME = 'gated_fold_best_epochs.csv'
GATE_NORMS_CSV_NAME = 'gate_weight_norms.csv'
PREDICTIONS_CSV_NAME = 'test_cases_prediction_results.csv'
SUMMARY_CSV_NAME = 'model_validation_summary.csv'

SMOKE_CASES_PER_CLASS = 5
SMOKE_IMAGE_SHAPE = (8, 12, 12)
# nnUNet plans 의 CT 정규화 clip 구간 안쪽. 밖에서 만들면 정규화 뒤 전 케이스가 같은 상수가 돼 배선 확인이 무의미해진다.
SMOKE_HU_RANGE = (200.0, 1100.0)
SMOKE_RADIOMICS = 6
SMOKE_EMBEDDING_DIM = 8
SMOKE_TRAIN_CONFIG = {**END_TO_END_TRAIN_CONFIG, 'batch_size': 2, 'epochs': 2, 'patience': 2,
                      'num_workers': 0}


def parse_args():
    parser = argparse.ArgumentParser(description='인코더까지 여는 gated fusion 학습')
    parser.add_argument('--features', default=None,
                        help=f'특징 CSV (기본: {default_features_path(Config.CLASSIFICATION_MODE)})')
    parser.add_argument('--mode', default=Config.CLASSIFICATION_MODE,
                        choices=Config.get_available_classification_modes())
    parser.add_argument('--fold-assignment', default=None,
                        help='development 의 fold 배정 CSV (기본: DL 가중치 디렉토리의 cls_fold_assignment.csv)')
    parser.add_argument('--output-dir', default=None,
                        help=f'기본: {Config.BASE_OUTPUT_DIR}/<데이터셋 이름>/gated_end_to_end/<타임스탬프>')
    parser.add_argument('--stage', default='folds', choices=('folds', 'refit', 'all'),
                        help='folds: 5-fold 만, refit: 남긴 best epoch 으로 refit 과 test 추론, all: 둘 다. '
                             'folds 와 refit 을 나눠 돌리려면 두 실행에 같은 --output-dir 을 준다')
    parser.add_argument('--folds', default=None,
                        help='돌릴 fold 번호를 쉼표로. 기본은 전부')
    parser.add_argument('--encoder-init', default='dl', choices=list(ENCODER_INITS),
                        help='dl: DL 팔이 학습한 그 fold 의 인코더, coca: COCA 사전학습 그대로')
    parser.add_argument('--smoke-test', action='store_true',
                        help='가짜 데이터와 작은 인코더로 배선만 확인한다. 성적에 뜻이 없다')
    return parser.parse_args()


def parse_folds(text, stage):
    """`--folds` 를 번호 목록으로. 단계와 안 맞는 조합은 여기서 멈춘다 — fold 하나가 GPU 로 몇 시간이다.

    `refit` 은 fold 를 안 돌고, `all` 은 다섯 fold 의 중앙값으로 종료 epoch 을 정하므로 일부만 받으면 학습을 다 마친 뒤에야 걸린다.
    """
    if text is None:
        return None

    folds = [int(part) for part in text.split(',') if part.strip()]
    if not folds:
        raise ValueError(f"--folds 에서 fold 번호를 못 읽었다: {text}")

    if stage == 'refit':
        raise ValueError("--stage refit 은 fold 를 안 돌므로 --folds 가 뜻이 없다")
    every = list(range(1, Config.DL_NUM_FOLDS + 1))
    if stage == 'all' and sorted(folds) != every:
        raise ValueError(f"--stage all 은 fold {every} 가 다 있어야 refit 까지 간다 — "
                         "나눠 돌리려면 --stage folds 로 돌고 마지막에 --stage refit 을 준다")
    return folds


def write_smoke_fixture(root):
    """가짜 영상과 특징 CSV 한 벌. 클래스마다 같은 수로 만들어 fold 마다 세 클래스가 다 들어가게 한다."""
    import nibabel as nib

    Config.BASE_DIR = root
    Config.IMAGE_TR_DIR = os.path.join(root, 'imagesTr')
    Config.IMAGE_VAL_DIR = os.path.join(root, 'imagesVal')
    Config.DL_IMG_SIZE = SMOKE_IMAGE_SHAPE
    Config.RADIOMICS_FEATURE_COUNT = SMOKE_RADIOMICS
    Config.DL_EMBEDDING_DIM = SMOKE_EMBEDDING_DIM
    Config.DL_NUM_FOLDS = 2

    random = np.random.RandomState(0)
    rows, assignment = [], []
    for source, directory, per_class in (('train', Config.IMAGE_TR_DIR, SMOKE_CASES_PER_CLASS),
                                         ('val', Config.IMAGE_VAL_DIR, 2)):
        os.makedirs(directory, exist_ok=True)
        for label in CLASS_LABELS:
            for index in range(per_class):
                case_id = f'{source}_{label}_{index}'
                volume = (SMOKE_HU_RANGE[0] + random.rand(*SMOKE_IMAGE_SHAPE[::-1])
                          * (SMOKE_HU_RANGE[1] - SMOKE_HU_RANGE[0])).astype(np.float32)
                nib.save(nib.Nifti1Image(volume, np.eye(4)),
                         os.path.join(directory, f'{case_id}_0000.nii.gz'))
                row = {'case_id': case_id, 'severity': label, 'data_source': source}
                row.update({f'original_smoke_{n}': float(random.randn()) for n in range(SMOKE_RADIOMICS)})
                row.update({f'dl_embedding_feature_{n + 1}': float(random.randn())
                            for n in range(SMOKE_EMBEDDING_DIM)})
                rows.append(row)
                if source == 'train':
                    assignment.append({'case_id': case_id, 'fold': index % Config.DL_NUM_FOLDS + 1})

    features_path = os.path.join(root, 'features.csv')
    pd.DataFrame(rows).to_csv(features_path, index=False)
    assignment_path = os.path.join(root, 'cls_fold_assignment.csv')
    pd.DataFrame(assignment).to_csv(assignment_path, index=False)
    return features_path, assignment_path


def run_settings(args, trainer, encoder_init):
    """fold 기록 한 행마다 붙일 실행 설정. 이것이 없으면 다른 설정으로 돌린 fold 위에 refit 이 그냥 얹힌다."""
    return {
        'features': os.path.abspath(args.features),
        'encoder_init': encoder_init,
        'epochs': trainer.train_config['epochs'],
        'batch_size': trainer.train_config['batch_size'],
        'learning_rate': trainer.train_config['learning_rate'],
        'backbone_lr_ratio': trainer.train_config['backbone_lr_ratio'],
        'random_seed': trainer.random_seed,
    }


def merge_fold_rows(path, rows, key):
    """이번에 돌린 fold 만 갈아끼우고 나머지는 남긴다.

    통째로 덮어쓰면 fold 를 나눠 돌릴 때 앞선 fold 의 기록이 사라져 `--stage refit` 이 영영 못 돈다 — fold 하나가 GPU 로 몇 시간이다.
    """
    frame = pd.DataFrame(rows)
    if os.path.exists(path):
        kept = pd.read_csv(path)
        kept = kept[~kept[key].isin(frame[key])]
        frame = pd.concat([kept, frame], ignore_index=True)
    frame = frame.sort_values(key).reset_index(drop=True)
    frame.to_csv(path, index=False)
    return frame


def _same_setting(recorded, value):
    """CSV 를 왕복한 값과 이번 설정이 같은 설정인지. 수는 문자열이 아니라 값으로 본다 — 왕복에서 끝자리가 깎여도 같은 설정이다."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(recorded) == str(value)
    try:
        return math.isclose(float(recorded), float(value), rel_tol=1e-9)
    except (TypeError, ValueError):
        return False


def check_recorded_settings(recorded, settings, path):
    """기록된 fold 가 전부 이번과 같은 설정으로 돌았는지 본다.

    설정이 섞인 기록의 중앙값을 종료 epoch 으로 쓰면 그 refit 이 무엇으로 돈 것인지 사후에 못 가린다.
    """
    absent = [column for column in settings if column not in recorded.columns]
    if absent:
        raise RuntimeError(f"{path} 에 {absent} 가 없다 — 설정을 안 남긴 옛 기록이므로 fold 를 다시 돌린다")

    differing = {column: sorted({str(item) for item in recorded[column] if not _same_setting(item, value)})
                 for column, value in settings.items()}
    differing = {column: values for column, values in differing.items() if values}
    if differing:
        raise RuntimeError(f"{path} 의 fold 가 이번과 다른 설정으로 돌았다: {differing} — --output-dir 을 새로 준다")


def summarize_predictions(y_true, y_proba):
    """요약 CSV 가 쓰는 네 값. 이름은 다른 갈래가 내는 것과 같아야 통계 계층이 한 표로 읽는다."""
    from sklearn.metrics import average_precision_score
    from sklearn.preprocessing import label_binarize

    overall = metrics_from_predictions(y_true, y_proba)['overall']
    binarized = label_binarize(y_true, classes=range(len(CLASS_LABELS)))
    return {
        'Accuracy': overall['accuracy'],
        'F1': overall['macro_f1'],
        'AUC': overall['macro_auroc'],
        'AP': float(average_precision_score(binarized, y_proba, average='macro')),
    }


def save_test_predictions(output_dir, case_ids, y_true, y_proba):
    frame = pd.DataFrame({
        'case_id': case_ids,
        'actual_label': [CLASS_LABELS[index] for index in y_true],
        f'{MODEL_NAME}_predicted': [CLASS_LABELS[index] for index in y_proba.argmax(1)],
    })
    for index, label in enumerate(CLASS_LABELS):
        frame[f'{MODEL_NAME}_{label}_probability'] = y_proba[:, index]
    frame = frame.sort_values('case_id')
    frame.to_csv(os.path.join(output_dir, PREDICTIONS_CSV_NAME), index=False)
    return frame


def run(args, output_dir):
    spec = get_branch('gated')
    features_df = load_features(args.features, spec)
    development_df, test_df = split_by_source(features_df)
    fold_of_case = load_fold_assignment(args.fold_assignment)
    folds = parse_folds(args.folds, args.stage)
    print(f"  development {len(development_df)}행 · test {len(test_df)}행")

    # 가짜 인코더에는 DL 팔의 가중치를 실을 수 없다.
    encoder_init = 'coca' if args.smoke_test else args.encoder_init
    print(f"  인코더 초기화: {encoder_init}")
    trainer = EndToEndGatedTrainer(
        output_dir=output_dir,
        train_config=SMOKE_TRAIN_CONFIG if args.smoke_test else None,
        encoder_factory=functools.partial(build_stub_encoder, Config.DL_EMBEDDING_DIM) if args.smoke_test else None,
        encoder_init=encoder_init
    )

    moved = trainer.check_wiring(trainer.prepare_data(development_df))
    print(f"  배선 확인: 입력을 흔들었을 때 로짓이 움직인 폭 {  {name: round(value, 4) for name, value in moved.items()} }")

    settings = run_settings(args, trainer, encoder_init)
    fold_epochs_path = os.path.join(output_dir, FOLD_EPOCHS_CSV_NAME)
    gate_norms_path = os.path.join(output_dir, GATE_NORMS_CSV_NAME)

    if args.stage in ('folds', 'all'):
        print("\n--- stage 1: fold 학습 ---")
        fold_results = trainer.train_with_cv(development_df, fold_of_case, folds)
        gate_rows = [{'model': f"fold {result['fold']}", **result.pop('gate')} for result in fold_results]
        merge_fold_rows(fold_epochs_path, [{**result, **settings} for result in fold_results], 'fold')
        merge_fold_rows(gate_norms_path, gate_rows, 'model')
        print(f"  fold 별 best epoch: {[result['best_epoch'] for result in fold_results]}")

    if args.stage in ('refit', 'all'):
        if not os.path.exists(fold_epochs_path):
            raise FileNotFoundError(f"fold 별 best epoch 을 찾을 수 없다: {fold_epochs_path} — --stage folds 를 먼저 돌린다. "
                                    f"이미 돌렸다면 그 실행의 출력 디렉토리를 --output-dir 로 준다 — "
                                    f"기본값은 실행마다 새 타임스탬프 자리라 앞 실행의 기록이 안 보인다")
        recorded = pd.read_csv(fold_epochs_path)
        # fold 하나만 돌린 실행의 기록으로 refit 하면 그 fold 의 epoch 이 중앙값 자리를 차지한다.
        if sorted(recorded['fold']) != sorted(range(1, Config.DL_NUM_FOLDS + 1)):
            raise RuntimeError(f"{fold_epochs_path} 에 fold {sorted(recorded['fold'])} 만 있다 — "
                               f"{Config.DL_NUM_FOLDS} 개가 다 있어야 종료 epoch 을 정할 수 있다")
        check_recorded_settings(recorded, settings, fold_epochs_path)

        end_epoch = refit_end_epoch(list(recorded['best_epoch']))
        print(f"\n--- stage 2: development {len(development_df)}행 refit (종료 epoch {end_epoch}) ---")
        model_path, gate = trainer.refit(development_df, end_epoch)
        merge_fold_rows(gate_norms_path, [{'model': 'refit', **gate}], 'model')
        print(f"  refit 완료: {model_path}")

        print(f"\n--- test {len(test_df)}행 추론 ---")
        case_ids, y_true, y_proba = trainer.predict(test_df, model_path)
        save_test_predictions(output_dir, case_ids, y_true, y_proba)

        summary = pd.DataFrame({MODEL_NAME: summarize_predictions(y_true, y_proba)}).T
        summary.index.name = 'Model'
        summary.to_csv(os.path.join(output_dir, SUMMARY_CSV_NAME))
        print(summary.to_string())

    if os.path.exists(gate_norms_path):
        print("\n--- gate 가 두 입력에 건 가중치 (입력 차원당 평균 |W|) ---")
        print(pd.read_csv(gate_norms_path).to_string(index=False))
        print("  두 입력이 다 정규화돼 들어오므로 두 열을 그대로 견준다. 한쪽이 훨씬 작으면 그 모달이 사실상 안 쓰인다.")


def main():
    args = parse_args()

    smoke_root = None
    if args.smoke_test:
        smoke_root = os.path.join(args.output_dir or os.path.join(Config.BASE_OUTPUT_DIR, 'smoke_test'), 'fixture')
        os.makedirs(smoke_root, exist_ok=True)
        args.features, args.fold_assignment = write_smoke_fixture(smoke_root)

    args.features = args.features or default_features_path(args.mode)
    if not os.path.exists(args.features):
        raise FileNotFoundError(f"특징 CSV 를 찾을 수 없다: {args.features} — extract_features.py 를 먼저 돌린다")

    dataset_name = os.path.basename(os.path.dirname(os.path.abspath(args.features)))
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = args.output_dir or os.path.join(Config.BASE_OUTPUT_DIR, dataset_name,
                                                 'gated_end_to_end', timestamp)
    # fold 를 나눠 돌리려면 출력 디렉토리를 같이 써야 하는데, setup_logging 은 그 자리의 log.txt 를 잘라 연다.
    log_dir = os.path.join(output_dir, 'logs', f'{args.stage}_{timestamp}')
    os.makedirs(log_dir, exist_ok=True)
    setup_logging(log_dir)

    try:
        print("--- end-to-end gated fusion 시작 ---")
        Config.CLASSIFICATION_MODE = args.mode
        if args.smoke_test:
            print(f"  배선 확인용 실행이다 — 가짜 데이터 {smoke_root}, 작은 인코더, 성적에 뜻이 없다")
        print(f"  단계: {args.stage}")
        print(f"  출력: {output_dir}")
        run(args, output_dir)
        print("\n--- end-to-end gated fusion 완료 ---")
    except Exception as error:
        print(f"오류 발생: {error}")
        # 이 log.txt 가 실행의 유일한 내력이라 스택이 빠지면 원인이 남지 않는다.
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        close_logging()


if __name__ == '__main__':
    main()
