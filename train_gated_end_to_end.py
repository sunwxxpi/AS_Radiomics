"""모달별 gate 로 영상과 radiomics 를 섞는 gated fusion 을 인코더까지 열어 학습한다.

fold 5개로 조기 종료 epoch 을 정하고 그 중앙값으로 development 전체를 다시 학습한다.
test 는 `--stage test` 만 그 refit 한 벌로 연다. 학습 단계에 묶이면 설정을 고르기 전에 후보마다 test 가 열린다.
test 추론이 낸 CSV 두 개는 `run_branch.py` 가 내는 것과 이름·컬럼이 같아 통계 계층이 그대로 읽는다.
`--test-features` 는 같은 refit 망과 스케일러를 다른 팔(GT 마스크 팔)의 test 행에 건다. 팔마다 망을 따로 학습하면 두 팔의 짝비교가 깨진다.
`--smoke-test` 는 몇 케이스짜리 가짜 데이터와 작은 인코더로 한 바퀴 돌려 배선만 본다 — 성적에 뜻이 없다.
"""

import argparse
import contextlib
import datetime
import fcntl
import functools
import math
import os
import sys
import traceback

import numpy as np
import pandas as pd
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from gated_models.end_to_end import (AUXILIARY_HEADS, AUXILIARY_VALUE_COLUMNS, DEVELOPMENT_GATE_OUTPUTS_CSV_NAME,
                                     DEVELOPMENT_PROBS_CSV_NAME, END_TO_END_MODEL_CONFIG, END_TO_END_RANDOM_SEED,
                                     END_TO_END_TRAIN_CONFIG, ENCODER_INITS, FOLD_EPOCHS_CSV_NAME, GATE_MEAN_COLUMN,
                                     MODEL_NAME, PROBABILITY_COLUMNS, EPOCH_LOSS_AGGREGATION, REFIT_CHECKPOINT_NAME,
                                     FUSIONS, TEST_GATE_OUTPUTS_CSV_NAME, EndToEndGatedTrainer, build_stub_encoder)
from gated_models.modal_gate import GATES
from DL_Classification.dl_cls_rules import refit_end_epoch
from stats.metrics import CLASS_LABELS, metrics_from_predictions
from trainer.branches import (default_features_path, file_sha256, get_branch, load_features,
                              load_fold_assignment, split_by_source)
from trainer.development_cv import check_split_agreement, fold_metric_rows, summarize
from utils.logger import close_logging, setup_logging

GATE_DIAGNOSTICS_CSV_NAME = 'gate_diagnostics.csv'
FOLD_METRICS_CSV_NAME = 'fold_metrics.csv'
PREDICTIONS_CSV_NAME = 'test_cases_prediction_results.csv'
SUMMARY_CSV_NAME = 'model_validation_summary.csv'
TEST_SOURCE_CSV_NAME = 'test_source.csv'
RECORDS_LOCK_NAME = 'records.lock'
STAGES = ('folds', 'refit', 'test', 'all')

SMOKE_CASES_PER_CLASS = 5
SMOKE_IMAGE_SHAPE = (8, 12, 12)
# nnUNet plans 의 CT 정규화 clip 구간 안쪽. 밖에서 만들면 정규화 뒤 전 케이스가 같은 상수가 돼 배선 확인이 무의미해진다.
SMOKE_HU_RANGE = (200.0, 1100.0)
SMOKE_RADIOMICS = 6
SMOKE_EMBEDDING_DIM = 8
SMOKE_TRAIN_CONFIG = {**END_TO_END_TRAIN_CONFIG, 'batch_size': 2, 'epochs': 2, 'patience': 2, 'warmup_epochs': 0,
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
    parser.add_argument('--stage', default='folds', choices=STAGES,
                        help='folds: 5-fold 만, refit: 남긴 best epoch 으로 development 전체 refit, '
                             'test: 그 refit 가중치로 test 추론, all: folds 와 refit. '
                             '단계를 나눠 돌리려면 모든 실행에 같은 --output-dir 을 준다')
    parser.add_argument('--folds', default=None,
                        help='돌릴 fold 번호를 쉼표로. 기본은 전부')
    parser.add_argument('--encoder-init', default='coca', choices=list(ENCODER_INITS),
                        help='coca: COCA 사전학습 그대로, dl: DL 팔이 학습한 그 fold 의 인코더')
    parser.add_argument('--smoke-test', action='store_true',
                        help='가짜 데이터와 작은 인코더로 배선만 확인한다. 성적에 뜻이 없다')
    arm = parser.add_argument_group('다른 팔의 test', '--stage test 에서만 쓰고 셋을 같이 준다. 망과 스케일러는 --features 의 것 그대로다')
    arm.add_argument('--test-features', default=None, help='test 행을 읽을 특징 CSV')
    arm.add_argument('--test-base-dir', default=None, help='그 팔의 영상이 있는 데이터셋 디렉토리 (imagesVal 을 읽는다)')
    arm.add_argument('--test-output-dir', default=None, help='그 팔의 test 출력을 쓸 디렉토리')
    sweep = parser.add_argument_group('stage 1 설정', 'development 5-fold 로만 견주는 축. 안 주면 기본값이다')
    sweep.add_argument('--seed', type=int, default=END_TO_END_RANDOM_SEED)
    sweep.add_argument('--learning-rate', type=float, default=None)
    sweep.add_argument('--backbone-lr-ratio', type=float, default=None)
    sweep.add_argument('--weight-decay', type=float, default=None)
    sweep.add_argument('--dropout', type=float, default=None)
    sweep.add_argument('--gate', default=None, choices=list(GATES),
                       help='learned: 학습하는 gate, fixed: gate 를 0.5 로 고정한 대조, frozen: gate 층을 초기값에 얼린 대조')
    sweep.add_argument('--modality-dropout', type=float, default=None,
                       help='학습 샘플마다 한 모달의 입력을 지울 확률')
    sweep.add_argument('--aux-weight', type=float, default=None, help='모달별 보조 헤드 손실의 가중 λ')
    sweep.add_argument('--fusion', default=None, choices=list(FUSIONS),
                       help='mlp: 투영 둘을 gate 로 섞어 MLP 헤드에, sparse_experts: 두 전문가의 로짓을 환자별 gate 로 섞는다')
    sweep.add_argument('--l1-strength', type=float, default=None,
                       help='sparse_experts 의 radiomics 전문가에 거는 group lasso 세기. 한 step 의 문턱이 학습률 × 이 값이다')
    sweep.add_argument('--epochs', type=int, default=None)
    sweep.add_argument('--patience', type=int, default=None)
    args = parser.parse_args()

    other_arm = (args.test_features, args.test_base_dir, args.test_output_dir)
    if any(other_arm) and not (all(other_arm) and args.stage == 'test'):
        parser.error('--test-features · --test-base-dir · --test-output-dir 은 --stage test 에서 셋을 같이 준다')
    return args


def config_overrides(args):
    """CLI 로 준 stage 1 설정만 모아 기본 설정 위에 덮는다."""
    train = {key: getattr(args, key) for key in ('learning_rate', 'backbone_lr_ratio', 'weight_decay',
                                                 'epochs', 'patience')
             if getattr(args, key) is not None}
    model = {key: getattr(args, key) for key in ('dropout', 'gate', 'modality_dropout', 'aux_weight', 'fusion',
                                                 'l1_strength')
             if getattr(args, key) is not None}
    return train, model


def parse_folds(text, stage):
    """`--folds` 를 번호 목록으로. 단계와 안 맞는 조합은 여기서 멈춘다 — fold 하나가 GPU 로 몇 시간이다.

    `refit` · `test` 는 fold 를 안 돌고, `all` 은 다섯 fold 의 중앙값으로 종료 epoch 을 정하므로 일부만 받으면 학습을 다 마친 뒤에야 걸린다.
    """
    if text is None:
        return None

    folds = [int(part) for part in text.split(',') if part.strip()]
    if not folds:
        raise ValueError(f"--folds 에서 fold 번호를 못 읽었다: {text}")

    if stage in ('refit', 'test'):
        raise ValueError(f"--stage {stage} 은 fold 를 안 돌므로 --folds 가 뜻이 없다")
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
    assignment_path = args.fold_assignment or Config.get_dl_fold_assignment_path()
    settings = {
        'features': os.path.abspath(args.features),
        # 같은 경로가 다른 값으로 덮이므로 경로로는 같은 CSV 인지 못 가린다.
        'features_sha256': file_sha256(args.features),
        # 배정이 갈리면 fold 번호가 다른 행을 가리켜 중앙값도 refit 도 다른 분할 위의 것이 된다.
        # DL 팔을 다시 5-fold 로 돌리면 같은 자리에 새 배정을 그냥 덮으므로 여기서도 경로만으로는 못 가린다.
        'fold_assignment': os.path.abspath(assignment_path),
        'fold_assignment_sha256': file_sha256(assignment_path),
        'encoder_init': encoder_init,
        'epochs': trainer.train_config['epochs'],
        'batch_size': trainer.train_config['batch_size'],
        'learning_rate': trainer.train_config['learning_rate'],
        'backbone_lr_ratio': trainer.train_config['backbone_lr_ratio'],
        'weight_decay': trainer.train_config['weight_decay'],
        'patience': trainer.train_config['patience'],
        'warmup_epochs': trainer.train_config['warmup_epochs'],
        'dropout': trainer.model_config['dropout'],
        'fusion_dim': trainer.model_config['fusion_dim'],
        'gate': trainer.model_config['gate'],
        'modality_dropout': trainer.model_config['modality_dropout'],
        'aux_weight': trainer.model_config['aux_weight'],
        'random_seed': trainer.random_seed,
        'epoch_loss_aggregation': EPOCH_LOSS_AGGREGATION,
    }
    # mlp 융합의 기록에는 이 둘을 안 남긴다 — 넣으면 이 열이 없는 기존 fold 기록 위에서 refit · test 가 멈춘다.
    if trainer.model_config.get('fusion', 'mlp') != 'mlp':
        settings.update(fusion=trainer.model_config['fusion'], l1_strength=trainer.model_config['l1_strength'])
    return settings


@contextlib.contextmanager
def record_lock(output_dir):
    """이 자리의 기록 CSV 를 읽고 다시 쓰는 동안 잡는다. fold 를 나눠 맡은 프로세스끼리 안 잠그면 늦게 쓴 쪽이 먼저 쓴 fold 를 지운다."""
    with open(os.path.join(output_dir, RECORDS_LOCK_NAME), 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def complete_fold_records(path, settings):
    """refit 종료 epoch 을 정하는 fold 기록. 다섯 fold 가 다 있고 이번과 같은 설정으로 돈 것이어야 한다."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"fold 별 best epoch 을 찾을 수 없다: {path} — --stage folds 를 먼저 돌린다. "
                                f"이미 돌렸다면 그 실행의 출력 디렉토리를 --output-dir 로 준다 — "
                                f"기본값은 실행마다 새 타임스탬프 자리라 앞 실행의 기록이 안 보인다")
    recorded = pd.read_csv(path)
    # fold 하나만 돌린 실행의 기록으로 refit 하면 그 fold 의 epoch 이 중앙값 자리를 차지한다.
    if sorted(recorded['fold']) != sorted(range(1, Config.DL_NUM_FOLDS + 1)):
        raise RuntimeError(f"{path} 에 fold {sorted(recorded['fold'])} 만 있다 — "
                           f"{Config.DL_NUM_FOLDS} 개가 다 있어야 종료 epoch 을 정할 수 있다")
    check_recorded_settings(recorded, settings, path)
    return recorded


def check_refit_checkpoint(path, end_epoch):
    """test 를 여는 가중치가 지금 fold 기록이 정하는 refit 의 것인지 본다. fold 를 다시 돌린 뒤 refit 을 빠뜨리면 옛 refit 이 test 를 연다."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"refit 가중치가 없다: {path} — --stage refit 을 먼저 돌린다")
    epoch = torch.load(path, map_location='cpu', weights_only=False)['epoch']
    if epoch != end_epoch:
        raise RuntimeError(f"{path} 는 {epoch} epoch 까지 학습한 refit 인데 fold 기록이 정하는 종료 epoch 은 "
                           f"{end_epoch} 다 — --stage refit 을 다시 돌린다")


def merge_fold_rows(path, rows, key, check=None):
    """이번에 돌린 fold 만 갈아끼우고 나머지는 남긴다.

    통째로 덮어쓰면 fold 를 나눠 돌릴 때 앞선 fold 의 기록이 사라져 `--stage refit` 이 영영 못 돈다 — fold 하나가 GPU 로 몇 시간이다.
    `check` 는 합친 표를 파일에 쓰기 전에 받는다. 쓴 뒤에 보면 못 쓸 파일이 이미 자리에 남아, 그 다음 단계가 그것을 읽고 그냥 돈다.
    """
    frame = pd.DataFrame(rows)
    if os.path.exists(path):
        kept = pd.read_csv(path)
        kept = kept[~kept[key].isin(frame[key])]
        frame = pd.concat([kept, frame], ignore_index=True)
    # 안정 정렬이라야 부르는 쪽이 fold 안에서 맞춰 둔 행 순서가 남는다.
    frame = frame.sort_values(key, kind='stable').reset_index(drop=True)
    if check is not None:
        check(frame)
    frame.to_csv(path, index=False)
    return frame


def check_existing_records(output_dir, fold_of_case, folds, settings):
    """이 자리에 이미 있는 기록이 이번 실행에 이어 붙을 수 있는 것인지 학습 전에 본다.

    fold 를 나눠 돌리라고 앞선 기록을 남기는 자리라, 그것이 다른 진입점의 것이거나 다른 분할·다른 설정으로 돈 것이어도
    합쳐 놓으면 파일은 멀쩡해 보인다. fold 하나가 GPU 로 몇 시간이라 다 돌린 뒤에 걸리면 늦다.
    """
    kept_folds = [] if folds is None else sorted(set(fold_of_case.values()) - set(folds))

    probabilities_path = os.path.join(output_dir, DEVELOPMENT_PROBS_CSV_NAME)
    if os.path.exists(probabilities_path):
        frame = pd.read_csv(probabilities_path)
        if list(frame.columns) != list(PROBABILITY_COLUMNS):
            raise RuntimeError(f"{probabilities_path} 는 이 학습이 낸 파일이 아니다 (컬럼 {list(frame.columns)[:4]}…) — "
                               f"--output-dir 을 새로 준다")
        check_split_agreement(frame[frame['fold'].isin(kept_folds)], fold_of_case, probabilities_path)

    metrics_path = os.path.join(output_dir, FOLD_METRICS_CSV_NAME)
    if os.path.exists(metrics_path):
        alien = sorted(set(pd.read_csv(metrics_path)['model']) - {MODEL_NAME})
        if alien:
            raise RuntimeError(f"{metrics_path} 에 다른 갈래의 기록이 있다: {alien} — --output-dir 을 새로 준다")

    epochs_path = os.path.join(output_dir, FOLD_EPOCHS_CSV_NAME)
    if os.path.exists(epochs_path) and kept_folds:
        recorded = pd.read_csv(epochs_path)
        check_recorded_settings(recorded[recorded['fold'].isin(kept_folds)], settings, epochs_path)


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


def probability_rows(predictions):
    """held-out 확률을 케이스 한 행으로. 컬럼 규약은 development 계측기가 내는 것과 같아 갈래끼리 그대로 견줄 수 있다."""
    rows = []
    for prediction in predictions:
        for index in np.argsort(prediction.case_ids):
            rows.append(dict(zip(PROBABILITY_COLUMNS,
                                 (prediction.case_ids[index], prediction.fold,
                                  CLASS_LABELS[prediction.y_true[index]], *prediction.y_proba[index]))))
    return rows


def gate_output_columns(outputs):
    """망이 케이스마다 낸 영상 몫과 보조 헤드 확률을 열 이름으로 묶는다."""
    columns = {GATE_MEAN_COLUMN: outputs['gate_mean']}
    for head in AUXILIARY_HEADS:
        columns.update({column: outputs[head][:, index] for index, column in enumerate(AUXILIARY_VALUE_COLUMNS[head])})
    return columns


def gate_output_rows(fold_results):
    """fold held-out 케이스의 gate 출력을 케이스 한 행으로. 행 순서는 `probability_rows` 와 같다."""
    frames = []
    for result in fold_results:
        prediction = result['prediction']
        frame = pd.DataFrame({'case_id': prediction.case_ids, 'fold': prediction.fold,
                              'true_label': [CLASS_LABELS[index] for index in prediction.y_true],
                              **gate_output_columns(result['outputs'])})
        frames.append(frame.sort_values('case_id'))
    return pd.concat(frames, ignore_index=True).to_dict('records')


def paired_test_rows(path, spec, test_df):
    """다른 팔의 특징 CSV 에서 test 행을 `test_df` 의 순서로 읽는다. 케이스나 라벨이 다르면 두 팔을 짝지을 수 없다."""
    other = load_features(path, spec)
    other = other[other['data_source'] == 'val']
    if sorted(other['case_id']) != sorted(test_df['case_id']):
        raise RuntimeError(f"{path} 의 test 케이스가 다르다: 이 팔 {len(test_df)}건 · 그 팔 {len(other)}건")
    other = other.set_index('case_id').loc[list(test_df['case_id'])].reset_index()
    if other['severity'].tolist() != test_df['severity'].tolist():
        raise RuntimeError(f"{path} 의 test 라벨이 다르다")
    return other


def save_test_predictions(output_dir, case_ids, y_true, y_proba, model_name=MODEL_NAME):
    frame = pd.DataFrame({
        'case_id': case_ids,
        'actual_label': [CLASS_LABELS[index] for index in y_true],
        f'{model_name}_predicted': [CLASS_LABELS[index] for index in y_proba.argmax(1)],
    })
    for index, label in enumerate(CLASS_LABELS):
        frame[f'{model_name}_{label}_probability'] = y_proba[:, index]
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
    train_overrides, model_overrides = config_overrides(args)
    trainer = EndToEndGatedTrainer(
        output_dir=output_dir,
        train_config={**(SMOKE_TRAIN_CONFIG if args.smoke_test else END_TO_END_TRAIN_CONFIG), **train_overrides},
        model_config={**END_TO_END_MODEL_CONFIG, **model_overrides},
        encoder_factory=functools.partial(build_stub_encoder, Config.DL_EMBEDDING_DIM) if args.smoke_test else None,
        encoder_init=encoder_init,
        random_seed=args.seed
    )
    if train_overrides or model_overrides or args.seed != END_TO_END_RANDOM_SEED:
        print(f"  stage 1 설정 덮어씀: { {**train_overrides, **model_overrides, 'seed': args.seed} }")

    moved = trainer.check_wiring(trainer.prepare_data(development_df))
    print(f"  배선 확인: 입력을 흔들었을 때 로짓이 움직인 폭 {  {name: round(value, 4) for name, value in moved.items()} }")

    settings = run_settings(args, trainer, encoder_init)
    fold_epochs_path = os.path.join(output_dir, FOLD_EPOCHS_CSV_NAME)
    gate_path = os.path.join(output_dir, GATE_DIAGNOSTICS_CSV_NAME)

    if args.stage in ('folds', 'all'):
        with record_lock(output_dir):
            check_existing_records(output_dir, fold_of_case, folds, settings)
        print("\n--- stage 1: fold 학습 ---")
        fold_results = trainer.train_with_cv(development_df, fold_of_case, folds)
        gate_rows = [{'model': f"fold {result['fold']}", **result.pop('gate')} for result in fold_results]
        gate_outputs = gate_output_rows(fold_results)
        predictions = [result.pop('prediction') for result in fold_results]
        for result in fold_results:
            del result['outputs']

        probabilities_path = os.path.join(output_dir, DEVELOPMENT_PROBS_CSV_NAME)
        with record_lock(output_dir):
            merge_fold_rows(probabilities_path, probability_rows(predictions), 'fold',
                            check=lambda frame: check_split_agreement(frame, fold_of_case, probabilities_path))
            metrics = merge_fold_rows(os.path.join(output_dir, FOLD_METRICS_CSV_NAME),
                                      fold_metric_rows(MODEL_NAME, predictions), 'fold')
            merge_fold_rows(os.path.join(output_dir, DEVELOPMENT_GATE_OUTPUTS_CSV_NAME), gate_outputs, 'fold')
            merge_fold_rows(gate_path, gate_rows, 'model')
            # refit 을 여는 파일이라 나머지가 다 선 뒤에 쓴다 — 앞에서 멈춘 실행의 기록으로 refit 이 돌면 안 된다.
            merge_fold_rows(fold_epochs_path, [{**result, **settings} for result in fold_results], 'fold')
        print(f"  fold 별 best epoch: {[result['best_epoch'] for result in fold_results]}")

        print("\n--- held-out fold 성적 (mean ± sd) ---")
        print(metrics.to_string(index=False))
        print(summarize(metrics.to_dict('records')).to_string(index=False))
        print("  조기 종료가 그 fold 를 검증으로 쓴 것까지 DL 팔과 같은 조건이다.")
        if encoder_init == 'dl':
            print("  다만 그 fold 의 held-out 라벨이 인코더 초기 가중치와 종료 epoch 을 양쪽 다 골랐다 — "
                  "계측기의 여섯 갈래보다 이만큼 낙관적이다.")

    if args.stage in ('refit', 'test', 'all'):
        end_epoch = refit_end_epoch(list(complete_fold_records(fold_epochs_path, settings)['best_epoch']))

    if args.stage in ('refit', 'all'):
        print(f"\n--- stage 2: development {len(development_df)}행 refit (종료 epoch {end_epoch}) ---")
        model_path, gate = trainer.refit(development_df, end_epoch)
        with record_lock(output_dir):
            merge_fold_rows(gate_path, [{'model': 'refit', **gate}], 'model')
        print(f"  refit 완료: {model_path}")

    if args.stage == 'test':
        model_path = os.path.join(output_dir, REFIT_CHECKPOINT_NAME)
        check_refit_checkpoint(model_path, end_epoch)
        trainer.fit_refit_scaler(development_df)
        test_dir = output_dir
        if args.test_features:
            test_df = paired_test_rows(args.test_features, spec, test_df)
            test_dir = args.test_output_dir
            os.makedirs(test_dir, exist_ok=True)
            pd.DataFrame([{'features': os.path.abspath(args.test_features),
                           'features_sha256': file_sha256(args.test_features),
                           'base_dir': os.path.abspath(args.test_base_dir),
                           'stage1_dir': os.path.abspath(output_dir)}]).to_csv(
                os.path.join(test_dir, TEST_SOURCE_CSV_NAME), index=False)
            print(f"  다른 팔의 test 행: {args.test_features} · 영상 {args.test_base_dir} · 출력 {test_dir}")
        print(f"\n--- test {len(test_df)}행 추론 (refit 종료 epoch {end_epoch}) ---")
        case_ids, y_true, outputs = trainer.predict(test_df, model_path, base_dir=args.test_base_dir)
        y_proba = outputs['proba']
        save_test_predictions(test_dir, case_ids, y_true, y_proba)
        pd.DataFrame({'case_id': case_ids, **gate_output_columns(outputs)}).sort_values('case_id').to_csv(
            os.path.join(test_dir, TEST_GATE_OUTPUTS_CSV_NAME), index=False)

        summary = pd.DataFrame({MODEL_NAME: summarize_predictions(y_true, y_proba)}).T
        summary.index.name = 'Model'
        summary.to_csv(os.path.join(test_dir, SUMMARY_CSV_NAME))
        print(summary.to_string())

    if os.path.exists(gate_path):
        print("\n--- gate 진단 (층의 상대 변화 ‖W − W₀‖/‖W₀‖, held-out 영상 몫, 한 모달을 지운 macro-AUROC) ---")
        print(pd.read_csv(gate_path).to_string(index=False, float_format=lambda value: f'{value:.4f}'))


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
