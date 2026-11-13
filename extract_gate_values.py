"""stage 1 한 실행의 체크포인트로 차원별 gate 값과 두 투영을 다시 낸다. fold 체크포인트는 held-out 케이스에, `--test` 는 refit 체크포인트를 test 에 건다.

학습은 환자별 gate 평균만 남긴다. 그 평균은 차원마다 다른 몫이 지워진 값이라, gate 분석에는 차원별 값이 따로 필요하다.
다시 낸 융합 헤드 확률이 그 실행이 남긴 확률과 다르면 멈춘다. 같은 체크포인트 · 같은 행 · 같은 스케일러여야 값이 뜻을 갖는다.
`--test` 없이는 development 만 읽는다.
"""

import argparse
import functools
import os
import sys

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from gated_models.end_to_end import (DEVELOPMENT_PROBS_CSV_NAME, END_TO_END_MODEL_CONFIG, END_TO_END_TRAIN_CONFIG,
                                     FOLD_EPOCHS_CSV_NAME, MODEL_NAME, PROBABILITY_VALUE_COLUMNS, REFIT_TAG,
                                     EndToEndGatedTrainer, build_stub_encoder)
from gated_models.gate_values import (COMPONENTS, GATE_VALUE_SUMMARY_CSV_NAME, GATE_VALUES_NPZ_NAME,
                                      TEST_GATE_VALUES_NPZ_NAME, gate_components, image_share, summary_rows)
from stats.metrics import CLASS_LABELS
from train_gated_end_to_end import (PREDICTIONS_CSV_NAME, SMOKE_TRAIN_CONFIG, TEST_SOURCE_CSV_NAME, paired_test_rows,
                                    write_smoke_fixture)
from trainer.branches import (build_fold_splits, file_sha256, get_branch, load_features, load_fold_assignment,
                              split_by_source)

INPUT_COLUMNS = ('features', 'fold_assignment')
MODEL_COLUMNS = ('dropout', 'fusion_dim', 'gate', 'modality_dropout', 'aux_weight')
# 같은 가중치를 다른 장치 · 다른 배치로 다시 돌린 차이는 이보다 훨씬 작고, 행이나 스케일러가 어긋나면 훨씬 크다.
PROBABILITY_TOLERANCE = 1e-3


def parse_args():
    parser = argparse.ArgumentParser(description='stage 1 fold 체크포인트에서 held-out 케이스의 차원별 gate 값을 낸다')
    parser.add_argument('--run-dir', required=True, help='fold 를 다 돌린 stage 1 실행의 출력 디렉토리')
    parser.add_argument('--smoke-test', action='store_true',
                        help='train_gated_end_to_end.py --smoke-test 가 그 디렉토리에 남긴 가짜 실행을 읽는다')
    parser.add_argument('--test', action='store_true', help='refit 체크포인트로 test 행의 값을 낸다')
    parser.add_argument('--arm-dir', default=None,
                        help='다른 팔의 stage 1 test 출력 디렉토리. 그 자리의 test_source.csv 가 가리키는 특징과 영상을 읽는다 (--test 와 함께)')
    args = parser.parse_args()
    if args.arm_dir and not args.test:
        parser.error('--arm-dir 은 --test 와 함께 쓴다')
    return args


def recorded_run(run_dir):
    """fold 기록이 가리키는 입력 파일과 모델 설정. fold 마다 값이 다르거나 입력 파일이 그 뒤 바뀌었으면 멈춘다."""
    path = os.path.join(run_dir, FOLD_EPOCHS_CSV_NAME)
    if not os.path.exists(path):
        raise FileNotFoundError(f"fold 기록을 찾을 수 없다: {path}")
    recorded = pd.read_csv(path)
    if sorted(recorded['fold']) != sorted(range(1, Config.DL_NUM_FOLDS + 1)):
        raise RuntimeError(f"{path} 에 fold {sorted(recorded['fold'])} 만 있다")

    columns = [*INPUT_COLUMNS, *(f'{name}_sha256' for name in INPUT_COLUMNS), *MODEL_COLUMNS]
    mixed = [column for column in columns if recorded[column].nunique() != 1]
    if mixed:
        raise RuntimeError(f"{path}: fold 마다 {mixed} 가 다르다")
    run = recorded.iloc[0]
    for name in INPUT_COLUMNS:
        if file_sha256(run[name]) != run[f'{name}_sha256']:
            raise RuntimeError(f"{run[name]} 이 fold 학습 때와 다른 파일이다")
    return run


def fold_values(trainer, data, train_idx, val_idx, fold):
    """fold 모델이 자기 held-out 행에 낸 gate 구성 요소와 융합 헤드 확률."""
    trainer.fit_scaler(data['X_radiomics'][train_idx], fold)
    return checkpoint_values(trainer, data, val_idx, fold)


def checkpoint_values(trainer, data, rows, tag):
    """`tag` 의 체크포인트가 `rows` 에 낸 gate 구성 요소와 융합 헤드 확률. 스케일러는 미리 맞춰 둔다."""
    loader = trainer._loader(data, rows, trainer.test_transform, shuffle=False)
    model = trainer._build_model(data, tag, load_encoder=False)
    model.load_state_dict(torch.load(trainer._checkpoint_path(tag), map_location=trainer.device)['model_state_dict'])
    model.eval()

    outputs = {name: [] for name in (*COMPONENTS, 'proba')}
    with torch.no_grad():
        for batch in tqdm(loader, desc=str(tag), leave=False):
            components = gate_components(model, batch['image'].to(trainer.device), batch['radiomics'].to(trainer.device))
            for name in COMPONENTS:
                outputs[name].append(components[name].cpu().numpy())
            outputs['proba'].append(torch.softmax(components['logits'], dim=1).cpu().numpy())
    return {name: np.concatenate(values, axis=0) for name, values in outputs.items()}


def check_probabilities(run_dir, case_ids, proba):
    """다시 낸 융합 헤드 확률이 학습 때 남긴 held-out 확률과 같은지 본다."""
    path = os.path.join(run_dir, DEVELOPMENT_PROBS_CSV_NAME)
    recorded = pd.read_csv(path).set_index('case_id')
    absent = sorted(set(case_ids) - set(recorded.index))
    if absent or len(recorded) != len(case_ids):
        raise RuntimeError(f"{path}: held-out 확률의 케이스가 development 와 다르다 (기록 {len(recorded)}건 · 지금 {len(case_ids)}건)")
    gap = np.abs(recorded.loc[case_ids, list(PROBABILITY_VALUE_COLUMNS)].to_numpy(dtype=float) - proba).max()
    if gap > PROBABILITY_TOLERANCE:
        raise RuntimeError(f"{path}: 체크포인트로 다시 낸 held-out 확률이 기록과 최대 {gap:.4f} 다르다")
    return gap


def extract_test(trainer, development_df, test_df, run_dir, arm_dir):
    """refit 체크포인트가 test 행에 낸 값을 그 팔의 test 출력 디렉토리에 쓴다."""
    test_dir, base_dir = run_dir, None
    if arm_dir:
        test_dir = os.path.abspath(arm_dir)
        source = pd.read_csv(os.path.join(test_dir, TEST_SOURCE_CSV_NAME)).iloc[0]
        if os.path.abspath(source['stage1_dir']) != run_dir:
            raise RuntimeError(f"{test_dir} 는 {source['stage1_dir']} 의 망으로 낸 출력이다")
        if file_sha256(source['features']) != source['features_sha256']:
            raise RuntimeError(f"{source['features']} 이 test 추론 때와 다른 파일이다")
        test_df, base_dir = paired_test_rows(source['features'], get_branch('gated'), test_df), source['base_dir']

    trainer.fit_refit_scaler(development_df)
    data = trainer.prepare_data(test_df, fit=False, base_dir=base_dir)
    values = checkpoint_values(trainer, data, np.arange(len(test_df)), REFIT_TAG)

    path = os.path.join(test_dir, PREDICTIONS_CSV_NAME)
    recorded = pd.read_csv(path).set_index('case_id')
    if sorted(recorded.index) != sorted(data['case_ids']):
        raise RuntimeError(f"{path}: test 확률의 케이스가 이번 test 행과 다르다")
    columns = [f'{MODEL_NAME}_{label}_probability' for label in CLASS_LABELS]
    gap = np.abs(recorded.loc[data['case_ids'], columns].to_numpy(dtype=float) - values.pop('proba')).max()
    if gap > PROBABILITY_TOLERANCE:
        raise RuntimeError(f"{path}: 체크포인트로 다시 낸 test 확률이 기록과 최대 {gap:.4f} 다르다")
    print(f"  다시 낸 test 확률과 기록의 최대 차 {gap:.2e}")

    np.savez_compressed(os.path.join(test_dir, TEST_GATE_VALUES_NPZ_NAME), case_ids=data['case_ids'].astype(str),
                        true_labels=np.asarray(CLASS_LABELS)[data['y']],
                        image_share=image_share(*(values[name] for name in COMPONENTS)), **values)
    print(f"  저장: {os.path.join(test_dir, TEST_GATE_VALUES_NPZ_NAME)} ({len(test_df)}건)")


def main():
    args = parse_args()
    run_dir = os.path.abspath(args.run_dir)
    if args.smoke_test:
        write_smoke_fixture(os.path.join(run_dir, 'fixture'))
    run = recorded_run(run_dir)

    development_df, test_df = split_by_source(load_features(run['features'], get_branch('gated')))
    fold_of_case = load_fold_assignment(run['fold_assignment'])
    trainer = EndToEndGatedTrainer(
        output_dir=run_dir,
        train_config=SMOKE_TRAIN_CONFIG if args.smoke_test else END_TO_END_TRAIN_CONFIG,
        model_config={**END_TO_END_MODEL_CONFIG, **{name: run[name] for name in MODEL_COLUMNS},
                      'fusion_dim': int(run['fusion_dim'])},
        encoder_factory=functools.partial(build_stub_encoder, Config.DL_EMBEDDING_DIM) if args.smoke_test else None)
    if args.test:
        extract_test(trainer, development_df, test_df, run_dir, args.arm_dir)
        return
    data = trainer.prepare_data(development_df)

    case_ids, folds, labels, outputs = [], [], [], []
    for fold, (train_idx, val_idx) in build_fold_splits(development_df, fold_of_case):
        outputs.append(fold_values(trainer, data, train_idx, val_idx, fold))
        case_ids.append(data['case_ids'][val_idx])
        folds.append(np.full(len(val_idx), fold))
        labels.append(np.asarray(CLASS_LABELS, dtype=object)[data['y'][val_idx]])
    case_ids, folds, labels = (np.concatenate(values) for values in (case_ids, folds, labels))
    values = {name: np.concatenate([output[name] for output in outputs], axis=0) for name in (*COMPONENTS, 'proba')}

    gap = check_probabilities(run_dir, case_ids, values.pop('proba'))
    print(f"  다시 낸 held-out 확률과 기록의 최대 차 {gap:.2e}")

    share = image_share(*(values[name] for name in COMPONENTS))
    np.savez_compressed(os.path.join(run_dir, GATE_VALUES_NPZ_NAME), case_ids=case_ids.astype(str), folds=folds,
                        true_labels=labels.astype(str), image_share=share, **values)
    summary = pd.DataFrame(summary_rows(folds, labels, values['gate'], share))
    summary.to_csv(os.path.join(run_dir, GATE_VALUE_SUMMARY_CSV_NAME), index=False)
    print(summary.to_string(index=False, float_format=lambda value: f'{value:.4f}'))


if __name__ == '__main__':
    main()
