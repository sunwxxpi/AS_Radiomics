"""bank 로 떨어뜨린 stage 2 표현 위에서 후보를 훑어 development 만 보고 고른다.

얼린 stage 1 에서 고른 값은 그대로 안 넘어온다 — 인코더가 같이 학습되면서 gate 에 들어가는 320차원 자체가 달라졌다.
fold k 체크포인트로 fold k 행을 예측하므로 성적이 held-out 이고, test 는 열지 않는다.
stage 1 헤드 자신을 같은 표에 한 행으로 올린다 — stage 2 는 그 헤드가 낸 표현을 받으므로 헤드를 넘지 못하면 얻은 것이 없다.
후보 최댓값은 후보를 늘릴수록 커지므로 후보 수와 후보 평균과의 거리를 같이 낸다.
"""

import argparse
import datetime
import os
import sys
import traceback

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from gated_models.end_to_end import PROBABILITY_VALUE_COLUMNS
from gated_models.head_anchored import HeadAnchoredLogisticRegression, scale_anchor
from gated_models.gated_feature_extractor import FEATURE_COLUMN_PREFIX
from gated_models.stage2_banks import (REPRESENTATION_MODES, STAGE2_BANKS_NPZ_NAME, assemble,
                                       check_checkpoint_provenance, load_banks)
from stats.metrics import CLASS_LABELS
from trainer.branches import (GATED_STAGE2_INPUTS, apply_branch_settings, build_fold_splits,
                              default_features_path, file_sha256, get_branch, load_features,
                              load_fold_assignment, split_by_source)
from trainer.development_cv import (FoldPrediction, fit_predict_fold, fold_metric_rows, paired_delta_rows,
                                    summarize)
from trainer.embedding_banks import read_provenance
from trainer.model_factory import ModelFactory
from trainer.representation_probe import fold_predictability
from utils.logger import close_logging, setup_logging

# 원고 명세는 LR 이지만 stage 2 분류기는 제안 모델이 오르는 길이면 고칠 수 있는 자리다.
# 427차원에 학습 258행이라 Concatenation fusion 이 걸렸던 것과 같은 병이 걸릴 자리여서 정칙화를 축으로 둔다.
LR_C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
LR_CLASS_WEIGHTS = (None, 'balanced')
SELECTIONS = ('lasso', 'none', 'rfe', 'univariate', 'mutual_info', 'random_forest')

# 헤드로 수축시키는 후보는 헤드의 마지막 선형층이 받는 표현에만 걸 수 있다.
# `penultimate_radiomics` 는 앞 128열이 그 표현이고 뒤 107열이 새로 붙은 것이라, 새 열의 계수를 0 에서 출발시키면 헤드가 그대로 재현된다.
ANCHORED_SOURCES = ('penultimate', 'penultimate_radiomics')
ANCHOR_C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)

STAGE1_HEAD_NAME = 'stage 1 head'

# stage 1 학습이 같은 자리에 fold_metrics.csv 를 두고 스키마까지 같아, 이름을 안 가르면 --output-dir 을 겹쳐 줬을 때
# 무엇이 덮였는지 사후에 못 가린다.
FOLD_METRICS_CSV_NAME = 'stage2_fold_metrics.csv'
SUMMARY_CSV_NAME = 'stage2_summary.csv'
PAIRED_CSV_NAME = 'stage2_paired.csv'
RUN_SETTINGS_CSV_NAME = 'stage2_run_settings.csv'
CANDIDATES_CSV_NAME = 'stage2_candidates.csv'
AXIS_CSV_NAME = 'stage2_axis_means.csv'
OPTIMISM_CSV_NAME = 'stage2_optimism.csv'
COORDINATE_CSV_NAME = 'stage2_coordinate_check.csv'


def parse_args():
    parser = argparse.ArgumentParser(description='end-to-end gated 표현 위에서 stage 2 후보를 고르는 계측기')
    parser.add_argument('--banks', required=True,
                        help=f'extract_stage2_banks.py 가 낸 {STAGE2_BANKS_NPZ_NAME}')
    parser.add_argument('--fold-checkpoints', default=None,
                        help='stage 1 헤드의 held-out 확률을 읽을 디렉토리 (기본: bank 내력에 적힌 자리)')
    parser.add_argument('--features', default=None,
                        help=f'특징 CSV (기본: {default_features_path(Config.CLASSIFICATION_MODE)})')
    parser.add_argument('--fold-assignment', default=None,
                        help='development 의 fold 배정 CSV (기본: DL 가중치 디렉토리의 cls_fold_assignment.csv)')
    parser.add_argument('--mode', default=Config.CLASSIFICATION_MODE,
                        choices=Config.get_available_classification_modes())
    parser.add_argument('--representation-modes', nargs='+', default=list(REPRESENTATION_MODES),
                        choices=list(REPRESENTATION_MODES),
                        help="'within' 은 평가 fold 체크포인트 하나로, 'oof' 는 행마다 그 행을 안 본 체크포인트로 표현을 채운다")
    parser.add_argument('--sources', nargs='+', default=list(GATED_STAGE2_INPUTS),
                        choices=list(GATED_STAGE2_INPUTS))
    parser.add_argument('--selections', nargs='+', default=list(SELECTIONS),
                        choices=Config.get_available_feature_methods())
    parser.add_argument('--output-dir', default=None,
                        help=f'기본: {Config.BASE_OUTPUT_DIR}/<데이터셋 이름>/gated_stage2_eval/<타임스탬프>')
    return parser.parse_args()


def lr_name(regularization, class_weight):
    return f'LR(C={regularization:g}, class_weight={class_weight})'


def anchor_name(regularization):
    return f'HeadAnchored(C={regularization:g})'


def candidate_name(mode, source, selection, classifier):
    return f'{mode} → {source} → {selection} → {classifier}'


def candidate_table(args):
    """이번 격자가 낼 후보 전부. 실행 전에 세어 두어야 후보 수를 설정과 같이 남길 수 있다."""
    rows = []
    for mode in args.representation_modes:
        for source in args.sources:
            anchored = mode == 'within' and source in ANCHORED_SOURCES
            for selection in args.selections:
                classifiers = [lr_name(regularization, class_weight)
                               for regularization in LR_C_GRID for class_weight in LR_CLASS_WEIGHTS]
                classifiers.append('MLP1')
                if anchored and selection == 'none':
                    classifiers += [anchor_name(regularization) for regularization in ANCHOR_C_GRID]
                rows += [{'model': candidate_name(mode, source, selection, classifier),
                          'representation_mode': mode, 'source': source, 'selection': selection,
                          'classifier': classifier} for classifier in classifiers]
    return pd.DataFrame(rows)


def run_settings(args, assignment_path, n_candidates):
    """이 계측이 무엇을 읽고 돈 것인지. 남기지 않으면 낸 표가 어느 bank·어느 CSV 의 것인지 사후에 못 가린다."""
    return {
        'banks': os.path.abspath(args.banks),
        'banks_sha256': file_sha256(args.banks),
        'fold_checkpoints': os.path.abspath(args.fold_checkpoints),
        'features': os.path.abspath(args.features),
        'features_sha256': file_sha256(args.features),
        'fold_assignment': os.path.abspath(assignment_path),
        'fold_assignment_sha256': file_sha256(assignment_path),
        'mode': args.mode,
        'representation_modes': ' '.join(args.representation_modes),
        'sources': ' '.join(args.sources),
        'selections': ' '.join(args.selections),
        'lr_c_grid': ' '.join(f'{value:g}' for value in LR_C_GRID),
        'lr_class_weights': ' '.join(str(value) for value in LR_CLASS_WEIGHTS),
        'anchor_c_grid': ' '.join(f'{value:g}' for value in ANCHOR_C_GRID),
        'n_candidates': n_candidates,
    }


def resolve_checkpoints(args):
    """bank 를 뽑을 때 쓴 체크포인트 자리. stage 1 헤드의 held-out 확률이 거기 있다."""
    if args.fold_checkpoints:
        return args.fold_checkpoints
    provenance = read_provenance(args.banks)
    if provenance is None or not provenance.get('fold_checkpoints'):
        raise ValueError(f"{args.banks} 의 내력에 체크포인트 자리가 없다 — --fold-checkpoints 로 준다")
    return provenance['fold_checkpoints']


def head_predictions(probabilities):
    """stage 1 헤드가 남긴 held-out 확률을 fold 별 예측으로 가른다."""
    predictions = []
    for fold, group in probabilities.groupby('fold', sort=True):
        group = group.sort_values('case_id')
        predictions.append(FoldPrediction(
            fold=int(fold),
            case_ids=np.asarray(group['case_id'], dtype=object),
            y_true=np.array([CLASS_LABELS.index(label) for label in group['true_label']], dtype=int),
            y_proba=group[list(PROBABILITY_VALUE_COLUMNS)].to_numpy(dtype=float)
        ))
    return predictions


def build_frame(source, features, case_ids, severities):
    """`fit_predict_fold` 가 받는 모양 — `case_id` 인덱스에 `severity` 한 열."""
    prefix = FEATURE_COLUMN_PREFIX[source]
    frame = pd.DataFrame(features, columns=[f'{prefix}{index + 1}' for index in range(features.shape[1])])
    frame.insert(0, 'severity', list(severities))
    frame.index = pd.Index(case_ids, name='case_id')
    return frame


def scaled_head_anchor(head, matrix, train_idx):
    """그 fold 헤드의 마지막 선형층을, stage 2 가 실제로 받는 표준화 좌표계로 옮긴 `(W, b)`.

    표현이 헤드가 받던 것보다 넓으면 새 열의 계수를 0 으로 채운다 — 그 열을 안 쓰는 것이 곧 헤드 자신이다.
    `StandardScaler` 는 `fit_predict_fold` 안의 전처리와 같은 행으로 같은 규약으로 맞춘다. 결측이 없어 평균 대체는 항등이다.
    """
    weight, bias = head
    if matrix.shape[1] < weight.shape[1]:
        raise ValueError(f"표현이 {matrix.shape[1]}차원인데 헤드는 {weight.shape[1]}차원을 받는다")
    padded = np.hstack([weight, np.zeros((weight.shape[0], matrix.shape[1] - weight.shape[1]))])
    scaler = StandardScaler().fit(matrix[train_idx])
    return scale_anchor(padded, bias, scaler.mean_, scaler.scale_)


def build_classifiers(anchor):
    """이 자리에서 견줄 분류기. `anchor` 가 있으면 헤드로 수축시키는 후보를 같이 세운다."""
    models = {lr_name(regularization, class_weight): LogisticRegression(
        random_state=Config.RANDOM_STATE, max_iter=Config.LR_MAX_ITER, solver=Config.LR_SOLVER,
        C=regularization, class_weight=class_weight)
        for regularization in LR_C_GRID for class_weight in LR_CLASS_WEIGHTS}
    models['MLP1'] = ModelFactory(Config).create_models(['MLP1'])['MLP1']
    if anchor is not None:
        for regularization in ANCHOR_C_GRID:
            models[anchor_name(regularization)] = HeadAnchoredLogisticRegression(*anchor, C=regularization)
    return models


def coordinate_rows(banks, sources, modes, folds_of_row):
    """표현만으로 어느 체크포인트에서 나온 것인지 맞혀 본다. 좌표계가 한 벌이면 우연 수준(1/fold 수)이어야 한다.

    `'oof'` 는 행마다 다른 체크포인트에서 표현을 받으므로 여기서 1.0 에 붙으면 그 위의 분류기가 좌표계를 배우는 것이다.
    `'within'` 은 한 체크포인트에서만 나와 언제나 우연 수준이라 대조군이 된다.
    """
    rows = []
    for mode in modes:
        for source in sources:
            matrix = assemble(banks, source, folds_of_row, min(folds_of_row), mode)
            rows.append({'representation_mode': mode, 'source': source, 'n_features': matrix.shape[1],
                         'fold_accuracy': fold_predictability(matrix, np.asarray(folds_of_row))})
    return rows


def check_candidates_ran(produced, expected):
    """격자가 낸 후보와 실제로 성적이 붙은 후보가 같은지 본다.

    이름이 어긋나면 요약이 그 후보만 빠진 채 정상 종료하고, 축별 평균은 남은 것들로 조용히 계산된다.
    """
    absent = sorted(set(expected) - set(produced))
    extra = sorted(set(produced) - set(expected))
    if absent or extra:
        raise RuntimeError(f"후보 격자와 결과가 다르다 (격자에만 {len(absent)}개 {absent[:3]}, "
                           f"결과에만 {len(extra)}개 {extra[:3]})")


def axis_rows(summary, candidates):
    """축마다 그 값을 고른 후보들의 macro-AUROC 평균. 어느 축이 실제로 성적을 움직이는지 최댓값 하나로는 안 보인다."""
    frame = candidates.merge(summary, on='model')
    rows = []
    for axis in ('representation_mode', 'source', 'selection', 'classifier'):
        grouped = frame.groupby(axis)['macro_auroc_mean']
        for level, values in grouped:
            rows.append({'axis': axis, 'level': level, 'n_candidates': int(values.count()),
                         'macro_auroc_mean': float(values.mean()), 'macro_auroc_max': float(values.max())})
    return rows


def optimism_rows(summary, candidates, incumbent, head_score):
    """후보를 늘리면 최댓값이 같이 커진다. 몇 후보 중 몇 등인지와 후보 평균과의 거리를 같이 남긴다."""
    scores = summary[summary['model'].isin(candidates['model'])].sort_values('macro_auroc_mean',
                                                                             ascending=False)
    ranks = {model: rank for rank, model in enumerate(scores['model'], start=1)}
    values = scores['macro_auroc_mean'].to_numpy(dtype=float)

    rows = [{'item': 'n_candidates', 'value': float(len(values)), 'detail': ''},
            {'item': 'candidate_max', 'value': float(values.max()), 'detail': scores.iloc[0]['model']},
            {'item': 'candidate_mean', 'value': float(values.mean()), 'detail': ''},
            {'item': 'candidate_sd', 'value': float(values.std(ddof=1)), 'detail': ''},
            {'item': 'max_minus_mean', 'value': float(values.max() - values.mean()), 'detail': ''},
            {'item': 'stage1_head', 'value': head_score,
             'detail': f"{int((values > head_score).sum())} candidates above"}]
    if incumbent in ranks:
        rows.append({'item': 'incumbent', 'value': float(scores.set_index('model').loc[incumbent,
                                                                                       'macro_auroc_mean']),
                     'detail': f'{incumbent} · rank {ranks[incumbent]}/{len(values)}'})
    else:
        rows.append({'item': 'incumbent', 'value': float('nan'),
                     'detail': f'{incumbent} · 이번 격자에 없다'})
    return rows


def run(args, output_dir):
    print("--- end-to-end gated stage 2 계측기 시작 ---")
    print(f"  stage 2 표현 bank: {args.banks}")
    print(f"  fold 체크포인트: {args.fold_checkpoints}")
    print(f"  출력: {output_dir}")

    gated_spec = get_branch('gated')
    apply_branch_settings(gated_spec, args.mode)
    features_df = load_features(args.features, gated_spec)
    development_df, test_df = split_by_source(features_df)
    assignment_path = args.fold_assignment or Config.get_dl_fold_assignment_path()
    fold_of_case = load_fold_assignment(assignment_path)
    stage1_probabilities = check_checkpoint_provenance(args.fold_checkpoints, args.features, fold_of_case)
    print(f"  development {len(development_df)}행으로 고른다 (test {len(test_df)}행은 여기서 버린다)")
    print(f"  갈래 설정: stage 2 입력 {gated_spec.stage2_input} · 특징 선택 {gated_spec.feature_selection} · "
          f"LR C={gated_spec.lr_c} class_weight={gated_spec.lr_class_weight}")

    case_ids = list(development_df['case_id'])
    severity = np.asarray(development_df['severity'], dtype=object)
    folds_of_row = [fold_of_case[case_id] for case_id in case_ids]
    banks, heads = load_banks(args.banks, case_ids, args.features, assignment_path)

    coordinates = pd.DataFrame(coordinate_rows(banks, args.sources, args.representation_modes, folds_of_row))
    coordinates.to_csv(os.path.join(output_dir, COORDINATE_CSV_NAME), index=False)
    print(f"\n--- 좌표계 점검 (fold 번호 맞히기 · 우연 수준 {1.0 / Config.DL_NUM_FOLDS:.2f}) ---")
    print(coordinates.to_string(index=False))

    candidates = candidate_table(args)
    print(f"\n  후보 {len(candidates)}개를 fold {Config.DL_NUM_FOLDS}개에서 견준다")

    predictions = {}
    for fold, (train_idx, val_idx) in build_fold_splits(development_df, fold_of_case):
        print(f"\n  === fold {fold}: train {len(train_idx)} / val {len(val_idx)} ===", flush=True)
        for mode in args.representation_modes:
            for source in args.sources:
                matrix = assemble(banks, source, folds_of_row, fold, mode)
                frame = build_frame(source, matrix, case_ids, severity)
                # 다섯 체크포인트에서 온 표현에는 헤드가 하나로 정해지지 않는다.
                anchor = (scaled_head_anchor(heads[fold], matrix, train_idx)
                          if mode == 'within' and source in ANCHORED_SOURCES else None)

                for selection in args.selections:
                    Config.FEATURE_SELECTION_METHOD = selection
                    # 특징 선택이 열을 떨어뜨리면 헤드의 계수가 다른 열을 가리킨다.
                    models = build_classifiers(anchor if selection == 'none' else None)
                    print(f"\n  --- fold {fold} · {mode} · {source}({matrix.shape[1]}차원) · {selection} · "
                          f"후보 {len(models)}개 ---", flush=True)
                    fold_predictions = fit_predict_fold(frame.iloc[train_idx], frame.iloc[val_idx],
                                                        list(models), fold, models=models)
                    for classifier, prediction in fold_predictions.items():
                        predictions.setdefault(candidate_name(mode, source, selection, classifier),
                                               []).append(prediction)

    check_candidates_ran(predictions, candidates['model'])
    rows = [row for name, fold_predictions in predictions.items()
            for row in fold_metric_rows(name, fold_predictions)]
    rows += fold_metric_rows(STAGE1_HEAD_NAME, head_predictions(stage1_probabilities))
    # 아래 요약이 빈 칸을 만나 멈추더라도 표현 추출을 다시 하지 않게, fold 별 값을 먼저 떨어뜨린다.
    pd.DataFrame(rows).to_csv(os.path.join(output_dir, FOLD_METRICS_CSV_NAME), index=False)

    candidates.to_csv(os.path.join(output_dir, CANDIDATES_CSV_NAME), index=False)
    summary = summarize(rows).sort_values('macro_auroc_mean', ascending=False)
    summary.to_csv(os.path.join(output_dir, SUMMARY_CSV_NAME), index=False)
    paired = pd.DataFrame(paired_delta_rows(rows))
    paired.to_csv(os.path.join(output_dir, PAIRED_CSV_NAME), index=False)

    axes = pd.DataFrame(axis_rows(summary, candidates))
    axes.to_csv(os.path.join(output_dir, AXIS_CSV_NAME), index=False)
    head_score = float(summary.set_index('model').loc[STAGE1_HEAD_NAME, 'macro_auroc_mean'])
    incumbent = candidate_name('within', gated_spec.stage2_input, gated_spec.feature_selection,
                               lr_name(gated_spec.lr_c, gated_spec.lr_class_weight))
    optimism = pd.DataFrame(optimism_rows(summary, candidates, incumbent, head_score))
    optimism.to_csv(os.path.join(output_dir, OPTIMISM_CSV_NAME), index=False)

    print("\n--- stage 2 후보 상위 20 (development held-out, mean ± sd) ---")
    print(summary.head(20).to_string(index=False))
    print("\n--- 축별 평균 ---")
    print(axes.to_string(index=False))
    print("\n--- 고르는 데서 오는 낙관 ---")
    print(optimism.to_string(index=False))
    print("\n--- 1위와의 짝비교 상위 20 (같은 fold · 같은 행) ---")
    print(paired.head(20).to_string(index=False))
    print("  Δ 평균이 그 sd 보다 작거나 1위가 fold 절반 가까이에서 지면, 그 순위는 이 계측으로 식별된 것이 아니다.")
    print(f"  stage 1 헤드는 {head_score:.4f} 다 — stage 2 가 그 위로 못 가면 두 단계 구조에서 얻은 것이 없다.")


def main():
    args = parse_args()
    args.features = args.features or default_features_path(args.mode)
    if not os.path.exists(args.features):
        raise FileNotFoundError(f"특징 CSV 를 찾을 수 없다: {args.features} — extract_features.py 를 먼저 돌린다")
    args.fold_checkpoints = resolve_checkpoints(args)

    dataset_name = os.path.basename(os.path.dirname(os.path.abspath(args.features)))
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = args.output_dir or os.path.join(Config.BASE_OUTPUT_DIR, dataset_name,
                                                 'gated_stage2_eval', timestamp)
    # 체크포인트 디렉토리를 그대로 --output-dir 로 줄 수 있는 자리라, log.txt 를 위에 두면 다시 돌릴 때 앞 실행의 내력이 잘린다.
    log_dir = os.path.join(output_dir, 'logs', timestamp)
    os.makedirs(log_dir, exist_ok=True)
    setup_logging(log_dir)

    try:
        Config.CLASSIFICATION_MODE = args.mode
        settings = run_settings(args, args.fold_assignment or Config.get_dl_fold_assignment_path(),
                                len(candidate_table(args)))
        pd.DataFrame([settings]).to_csv(os.path.join(output_dir, RUN_SETTINGS_CSV_NAME), index=False)
        run(args, output_dir)
        print("\n--- end-to-end gated stage 2 계측기 완료 ---")
    except Exception as error:
        print(f"오류 발생: {error}")
        # 이 log.txt 가 계측의 유일한 내력이라 스택이 빠지면 원인이 남지 않는다.
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        close_logging()


if __name__ == '__main__':
    main()
