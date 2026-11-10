"""Radiomics-only 와 Concatenation fusion 의 분류기와 정칙화를 development 5-fold 로 고른다.

갈래마다 후보 18개(LR `C` × `class_weight` 12, MLP1 · MLP2 `alpha` 6)를 DL 팔과 같은 fold 로 재고, 5-fold 평균 macro-AUROC 가 가장 높은 후보를 고른다.
Concatenation fusion 은 fold k 를 fold k DL 모델의 embedding bank 로 잰다. refit embedding 은 development 를 외운 것이라 그 위의 CV 는 test 와 조건이 다르다.
test 행은 읽는 즉시 버린다.
"""

import argparse
import datetime
import os
import sys
import traceback
import warnings
from dataclasses import replace

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from trainer.branches import (META_COLUMNS, apply_branch_settings, classifier_label, default_features_path,
                              dl_columns, file_sha256, get_branch, load_features, load_fold_assignment)
from trainer.development_cv import (cross_validate, fold_metric_rows, paired_delta_rows, select_classifier,
                                    summarize)
from trainer.embedding_banks import BANKS_NPZ_NAME, frame_with_bank, load_banks
from utils.logger import close_logging, setup_logging

# 각 축의 첫 값이 이전 실험의 값이다. 동률이면 앞선 후보를 고르므로 이 순서가 선택 규칙의 일부다.
SEARCH_SPACE = {
    'radiomics': {'lr_c': (1.0, 1e-4, 1e-3, 1e-2, 1e-1, 10.0), 'lr_class_weight': (None, 'balanced'),
                  'mlp_alpha': (1.0, 0.1, 10.0)},
    'concat': {'lr_c': (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0), 'lr_class_weight': ('balanced', None),
               'mlp_alpha': (1.0, 0.1, 10.0)},
}
# `class_weight` 는 LR 만 받는다.
MLP_CLASSIFIERS = ('MLP1', 'MLP2')
SELECTION_CSV_NAME = 'selection.csv'
RUN_SETTINGS_CSV_NAME = 'run_settings.csv'


def parse_args():
    parser = argparse.ArgumentParser(description='Radiomics-only · Concatenation fusion 분류기 탐색 (development 5-fold)')
    parser.add_argument('--features', default=None,
                        help=f'특징 CSV (기본: {default_features_path(Config.CLASSIFICATION_MODE)})')
    parser.add_argument('--embedding-banks', default=None,
                        help=f'fold 모델별 development embedding npz (기본: 특징 CSV 디렉토리의 embedding_banks/{BANKS_NPZ_NAME})')
    parser.add_argument('--fold-assignment', default=None,
                        help='development 의 fold 배정 CSV (기본: DL 가중치 디렉토리의 cls_fold_assignment.csv)')
    parser.add_argument('--mode', default=Config.CLASSIFICATION_MODE,
                        choices=Config.get_available_classification_modes())
    parser.add_argument('--branches', nargs='+', default=list(SEARCH_SPACE), choices=list(SEARCH_SPACE))
    parser.add_argument('--output-dir', default=None,
                        help=f'기본: {Config.BASE_OUTPUT_DIR}/<데이터셋 이름>/classifier_search/<타임스탬프>')
    return parser.parse_args()


def candidates(branch):
    """갈래 하나의 후보를 고르는 순서대로. LR 이 먼저고, 축마다 이전 실험의 값이 먼저다."""
    spec = get_branch(branch)
    space = SEARCH_SPACE[branch]
    lr = [replace(spec, classifiers=('LR',), lr_c=c, lr_class_weight=weight)
          for c in space['lr_c'] for weight in space['lr_class_weight']]
    mlp = [replace(spec, classifiers=(name,), mlp_alpha=alpha)
           for name in MLP_CLASSIFIERS for alpha in space['mlp_alpha']]
    return lr + mlp


def candidate_columns(spec):
    """후보가 실제로 받는 값만 채운 열. 고른 값을 갈래 정의로 옮길 때 이 열을 읽는다."""
    name = spec.classifiers[0]
    is_lr = name == 'LR'
    return {'classifier': name,
            'lr_c': spec.lr_c if is_lr else None,
            'lr_class_weight': (spec.lr_class_weight or 'none') if is_lr else None,
            'mlp_alpha': None if is_lr else spec.mlp_alpha}


def search_branch(specs, frame, fold_of_case, mode, frame_of_fold=None):
    """후보마다 같은 fold 로 학습·예측해 `(fold 별 행, 후보별 요약)` 을 돌려준다. 요약은 후보 순서 그대로다.

    후보는 `Config` 를 그 값으로 바꾼 뒤 `ModelFactory` 가 만든다. 갈래 실행과 같은 경로여야 고른 값이 그대로 test 에 걸린다.
    """
    rows = []
    unconverged = {}
    for spec in specs:
        label = classifier_label(spec)
        apply_branch_settings(spec, mode)
        print(f"\n=== {spec.label} 후보 {label} ===")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            predictions = cross_validate(frame, fold_of_case, list(spec.classifiers), frame_of_fold)
        unconverged[label] = sum(issubclass(item.category, ConvergenceWarning) for item in caught)
        for message in dict.fromkeys(str(item.message) for item in caught
                                     if not issubclass(item.category, ConvergenceWarning)):
            print(f"  경고: {message}")
        rows.extend(fold_metric_rows(label, predictions[spec.classifiers[0]]))

    labels = [classifier_label(spec) for spec in specs]
    selected = select_classifier(rows, labels)
    deltas = pd.DataFrame(paired_delta_rows(rows)).drop(columns=['versus', 'n_folds'])
    summary = summarize(rows).merge(deltas, on='model', how='left').set_index('model').loc[labels].reset_index()
    details = pd.DataFrame([candidate_columns(spec) for spec in specs])
    summary = pd.concat([summary[['model']], details, summary.drop(columns=['model'])], axis=1)
    summary['convergence_warnings'] = summary['model'].map(unconverged)
    summary['selected'] = summary['model'] == selected
    return pd.DataFrame(rows), summary


def selection_row(branch_label, summary):
    """갈래 하나의 선택 결과. 고른 값의 평균은 선택에 쓴 자료 위의 값이라, 후보 수와 '최댓값 − 후보 평균' 을 같이 남긴다."""
    means = summary['macro_auroc_mean']
    chosen = summary.loc[summary['selected']].iloc[0]
    return {'branch': branch_label, 'selected': chosen['model'],
            'macro_auroc_mean': chosen['macro_auroc_mean'], 'macro_auroc_sd': chosen['macro_auroc_sd'],
            'n_candidates': len(summary), 'candidate_mean': float(means.mean()),
            'best_minus_mean': float(means.max() - means.mean()), 'range': float(means.max() - means.min())}


def run(args, output_dir):
    print("--- 분류기 탐색 시작 ---")
    print(f"  출력: {output_dir}")

    fold_of_case = load_fold_assignment(args.fold_assignment)
    features_df = load_features(args.features, get_branch('concat'))
    development_df = features_df[features_df['data_source'] == 'train'].reset_index(drop=True)
    print(f"  development {len(development_df)}행으로 잰다 (test {len(features_df) - len(development_df)}행은 여기서 버린다)")

    frames = {'radiomics': (development_df.drop(columns=dl_columns(development_df)), None)}
    if 'concat' in args.branches:
        banks = load_banks(args.embedding_banks, development_df['case_id'], args.features)
        frames['concat'] = (development_df, lambda fold: frame_with_bank(development_df, banks[fold]))
        print(f"  Concatenation fusion 은 fold k 를 fold k 모델의 embedding 으로 잰다: {args.embedding_banks}")

    selections = []
    for branch in args.branches:
        frame, frame_of_fold = frames[branch]
        spec = get_branch(branch)
        width = len([column for column in frame.columns if column not in META_COLUMNS])
        if width != spec.input_feature_count:
            raise RuntimeError(f"{spec.label}: 특징이 {width}개다 (기대 {spec.input_feature_count})")

        fold_rows, summary = search_branch(candidates(branch), frame, fold_of_case, args.mode, frame_of_fold)
        fold_rows.to_csv(os.path.join(output_dir, f'{branch}_folds.csv'), index=False)
        summary.to_csv(os.path.join(output_dir, f'{branch}.csv'), index=False)
        selections.append(selection_row(spec.label, summary))

        shown = ['model', 'macro_auroc_mean', 'macro_auroc_sd', 'macro_auroc_delta_mean', 'folds_ahead_of_best',
                 'convergence_warnings', 'selected']
        print(f"\n--- {spec.label} 후보 {len(summary)}개 (macro-AUROC 순) ---")
        print(summary.sort_values('macro_auroc_mean', ascending=False, kind='stable')[shown]
              .to_string(index=False, float_format=lambda value: f'{value:.4f}'))

    selection = pd.DataFrame(selections)
    selection.to_csv(os.path.join(output_dir, SELECTION_CSV_NAME), index=False)
    pd.DataFrame([{
        'features': args.features,
        'features_sha256': file_sha256(args.features),
        'embedding_banks': args.embedding_banks if 'concat' in args.branches else '',
        'fold_assignment': args.fold_assignment or Config.get_dl_fold_assignment_path(),
        'mode': args.mode,
        'development_rows': len(development_df),
    }]).to_csv(os.path.join(output_dir, RUN_SETTINGS_CSV_NAME), index=False)

    print("\n--- 선택 ---")
    print(selection.to_string(index=False, float_format=lambda value: f'{value:.4f}'))


def main():
    args = parse_args()
    args.features = args.features or default_features_path(args.mode)
    args.embedding_banks = args.embedding_banks or os.path.join(os.path.dirname(args.features), 'embedding_banks',
                                                                BANKS_NPZ_NAME)
    if not os.path.exists(args.features):
        raise FileNotFoundError(f"특징 CSV 를 찾을 수 없다: {args.features} — extract_features.py 를 먼저 돌린다")
    # bank 없이 refit embedding 으로 재면 학습 행과 검증 행을 다 외운 표현 위의 CV 라 Concatenation fusion 이 부풀어 고른다.
    if 'concat' in args.branches and not os.path.exists(args.embedding_banks):
        raise FileNotFoundError(f"embedding bank 를 찾을 수 없다: {args.embedding_banks} — "
                                "extract_embedding_banks.py 를 먼저 돌린다")

    dataset_name = os.path.basename(os.path.dirname(os.path.abspath(args.features)))
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = args.output_dir or os.path.join(Config.BASE_OUTPUT_DIR, dataset_name, 'classifier_search', timestamp)
    os.makedirs(output_dir, exist_ok=True)
    setup_logging(output_dir)

    try:
        run(args, output_dir)
    except Exception as error:
        print(f"오류 발생: {error}")
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        close_logging()


if __name__ == '__main__':
    main()
