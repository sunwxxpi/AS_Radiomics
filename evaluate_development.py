"""development 310 안에서만 여섯 후보를 견주는 조절용 계측기.

학습 진입점은 development 로 fit 한 뒤 곧바로 test 83 을 평가하므로, 조절의 근거를 만들려면 test 를 안 여는 자리가 따로 있어야 한다.
여섯 후보를 DL 학습과 **같은** 5-fold 로 갈라 fold 별 세 지표를 내고 C1 · C2 를 판정한다.
gated 두 갈래는 다시 학습하지 않는다. `search_gated.py` 가 고른 stage 1 의 fold held-out 출력과 `evaluate_gated_stacking.py` 가 고른 stage 2 설정을 읽는다.
test 행은 읽는 즉시 버리므로 몇 번을 돌려도 test 재관측이 아니다.
"""

import argparse
import datetime
import os
import sys
import traceback

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from DL_Classification.dl_cls_config import dl_probs_dir
from evaluate_gated_stacking import RUN_SETTINGS_CSV_NAME as STAGE2_RUN_SETTINGS_CSV_NAME
from gated_models.stacking import cross_fit, extra_streams, head_predictions, load_stage1_outputs, stack_inputs
from stats.metrics import CLASS_LABELS
from trainer.branches import (apply_branch_settings, classifier_label, default_features_path, dl_columns, file_sha256,
                              get_branch, load_features, load_fold_assignment)
from trainer.development_cv import (FOLD_METRICS, align, blend_predictions, cross_validate, fold_metric_rows,
                                    load_dl_predictions, pooled, summarize)
from trainer.embedding_banks import frame_with_bank, load_banks
from utils.ensemble import choose_radiomics_weight
from utils.logger import close_logging, setup_logging

# 표에 오르는 이름과 확률 컬럼에 쓸 짧은 키. 순서가 곧 출력 순서다.
CANDIDATES = [
    ('radiomics', 'Radiomics-only'),
    ('dl', 'Deep-learning-only'),
    ('ensemble', 'Ensemble'),
    ('concat', 'Concatenation fusion'),
    ('gated_mlp', 'Gated fusion-MLP'),
    ('proposed', 'Proposed (two-stage gated)'),
]
SINGLE_MODAL = ('Radiomics-only', 'Deep-learning-only')
FUSION = ('Ensemble', 'Concatenation fusion', 'Gated fusion-MLP', 'Proposed (two-stage gated)')
PROPOSED = 'Proposed (two-stage gated)'

DEVELOPMENT_PROBS_CSV_NAME = 'development.csv'


def parse_args():
    parser = argparse.ArgumentParser(description='development 310 안에서 여섯 후보를 견주는 계측기')
    parser.add_argument('--features', default=None,
                        help=f'특징 CSV (기본: {default_features_path(Config.CLASSIFICATION_MODE)})')
    parser.add_argument('--embedding-banks', default=None,
                        help='fold 모델별 development embedding npz. 주면 test 조건을 흉내 낸 채로 잰다 — '
                             'fold k 성적은 fold k 모델이 그 행을 못 본 채 낸 것이고 학습 행은 외운 것이다')
    parser.add_argument('--dl-probs', default=None,
                        help=f'DL 팔의 development 확률 CSV (기본: results/<writer>/probs/{DEVELOPMENT_PROBS_CSV_NAME})')
    parser.add_argument('--fold-assignment', default=None,
                        help='development 의 fold 배정 CSV (기본: DL 가중치 디렉토리의 cls_fold_assignment.csv)')
    parser.add_argument('--mode', default=Config.CLASSIFICATION_MODE,
                        choices=Config.get_available_classification_modes())
    parser.add_argument('--output-dir', default=None,
                        help=f'기본: {Config.BASE_OUTPUT_DIR}/<데이터셋 이름>/development_eval/<타임스탬프>')
    parser.add_argument('--gated-stage2-dir', default=None,
                        help='고른 gated stage 1 위의 evaluate_gated_stacking.py 출력 디렉토리 '
                             f'(기본: {Config.BASE_OUTPUT_DIR}/<데이터셋 이름>/gated_search_modal/stage2)')
    return parser.parse_args()


def default_dl_probs_path():
    return os.path.join(dl_probs_dir(Config.DL_COMMENT_WRITER), DEVELOPMENT_PROBS_CSV_NAME)


def run_settings(args, gated_settings):
    """이 실행이 무엇으로 돈 것인지 한 행으로. 요약 CSV 만 보면 갈래 이름이 설정을 설명하지 못한다."""
    return pd.DataFrame([{
        'features': args.features,
        'embedding_banks': args.embedding_banks or '',
        'dl_probs': args.dl_probs,
        'fold_assignment': args.fold_assignment or '',
        'mode': args.mode,
        'gated_stage2_dir': os.path.abspath(args.gated_stage2_dir),
        'gated_stage1_dir': gated_settings['stage1_dir'],
        'gated_stage2_input_set': gated_settings['input_set'],
        'gated_stage2_C': gated_settings['C'],
        'radiomics_classifier': classifier_label(get_branch('radiomics')),
        'concat_classifier': classifier_label(get_branch('concat')),
        'ensemble_radiomics_weight': ('' if Config.ENSEMBLE_RADIOMICS_WEIGHT is None
                                      else Config.ENSEMBLE_RADIOMICS_WEIGHT),
        'ensemble_weight_grid_steps': Config.ENSEMBLE_WEIGHT_GRID_STEPS,
    }])


def weighted_ensemble(radiomics, dl, steps, pinned=None):
    """fold 마다 그 fold 의 학습 행에서 가중치를 골라 두 팔의 확률을 섞는다. `pinned` 을 주면 고르지 않고 그 값을 쓴다.

    고르는 근거는 그 fold 를 뺀 행들의 held-out 확률이다 — 평가 fold 의 확률로 고르면 그 fold 성적이 held-out 이 아니게 된다.
    """
    if pinned is not None and not 0.0 <= float(pinned) <= 1.0:
        raise ValueError(f"못박은 radiomics 가중치가 {pinned} 다 — 0 과 1 사이여야 한다")
    case_ids, folds, y_true, radiomics_proba = pooled(radiomics)
    dl_case_ids, dl_folds, dl_y_true, dl_proba = pooled(dl)
    if not np.array_equal(case_ids, dl_case_ids):
        raise ValueError("두 갈래의 케이스가 다르다")
    if not np.array_equal(folds, dl_folds) or not np.array_equal(y_true, dl_y_true):
        raise ValueError("두 갈래의 fold 배정이나 정답 라벨이 다르다")

    weight_of_fold = {}
    for fold in sorted(set(folds)):
        if pinned is not None:
            weight_of_fold[fold] = float(pinned)
            continue
        training = folds != fold
        weight_of_fold[fold] = choose_radiomics_weight(radiomics_proba[training], dl_proba[training],
                                                       y_true[training], steps)
    source = 'Config 에 박아 둔 값' if pinned is not None else f'{steps}칸 격자에서 고름'
    print(f"  fold 별 radiomics 가중치 ({source}): "
          f"{{{', '.join(f'{fold}: {weight:.2f}' for fold, weight in weight_of_fold.items())}}}")
    return blend_predictions(radiomics, dl, weight_of_fold), weight_of_fold


def gated_predictions(stage2_dir, features_path, fold_of_case, radiomics_predictions):
    """고른 gated stage 1 의 융합 헤드와 그 위 stage 2 stacking 의 fold held-out 예측. `(헤드 예측, stage 2 예측, 설정 행)` 을 돌려준다.

    stage 2 는 고른 입력 묶음과 `C` 로 같은 fold 에서 다시 cross-fit 한다. 고르는 일은 하지 않는다.
    `radiomics_predictions` 는 입력 묶음이 Radiomics-only 확률을 받을 때만 쓴다.
    """
    settings = pd.read_csv(os.path.join(stage2_dir, STAGE2_RUN_SETTINGS_CSV_NAME)).iloc[0]
    if settings['features_sha256'] != file_sha256(features_path):
        raise RuntimeError(f"{stage2_dir} 의 stage 2 는 다른 특징 CSV 위에서 골랐다 — 여섯 갈래가 같은 입력을 봐야 한다")

    outputs = load_stage1_outputs(settings['stage1_dir'], fold_of_case)
    radiomics_only = None
    if settings['input_set'] == 'external':
        case_ids, folds, y_true, radiomics_only = pooled(radiomics_predictions)
        if not (np.array_equal(case_ids, outputs['case_ids']) and np.array_equal(folds, outputs['folds'])
                and np.array_equal(y_true, outputs['y'])):
            raise RuntimeError("Radiomics-only 의 held-out 행이 stage 1 의 것과 케이스 · fold · 라벨에서 다르다")
    X = stack_inputs(outputs['head'], extra_streams(outputs, settings['input_set'], radiomics_only))
    stage2 = cross_fit(X, outputs['y'], outputs['folds'], outputs['case_ids'], float(settings['C']))
    return head_predictions(outputs), stage2, settings


def probability_rows(predictions_by_key, fold_of_case):
    """후보마다의 held-out 확률을 케이스 한 행으로 모은다."""
    frame = None
    for key, predictions in predictions_by_key.items():
        aligned = align(predictions)
        case_ids = np.concatenate([aligned[fold].case_ids for fold in sorted(aligned)])
        y_true = np.concatenate([aligned[fold].y_true for fold in sorted(aligned)])
        y_proba = np.concatenate([aligned[fold].y_proba for fold in sorted(aligned)], axis=0)

        columns = {'case_id': case_ids, 'true_label': [CLASS_LABELS[index] for index in y_true]}
        columns.update({f'{key}_proba_{label}': y_proba[:, index]
                        for index, label in enumerate(CLASS_LABELS)})
        current = pd.DataFrame(columns).sort_values('case_id').reset_index(drop=True)

        if frame is None:
            frame = current
            continue
        if not frame['case_id'].equals(current['case_id']) or not frame['true_label'].equals(current['true_label']):
            raise ValueError(f"{key}: 앞선 후보와 케이스나 정답 라벨이 다르다")
        frame = frame.join(current.drop(columns=['case_id', 'true_label']))

    frame.insert(1, 'fold', [fold_of_case[case_id] for case_id in frame['case_id']])
    return frame


def judge(summary):
    """C1 · C2 를 development 5-fold 평균으로 판정한다.

    C3 는 test 확률 위의 부트스트랩 검정이라 여기서는 판정하지 않는다.
    """
    means = summary.set_index('model')

    # min·max 도 idxmax 도 NaN 을 조용히 건너뛰므로, 값이 빈 칸이 하나라도 있으면 판정 자체가 뜻을 잃는다.
    blank = [f'{name}/{metric}' for name in means.index for metric in FOLD_METRICS
             if pd.isna(means.loc[name, f'{metric}_mean'])]
    if blank:
        raise RuntimeError(f"평균이 비어 수용 기준을 판정할 수 없다: {blank[:5]}")

    leaders = {}
    for metric in FOLD_METRICS:
        column = means[f'{metric}_mean']
        leaders[metric] = list(column.index[column == column.max()])
    c1 = all(leader == [PROPOSED] for leader in leaders.values())

    lowest_fusion = min(means.loc[name, 'macro_auroc_mean'] for name in FUSION)
    highest_single = max(means.loc[name, 'macro_auroc_mean'] for name in SINGLE_MODAL)
    c2 = lowest_fusion > highest_single

    return pd.DataFrame([
        {'criterion': 'C1', 'condition': f'{PROPOSED} 이 세 지표 다 1위', 'passed': 'Y' if c1 else 'N',
         'detail': ', '.join(f"{metric}={' = '.join(leaders[metric])}" for metric in FOLD_METRICS)},
        {'criterion': 'C2', 'condition': '융합 4개가 단일 모달 2개보다 macro-AUROC 높음', 'passed': 'Y' if c2 else 'N',
         'detail': f'융합 최저 {lowest_fusion:.4f} vs 단일 모달 최고 {highest_single:.4f}'},
    ])


def run(args, output_dir):
    print("--- development 계측기 시작 ---")
    print(f"  출력: {output_dir}")

    fold_of_case = load_fold_assignment(args.fold_assignment)
    print(f"  fold 배정: development {len(fold_of_case)}건")

    # 컬럼을 다 담은 채로 한 번 읽고 갈래마다 필요한 것만 떼어 쓴다.
    features_df = load_features(args.features, get_branch('concat'))
    development_df = features_df[features_df['data_source'] == 'train'].reset_index(drop=True)
    dropped = len(features_df) - len(development_df)
    print(f"  development {len(development_df)}행으로 계측한다 (test {dropped}행은 여기서 버린다)")

    radiomics_df = development_df.drop(columns=dl_columns(development_df))

    banks = None
    frame_of_fold = None
    if args.embedding_banks:
        banks = load_banks(args.embedding_banks, development_df['case_id'], args.features)
        frame_of_fold = lambda fold: frame_with_bank(development_df, banks[fold])
        print(f"\n  test 조건을 흉내 내 잰다 — embedding bank: {args.embedding_banks}")
        print("  fold k 의 성적은 fold k 모델이 그 행을 못 본 채 낸 것이고, 그 fold 의 학습 행은 외운 것이다.")

    predictions_by_key = {}

    for key, frame in (('radiomics', radiomics_df), ('concat', development_df)):
        spec = get_branch(key)
        apply_branch_settings(spec, args.mode)
        name = spec.classifiers[0]
        print(f"\n=== {spec.label} ({classifier_label(spec)}) ===")
        # radiomics 갈래는 embedding 을 안 받으므로 bank 를 갈아끼워도 입력이 그대로다.
        predictions_by_key[key] = cross_validate(frame, fold_of_case, [name],
                                                 frame_of_fold=None if key == 'radiomics' else frame_of_fold)[name]

    print("\n=== Deep-learning-only ===")
    predictions_by_key['dl'] = load_dl_predictions(args.dl_probs, fold_of_case)

    print("\n=== Ensemble (Radiomics-only + Deep-learning-only 확률 가중 평균) ===")
    ensemble_predictions, weight_of_fold = weighted_ensemble(
        predictions_by_key['radiomics'], predictions_by_key['dl'], Config.ENSEMBLE_WEIGHT_GRID_STEPS,
        Config.ENSEMBLE_RADIOMICS_WEIGHT)
    predictions_by_key['ensemble'] = ensemble_predictions
    pd.DataFrame([{'fold': fold, 'radiomics_weight': weight} for fold, weight in weight_of_fold.items()]
                 ).to_csv(os.path.join(output_dir, 'ensemble_weights.csv'), index=False)

    print("\n=== Gated fusion ===")
    predictions_by_key['gated_mlp'], predictions_by_key['proposed'], gated_settings = gated_predictions(
        args.gated_stage2_dir, args.features, fold_of_case, predictions_by_key['radiomics'])
    print(f"  stage 1: {gated_settings['stage1_dir']}")
    print(f"  stage 2: 입력 {gated_settings['input_set']} · C={gated_settings['C']:g}")

    label_of_key = dict(CANDIDATES)
    fold_rows = [row for key, _ in CANDIDATES
                 for row in fold_metric_rows(label_of_key[key], predictions_by_key[key])]
    fold_frame = pd.DataFrame(fold_rows)
    summary = summarize(fold_rows)
    criteria = judge(summary)

    ordered_keys = {key: predictions_by_key[key] for key, _ in CANDIDATES}
    outputs = {
        'run_settings.csv': run_settings(args, gated_settings),
        'fold_metrics.csv': fold_frame,
        'summary.csv': summary,
        'criteria.csv': criteria,
        'development_probabilities.csv': probability_rows(ordered_keys, fold_of_case),
    }
    for filename, frame in outputs.items():
        frame.to_csv(os.path.join(output_dir, filename), index=False)
        print(f"  저장: {os.path.join(output_dir, filename)} ({len(frame)} 행)")

    print("\n--- development 5-fold 요약 (mean ± sd) ---")
    print(summary.to_string(index=False))
    print("\n--- 수용 기준 판정 ---")
    print(criteria.to_string(index=False))
    print("\nC3 (Holm–Bonferroni 조정 p<0.05) 는 test 확률 위의 검정이라 여기서 판정하지 않는다.")


def main():
    args = parse_args()
    args.features = args.features or default_features_path(args.mode)
    args.dl_probs = args.dl_probs or default_dl_probs_path()
    dataset_name = os.path.basename(os.path.dirname(os.path.abspath(args.features)))
    args.gated_stage2_dir = args.gated_stage2_dir or os.path.join(Config.BASE_OUTPUT_DIR, dataset_name,
                                                                  'gated_search_modal', 'stage2')

    if not os.path.exists(args.features):
        raise FileNotFoundError(f"특징 CSV 를 찾을 수 없다: {args.features} — extract_features.py 를 먼저 돌린다")
    if args.embedding_banks and not os.path.exists(args.embedding_banks):
        raise FileNotFoundError(
            f"embedding bank 를 찾을 수 없다: {args.embedding_banks} — extract_embedding_banks.py 를 먼저 돌린다"
        )
    if not os.path.exists(args.dl_probs):
        raise FileNotFoundError(
            f"DL 팔의 development 확률을 찾을 수 없다: {args.dl_probs} — dl_cls_test.py 를 --stage development 로 먼저 돌린다"
        )

    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = args.output_dir or os.path.join(Config.BASE_OUTPUT_DIR, dataset_name,
                                                 'development_eval', timestamp)
    os.makedirs(output_dir, exist_ok=True)
    setup_logging(output_dir)

    try:
        run(args, output_dir)
    except Exception as error:
        print(f"오류 발생: {error}")
        # 이 log.txt 가 계측의 유일한 내력이라 스택이 빠지면 원인이 남지 않는다.
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        close_logging()


if __name__ == '__main__':
    main()
