"""development 322 안에서만 여섯 후보를 견주는 조절용 계측기.

학습 진입점은 development 로 fit 한 뒤 곧바로 test 83 을 평가하므로, 조절의 근거를 만들려면 test 를 안 여는 자리가 따로 있어야 한다.
여섯 후보를 DL 학습과 **같은** 5-fold 로 갈라 fold 별 세 지표를 내고 C1 · C2 를 판정한다.
test 행은 읽는 즉시 버리므로 몇 번을 돌려도 test 재관측이 아니다.
"""

import argparse
import datetime
import os
import sys
import traceback

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from gated_models.gated_feature_extractor import GatedFeatureExtractor
from gated_models.gated_pipeline import GATED_MODEL_CONFIG, GATED_RANDOM_SEED, GATED_TRAIN_CONFIG
from gated_models.gated_trainer import GatedFusionDataset, GatedFusionTrainer
from stats.metrics import CLASS_LABELS
from trainer.branches import (apply_branch_settings, build_fold_splits, dl_columns, get_branch,
                              load_features, load_fold_assignment)
from trainer.development_cv import (FOLD_METRICS, FoldPrediction, cross_validate, fit_predict_fold,
                                    fold_metric_rows, select_classifier, summarize)
from utils.logger import close_logging, setup_logging

# 표에 오르는 이름과 확률 컬럼에 쓸 짧은 키. 순서가 곧 출력 순서다.
CANDIDATES = [
    ('radiomics', 'Radiomics-only'),
    ('dl', 'Deep-learning-only'),
    ('ensemble', 'Ensemble'),
    ('concat', 'Concatenation fusion'),
    ('gated_mlp', 'Gated fusion-MLP'),
    ('gated_lasso_lr', 'Gated fusion-Lasso-LR'),
]
SINGLE_MODAL = ('Radiomics-only', 'Deep-learning-only')
FUSION = ('Ensemble', 'Concatenation fusion', 'Gated fusion-MLP', 'Gated fusion-Lasso-LR')
PROPOSED = 'Gated fusion-Lasso-LR'

FEATURES_CSV_NAME = 'features.csv'
DEVELOPMENT_PROBS_CSV_NAME = 'development.csv'


def parse_args():
    parser = argparse.ArgumentParser(description='development 322 안에서 여섯 후보를 견주는 계측기')
    parser.add_argument('--features', default=None,
                        help=f'특징 CSV (기본: {Config.EXTRACTED_FEATURES_DIR}/<모드>/<데이터셋 이름>/{FEATURES_CSV_NAME})')
    parser.add_argument('--dl-probs', default=None,
                        help=f'DL 팔의 development 확률 CSV (기본: results/<writer>/probs/{DEVELOPMENT_PROBS_CSV_NAME})')
    parser.add_argument('--fold-assignment', default=None,
                        help='development 의 fold 배정 CSV (기본: DL 가중치 디렉토리의 cls_fold_assignment.csv)')
    parser.add_argument('--mode', default=Config.CLASSIFICATION_MODE,
                        choices=Config.get_available_classification_modes())
    parser.add_argument('--output-dir', default=None,
                        help=f'기본: {Config.BASE_OUTPUT_DIR}/<데이터셋 이름>/development_eval/<타임스탬프>')
    return parser.parse_args()


def default_features_path(mode):
    dataset_name = os.path.basename(os.path.normpath(Config.BASE_DIR))
    return os.path.join(Config.EXTRACTED_FEATURES_DIR, mode, dataset_name, FEATURES_CSV_NAME)


def default_dl_probs_path():
    return os.path.join('./DL_Classification', 'results', Config.DL_COMMENT_WRITER, 'probs',
                        DEVELOPMENT_PROBS_CSV_NAME)


def load_dl_predictions(path, fold_of_case):
    """DL 팔이 남긴 development 확률을 fold 별로 가른다.

    fold 는 CSV 가 아니라 배정 CSV 를 따른다 — 두 파일이 갈리면 어느 쪽이 맞는지 결과만 보고는 가릴 수 없다.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"DL 팔의 development 확률을 찾을 수 없다: {path} — dl_cls_test.py 를 --stage development 로 먼저 돌린다"
        )

    frame = pd.read_csv(path)
    columns = [f'proba_{label}' for label in CLASS_LABELS]
    absent = [column for column in ['case_id', 'true_label_str'] + columns if column not in frame.columns]
    if absent:
        raise ValueError(f"{path}: 필요한 컬럼이 없다: {absent}")

    duplicated = frame.loc[frame['case_id'].duplicated(), 'case_id'].tolist()
    if duplicated:
        raise ValueError(f"{path}: case_id 가 {len(duplicated)}건 겹친다: {duplicated[:5]}")

    if set(frame['case_id']) != set(fold_of_case):
        only_probs = sorted(set(frame['case_id']) - set(fold_of_case))
        only_assignment = sorted(set(fold_of_case) - set(frame['case_id']))
        raise ValueError(
            f"{path}: fold 배정과 케이스가 다르다 (확률에만 {len(only_probs)}건 {only_probs[:5]}, "
            f"배정에만 {len(only_assignment)}건 {only_assignment[:5]})"
        )

    if 'fold' in frame.columns:
        recorded = dict(zip(frame['case_id'], frame['fold'].astype(int)))
        moved = sorted(case_id for case_id, fold in recorded.items() if fold != fold_of_case[case_id])
        if moved:
            raise ValueError(f"{path}: fold 가 배정과 다른 케이스가 {len(moved)}건 있다: {moved[:5]}")

    unknown = sorted(set(frame['true_label_str']) - set(CLASS_LABELS))
    if unknown:
        raise ValueError(f"{path}: 모르는 클래스가 있다: {unknown}")

    frame = frame.assign(fold=[fold_of_case[case_id] for case_id in frame['case_id']])
    predictions = []
    for fold, group in frame.groupby('fold', sort=True):
        group = group.sort_values('case_id')
        predictions.append(FoldPrediction(
            fold=int(fold),
            case_ids=np.asarray(group['case_id'], dtype=object),
            y_true=np.array([CLASS_LABELS.index(label) for label in group['true_label_str']], dtype=int),
            y_proba=group[columns].to_numpy(dtype=float)
        ))
    return predictions


def align(predictions):
    """fold 별 예측을 `case_id` 오름차순으로 맞춘 `{fold: FoldPrediction}`."""
    aligned = {}
    for prediction in predictions:
        order = np.argsort(prediction.case_ids)
        aligned[prediction.fold] = FoldPrediction(
            fold=prediction.fold,
            case_ids=prediction.case_ids[order],
            y_true=prediction.y_true[order],
            y_proba=prediction.y_proba[order]
        )
    return aligned


def average_predictions(left, right):
    """두 갈래의 확률을 케이스마다 평균낸다 — Table 2 note 의 ensemble 정의다."""
    left_by_fold = align(left)
    right_by_fold = align(right)
    if set(left_by_fold) != set(right_by_fold):
        raise ValueError(f"fold 가 다르다: {sorted(left_by_fold)} vs {sorted(right_by_fold)}")

    averaged = []
    for fold in sorted(left_by_fold):
        first, second = left_by_fold[fold], right_by_fold[fold]
        if not np.array_equal(first.case_ids, second.case_ids):
            raise ValueError(f"fold {fold}: 두 갈래의 case_id 가 다르다")
        if not np.array_equal(first.y_true, second.y_true):
            raise ValueError(f"fold {fold}: 두 갈래의 정답 라벨이 다르다")
        averaged.append(FoldPrediction(fold, first.case_ids, first.y_true,
                                       (first.y_proba + second.y_proba) / 2.0))
    return averaged


def gated_predictions(development_df, fold_of_case, output_dir):
    """gated stage 1 을 fold 마다 학습해 GatedMLP 와 Lasso-LR 의 held-out 예측을 낸다.

    조기 종료는 DL 팔과 같게 그 fold 의 held-out 을 검증으로 쓴다 — 여섯 갈래가 같은 조건이어야 fold 별 성적을 견줄 수 있다.
    fold 마다 stage 2 의 fused feature 가 달라지므로 스케일러도 그 fold 의 train 으로 다시 맞춘 뒤 추출한다.
    """
    gated_dir = os.path.join(output_dir, 'gated')
    os.makedirs(gated_dir, exist_ok=True)

    trainer = GatedFusionTrainer(
        model_config=dict(GATED_MODEL_CONFIG),
        train_config=dict(GATED_TRAIN_CONFIG),
        output_dir=gated_dir,
        random_seed=GATED_RANDOM_SEED
    )
    fold_results = trainer.train_with_cv(development_df, fold_of_case)

    data = trainer.prepare_data(development_df)
    case_ids = np.asarray(development_df['case_id'], dtype=object)
    splits = build_fold_splits(development_df, fold_of_case)

    mlp_predictions = []
    lasso_lr_predictions = []
    for fold, (train_idx, val_idx) in splits:
        model_path = os.path.join(gated_dir, f'fold_{fold}_best_model.pth')
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"fold {fold} 의 stage 1 체크포인트가 없다: {model_path}")

        trainer.fit_scalers(data['X_radiomics'][train_idx], data['X_dl'][train_idx], fold)
        X_rad_val, X_dl_val = trainer.apply_scalers(data['X_radiomics'][val_idx], data['X_dl'][val_idx])

        val_loader = DataLoader(
            GatedFusionDataset(X_rad_val, X_dl_val, data['y'][val_idx]),
            batch_size=GATED_TRAIN_CONFIG['batch_size'],
            shuffle=False,
            num_workers=4
        )
        stage1 = trainer.evaluate_final_performance(val_loader, model_path, fold)
        if stage1 is None:
            raise RuntimeError(f"fold {fold}: stage 1 모델로 검증 fold 를 평가하지 못했다")

        mlp_predictions.append(FoldPrediction(
            fold=fold,
            case_ids=case_ids[val_idx],
            y_true=data['y'][val_idx],
            y_proba=stage1['probabilities']
        ))

        extractor = GatedFeatureExtractor(
            model_path=model_path,
            model_config=trainer.model_config,
            scaler_radiomics=trainer.scaler_radiomics,
            scaler_dl=trainer.scaler_dl
        )
        fused_df = extractor.extract_features_from_dataframe(development_df, use_fitted_scaler=True)
        fused_df = fused_df.drop(columns=['data_source'], errors='ignore').set_index('case_id')

        stage2 = fit_predict_fold(fused_df.iloc[train_idx], fused_df.iloc[val_idx],
                                  list(get_branch('gated').classifiers), fold)
        lasso_lr_predictions.append(stage2['LR'])

    return mlp_predictions, lasso_lr_predictions, fold_results


def probability_rows(predictions_by_key, fold_of_case):
    """후보마다의 held-out 확률을 케이스 한 행으로 모은다. RUN_LOG 항목의 근거가 이 파일이다."""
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

    selections = []
    predictions_by_key = {}

    for key, frame in (('radiomics', radiomics_df), ('concat', development_df)):
        spec = get_branch(key)
        apply_branch_settings(spec, args.mode)
        print(f"\n=== {spec.label} (후보 {list(spec.classifiers)}) ===")
        candidate_predictions = cross_validate(frame, fold_of_case, list(spec.classifiers))

        rows = [row for name in spec.classifiers for row in fold_metric_rows(name, candidate_predictions[name])]
        selected = select_classifier(rows, list(spec.classifiers))
        for row in rows:
            selections.append({'branch': spec.label, **row, 'selected': row['model'] == selected})
        print(f"  선택된 분류기: {selected}")
        predictions_by_key[key] = candidate_predictions[selected]

    print("\n=== Deep-learning-only ===")
    predictions_by_key['dl'] = load_dl_predictions(args.dl_probs, fold_of_case)

    print("\n=== Ensemble (Radiomics-only + Deep-learning-only 확률 평균) ===")
    predictions_by_key['ensemble'] = average_predictions(predictions_by_key['radiomics'], predictions_by_key['dl'])

    print("\n=== Gated fusion ===")
    apply_branch_settings(get_branch('gated'), args.mode)
    mlp_predictions, lasso_lr_predictions, fold_results = gated_predictions(
        development_df, fold_of_case, output_dir)
    predictions_by_key['gated_mlp'] = mlp_predictions
    predictions_by_key['gated_lasso_lr'] = lasso_lr_predictions
    pd.DataFrame(fold_results).to_csv(os.path.join(output_dir, 'gated_fold_best_epochs.csv'), index=False)

    label_of_key = dict(CANDIDATES)
    fold_rows = [row for key, _ in CANDIDATES
                 for row in fold_metric_rows(label_of_key[key], predictions_by_key[key])]
    fold_frame = pd.DataFrame(fold_rows)
    summary = summarize(fold_rows)
    criteria = judge(summary)

    ordered_keys = {key: predictions_by_key[key] for key, _ in CANDIDATES}
    outputs = {
        'fold_metrics.csv': fold_frame,
        'summary.csv': summary,
        'classifier_selection.csv': pd.DataFrame(selections),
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

    if not os.path.exists(args.features):
        raise FileNotFoundError(f"특징 CSV 를 찾을 수 없다: {args.features} — extract_features.py 를 먼저 돌린다")
    # 두 번의 5-fold 를 다 돌고 나서 걸리면 그 학습이 통째로 버려진다.
    if not os.path.exists(args.dl_probs):
        raise FileNotFoundError(
            f"DL 팔의 development 확률을 찾을 수 없다: {args.dl_probs} — dl_cls_test.py 를 --stage development 로 먼저 돌린다"
        )

    dataset_name = os.path.basename(os.path.dirname(os.path.abspath(args.features)))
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
