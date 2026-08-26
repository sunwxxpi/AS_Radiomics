"""갈래 하나를 골라 이미 뽑아 둔 특징 CSV 로 학습·평가한다.

`main.py` 는 추출부터 도는 종전 경로 그대로 두고, 갈래 수만큼 추출이 반복되지 않게 이 진입점이 CSV 를 입력으로 받는다.
갈래 이름 하나가 `FEATURE_SELECTION_METHOD` 와 융합 방식·분류기 후보를 다 정하므로 실행 사이에 `config.py` 를 손으로 고칠 일이 없다.
Radiomics-only 와 Concatenation fusion 의 분류기는 development 5-fold 로 고르고 그 근거를 CSV 로 남긴다 — test 는 고른 뒤에만 연다.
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
from data.preprocessor import DataPreprocessor
from gated_models import run_gated_fusion_analysis
from trainer.branches import (apply_branch_settings, branch_names, check_input_dimension,
                              default_features_path, get_branch, load_features, load_fold_assignment,
                              split_by_source)
from trainer.development_cv import (cross_validate, fold_metric_rows, load_dl_predictions, pooled,
                                    select_classifier, summarize)
from trainer.train import ModelTrainer
from utils.data_splitter import DataSplitter
from utils.ensemble import choose_radiomics_weight, run_ensemble_for_fold
from utils.file_handler import FileHandler
from utils.logger import close_logging, setup_logging
from utils.plotter import ResultPlotter

SELECTION_CSV_NAME = 'classifier_selection.csv'
SELECTION_SUMMARY_CSV_NAME = 'classifier_selection_summary.csv'
ENSEMBLE_WEIGHT_CSV_NAME = 'ensemble_weight.csv'
RUN_SETTINGS_CSV_NAME = 'run_settings.csv'


def parse_args():
    parser = argparse.ArgumentParser(description='갈래 하나를 특징 CSV 로 학습·평가')
    parser.add_argument('--branch', required=True, choices=branch_names(),
                        help='radiomics: Radiomics-only, concat: Concatenation fusion, '
                             'gated: Gated fusion (MLP 와 Lasso-LR 두 행), ensemble: 확률 soft voting')
    parser.add_argument('--features', default=None,
                        help=f'특징 CSV (기본: {default_features_path(Config.CLASSIFICATION_MODE)})')
    parser.add_argument('--mode', default=Config.CLASSIFICATION_MODE,
                        choices=Config.get_available_classification_modes())
    parser.add_argument('--output-dir', default=None,
                        help=f'기본: {Config.BASE_OUTPUT_DIR}/<데이터셋 이름>/<갈래>/<타임스탬프>')
    parser.add_argument('--fold-assignment', default=None,
                        help='development 의 fold 배정 CSV (기본: DL 가중치 디렉토리의 cls_fold_assignment.csv)')
    parser.add_argument('--dl-probs', default=None,
                        help='ensemble 이 짝지을 DL test 확률 CSV (기본: refit 것)')
    parser.add_argument('--dl-development-probs', default=None,
                        help='ensemble 가중치를 고를 DL development 확률 CSV (기본: development 것)')
    return parser.parse_args()


def default_dl_probs_path(name='refit.csv'):
    return os.path.join(dl_probs_dir(Config.DL_COMMENT_WRITER), name)


def write_run_settings(args, spec, features_path, dl_probs_path, dl_development_probs_path, output_dir):
    """이 실행이 무엇으로 돈 것인지 한 행으로. 갈래 이름은 정칙화도 stage 2 입력도 설명하지 않는다."""
    pd.DataFrame([{
        'branch': spec.name,
        'features': features_path,
        'mode': args.mode,
        'fold_assignment': args.fold_assignment or '',
        'feature_selection': spec.feature_selection,
        'lr_c': spec.lr_c,
        'lr_class_weight': spec.lr_class_weight or '',
        'gated_stage2_input': spec.stage2_input if spec.use_gated_fusion else '',
        'dl_probs': dl_probs_path if spec.use_ensemble else '',
        'dl_development_probs': dl_development_probs_path if spec.use_ensemble else '',
        'ensemble_radiomics_weight': ('' if Config.ENSEMBLE_RADIOMICS_WEIGHT is None
                                      else Config.ENSEMBLE_RADIOMICS_WEIGHT),
    }]).to_csv(os.path.join(output_dir, RUN_SETTINGS_CSV_NAME), index=False)


def resolve_output_dir(branch, dataset_name):
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    return os.path.join(Config.BASE_OUTPUT_DIR, dataset_name, branch, timestamp)


def choose_classifier(development_df, fold_of_case, spec, output_dir):
    """development 5-fold 로 후보 중 macro-AUROC 가 가장 높은 분류기를 고르고 근거를 남긴다.

    test 를 열기 전에 도는 유일한 선택 단계다 — 여기서 안 고르면 표를 채울 방법이 test 를 보고 고르는 것밖에 없다.
    """
    print(f"\n--- 분류기 선택 (development {len(development_df)} · 후보 {list(spec.classifiers)}) ---")
    predictions = cross_validate(development_df, fold_of_case, list(spec.classifiers))

    rows = [row for name in spec.classifiers for row in fold_metric_rows(name, predictions[name])]
    selected = select_classifier(rows, list(spec.classifiers))

    fold_frame = pd.DataFrame(rows)
    fold_frame['selected'] = fold_frame['model'] == selected
    fold_frame.to_csv(os.path.join(output_dir, SELECTION_CSV_NAME), index=False)

    summary = summarize(rows)
    summary['selected'] = summary['model'] == selected
    summary.to_csv(os.path.join(output_dir, SELECTION_SUMMARY_CSV_NAME), index=False)

    print("\n  development 5-fold 요약 (mean ± sd)")
    print(summary.to_string(index=False))
    print(f"\n  선택된 분류기: {selected}")
    return selected, predictions[selected]


def resolve_ensemble_weight(radiomics_predictions, fold_of_case, dl_development_probs_path, output_dir):
    """radiomics 확률에 줄 가중치를 development 의 held-out 확률에서 고른다.

    test 확률로 고르면 그 뒤의 test 평가가 held-out 이 아니게 되므로, 여는 자리를 development 로 못박아 둔다.
    """
    if Config.ENSEMBLE_RADIOMICS_WEIGHT is not None:
        weight = float(Config.ENSEMBLE_RADIOMICS_WEIGHT)
        # 여기서 안 보면 학습과 test 추론을 다 마친 뒤 앙상블 단계에서 터진다.
        if not 0.0 <= weight <= 1.0:
            raise ValueError(f"ENSEMBLE_RADIOMICS_WEIGHT 가 {weight} 다 — 0 과 1 사이여야 한다")
        print(f"\n--- Ensemble 가중치: {weight:.2f} (Config 에 박아 둔 값) ---")
    else:
        case_ids, _, y_true, radiomics_proba = pooled(radiomics_predictions)
        dl_case_ids, _, dl_y_true, dl_proba = pooled(load_dl_predictions(dl_development_probs_path, fold_of_case))
        if not np.array_equal(case_ids, dl_case_ids):
            raise RuntimeError("radiomics 와 DL 의 development 케이스가 다르다")
        if not np.array_equal(y_true, dl_y_true):
            raise RuntimeError("radiomics 와 DL 의 development 정답 라벨이 다르다")
        weight = choose_radiomics_weight(radiomics_proba, dl_proba, y_true, Config.ENSEMBLE_WEIGHT_GRID_STEPS)
        print(f"\n--- Ensemble 가중치: radiomics {weight:.2f} / DL {1.0 - weight:.2f} "
              f"(development {len(y_true)}행의 held-out 확률에서 고름) ---")

    pd.DataFrame([{'radiomics_weight': weight, 'dl_weight': 1.0 - weight}]).to_csv(
        os.path.join(output_dir, ENSEMBLE_WEIGHT_CSV_NAME), index=False)
    return weight


def run_flat_branch(features_df, spec, mode, output_dir, dl_probs_path, radiomics_weights=None):
    """gated 가 아닌 갈래 — 특징을 그대로 분류기에 넣고 test 를 평가한다."""
    indexed = features_df.set_index('case_id')

    print(f"\n--- {spec.label} 데이터 분할 ---")
    train_df, test_df = DataSplitter().split_data(indexed, mode)

    file_handler = FileHandler(output_dir, Config.FEATURE_SELECTION_METHOD)
    file_handler.save_features_to_csv(indexed, 'radiomics_features_all.csv', spec.label)
    file_handler.save_split_data(train_df, test_df, 'radiomics_features', mode)

    print(f"\n--- {spec.label} 데이터 전처리 ---")
    preprocessor = DataPreprocessor(Config)
    processed = preprocessor.prepare_data(train_df, test_df)
    check_input_dimension(processed['x_train'], spec)
    if len(processed['y_val']) != len(test_df):
        raise RuntimeError(f"test {len(test_df)}행 중 {len(processed['y_val'])}행만 인코딩됐다 — "
                           f"인코딩이 막히면 평가를 건너뛴 채 빈 표가 남는다")

    if Config.FEATURE_SELECTION_METHOD == 'lasso':
        lasso_analysis = preprocessor.get_lasso_analysis()
        if lasso_analysis is not None:
            file_handler.save_lasso_analysis(lasso_analysis, 'lasso_feature_analysis.csv')

    print(f"\n--- {spec.label} 모델 학습 및 평가 ---")
    trainer = ModelTrainer(Config, preprocessor.label_encoder)
    results, prediction_results = trainer.train_and_evaluate(
        processed['x_train'], processed['y_train'], processed['x_val'], processed['y_val']
    )

    print(f"\n--- {spec.label} 결과 저장 ---")
    plotter = ResultPlotter(output_dir, preprocessor.label_encoder)
    plotter.plot_all_results(Config.FEATURE_SELECTION_METHOD, trainer.trained_models, prediction_results, results)
    file_handler.save_prediction_results(prediction_results, 'test_cases_prediction_results.csv')
    file_handler.save_model_summary(results, 'model_validation_summary.csv')

    if spec.use_ensemble:
        print(f"\n--- {spec.label} Soft Voting Ensemble ---")
        run_ensemble_for_fold(
            fold=spec.name,
            dl_probs_path=dl_probs_path,
            radiomics_results_dir=output_dir,
            classification_mode=mode,
            models=Config.CLASSIFICATION_MODELS,
            feature_selection_method=Config.FEATURE_SELECTION_METHOD,
            radiomics_weights=radiomics_weights
        )
        print(f"  결과: {os.path.join(output_dir, 'ensemble', f'ensemble_results_fold_{spec.name}.csv')}")


def main():
    args = parse_args()
    spec = get_branch(args.branch)

    features_path = args.features or default_features_path(args.mode)
    dl_probs_path = args.dl_probs or default_dl_probs_path()
    dl_development_probs_path = args.dl_development_probs or default_dl_probs_path('development.csv')
    dataset_name = os.path.basename(os.path.dirname(os.path.abspath(features_path)))

    if not os.path.exists(features_path):
        # 출력 디렉토리를 만들기 전에 막는다 — 뒤에서 걸리면 빈 실행 디렉토리만 남는다.
        raise FileNotFoundError(f"특징 CSV 를 찾을 수 없다: {features_path} — extract_features.py 를 먼저 돌린다")
    if spec.use_ensemble and not os.path.exists(dl_probs_path):
        raise FileNotFoundError(f"DL test 확률을 찾을 수 없다: {dl_probs_path} — dl_cls_test.py 를 먼저 돌린다")
    # 가중치를 test 확률로 고르면 held-out 평가가 아니게 되므로, development 확률이 없으면 여기서 멈춘다.
    if spec.use_ensemble and Config.ENSEMBLE_RADIOMICS_WEIGHT is None and not os.path.exists(dl_development_probs_path):
        raise FileNotFoundError(f"DL development 확률을 찾을 수 없다: {dl_development_probs_path} — "
                                "dl_cls_test.py 를 --stage development 로 먼저 돌린다")

    output_dir = args.output_dir or resolve_output_dir(spec.name, dataset_name)
    os.makedirs(output_dir, exist_ok=True)
    setup_logging(output_dir)

    try:
        print(f"--- {spec.label} 갈래 시작 ---")
        apply_branch_settings(spec, args.mode)
        Config.print_config_summary()
        print(f"  갈래: {spec.name} ({spec.label})")
        print(f"  출력: {output_dir}")

        write_run_settings(args, spec, features_path, dl_probs_path, dl_development_probs_path, output_dir)
        features_df = load_features(features_path, spec)
        development_df, _ = split_by_source(features_df)
        fold_of_case = load_fold_assignment(args.fold_assignment)

        radiomics_weights = None
        if spec.select_classifier:
            selected, selected_predictions = choose_classifier(development_df, fold_of_case, spec, output_dir)
            Config.CLASSIFICATION_MODELS = [selected]
            if spec.use_ensemble:
                weight = resolve_ensemble_weight(selected_predictions, fold_of_case,
                                                 dl_development_probs_path, output_dir)
                radiomics_weights = {selected: weight}
        else:
            print(f"\n  분류기는 구조로 정해져 있어 고르지 않는다: {list(spec.classifiers)}")

        if spec.use_gated_fusion:
            run_gated_fusion_analysis(features_df, args.mode, output_dir, fold_of_case)
        else:
            run_flat_branch(features_df, spec, args.mode, output_dir, dl_probs_path, radiomics_weights)

        print(f"\n--- {spec.label} 갈래 완료: {output_dir} ---")

    except Exception as error:
        print(f"오류 발생: {error}")
        # 이 log.txt 가 실행의 유일한 내력이라 스택이 빠지면 원인이 남지 않는다.
        traceback.print_exc(file=sys.stdout)
        raise

    finally:
        close_logging()


if __name__ == '__main__':
    main()
