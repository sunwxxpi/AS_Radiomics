import os
import pandas as pd
import numpy as np
from config import Config
from data.preprocessor import DataPreprocessor
from utils.data_splitter import DataSplitter
from utils.plotter import ResultPlotter
from utils.file_handler import FileHandler
from trainer.train import ModelTrainer
from DL_Classification.dl_cls_rules import refit_end_epoch
from gated_models.gated_trainer import GatedFusionTrainer
from gated_models.gated_feature_extractor import GatedFeatureExtractor
from trainer.branches import get_branch

# stage 1 의 5-fold 는 조기 종료 epoch 을 정하려고 도는 것이고, 표에 오르는 한 벌은 development 전체로 다시 학습한 이 모델이다.
REFIT_TAG = 'refit'

# stage 1 의 구조와 학습 하이퍼파라미터. development 계측기도 같은 값을 써야 계측한 성적이 실제 실행을 설명한다.
GATED_MODEL_CONFIG = {
    'radiomics_dim': None,  # 자동 추출
    'dl_dim': None,  # 자동 추출
    'num_classes': None,  # 자동 추출
    'fusion_dim': None,  # radiomics_dim + dl_dim 사용
    'hidden_dims': [256, 128],
    'dropout': 0.3
}

GATED_TRAIN_CONFIG = {
    'learning_rate': 1e-4,
    'weight_decay': 1e-2,
    'min_lr': 1e-6,
    'batch_size': 16,
    'epochs': 100,
    'patience': 50
}

GATED_RANDOM_SEED = 50


def _drop_stale_rows(summary_df, current_models):
    """이전 실행이 남긴 행을 요약 CSV 에서 걸러낸다.

    출력 디렉토리를 재사용하면 옛 후보 이름의 행이 그대로 살아남아 이번 실행의 행과 섞인다.
    """
    stale_models = [name for name in summary_df.index if name not in current_models]
    if stale_models:
        print(f"  이전 실행의 행 제거: {', '.join(str(name) for name in stale_models)}")
    return summary_df.drop(index=stale_models)


def run_gated_fusion_analysis(combined_features_df, mode, output_dir, fold_of_case):
    """Gated Fusion 갈래를 한 벌 낸다.

    stage 1 은 DL 팔의 fold 배정으로 5-fold 를 돈 뒤 best epoch 의 중앙값으로 development 전체를 다시 학습하고,
    test 추론과 fused feature 추출은 그 refit 모델 하나로 한다 — fold 하나를 골라 쓰면 그 모델만 development 의 4/5 를 본 채 표에 오른다.

    Args:
        combined_features_df (pd.DataFrame): development + test 의 radiomics + DL features
        mode (str): 분류 모드
        output_dir (str): 출력 디렉토리
        fold_of_case (dict): `case_id → fold`. stage 1 의 5-fold 가 이 배정을 그대로 쓴다
    """
    print("\n  [Gated Fusion] stage 1 학습 중...")

    # stage 2 의 분류기와 특징 선택은 갈래가 정한다. 전역 설정을 그대로 두면 main.py 로 들어온 실행이 후보 셋을 다 학습해 표에 네 행을 올린다.
    spec = get_branch('gated')
    Config.CLASSIFICATION_MODELS = list(spec.classifiers)
    Config.FEATURE_SELECTION_METHOD = spec.feature_selection

    # 요약 CSV 의 행 이름이자 정렬 순서다.
    current_models = ['GatedMLP'] + list(spec.classifiers)

    if 'data_source' not in combined_features_df.columns:
        raise ValueError("data_source 컬럼이 없어 development 와 test 를 가를 수 없다")

    train_features_df = combined_features_df[combined_features_df['data_source'] == 'train'].copy()
    test_features_df = combined_features_df[combined_features_df['data_source'] == 'val'].copy()
    print(f"  development: {len(train_features_df)} 샘플")
    print(f"  test: {len(test_features_df)} 샘플")

    if test_features_df.empty:
        raise ValueError("test 행이 없어 held-out 평가를 할 수 없다")

    # 학습이 자동 항목을 채워 넣으므로 사본을 넘긴다.
    model_config = dict(GATED_MODEL_CONFIG)
    train_config = dict(GATED_TRAIN_CONFIG)

    gated_trainer = GatedFusionTrainer(
        model_config=model_config,
        train_config=train_config,
        output_dir=output_dir,
        random_seed=GATED_RANDOM_SEED
    )

    fold_results = gated_trainer.train_with_cv(train_features_df, fold_of_case)
    best_epochs = [result['best_epoch'] for result in fold_results]
    end_epoch = refit_end_epoch(best_epochs)

    fold_summary = pd.DataFrame(fold_results)
    fold_summary['refit_end_epoch'] = end_epoch
    fold_summary.to_csv(os.path.join(output_dir, 'gated_fold_best_epochs.csv'), index=False)
    print(f"\n  [Gated Fusion] fold best epochs {best_epochs} → refit 종료 epoch {end_epoch}")

    gated_model_path = gated_trainer.refit(train_features_df, end_epoch)
    print(f"  [Gated Fusion] refit 완료: {gated_model_path}")

    # 아래 test 추론과 특징 추출은 refit 체크포인트를 쓰므로 스케일러도 refit 것이어야 한다.
    if gated_trainer.fitted_on != REFIT_TAG:
        raise ValueError(f"스케일러가 {gated_trainer.fitted_on} 것인데 refit 모델을 씁니다.")

    from gated_models.gated_trainer import GatedFusionDataset
    from torch.utils.data import DataLoader
    from sklearn.metrics import roc_auc_score, average_precision_score
    from sklearn.preprocessing import label_binarize, LabelEncoder

    # ======================================================================
    # Test Set 평가 (imagesVal, data_source='val')
    # ======================================================================
    print(f"\n  [Gated Fusion] Test Set 평가 중...")

    # Test 데이터 전처리 - refit 이 development 전체로 맞춘 통계로만 정규화한다
    test_data = gated_trainer.prepare_data(test_features_df, fit=False)
    X_rad_test, X_dl_test = gated_trainer.apply_scalers(test_data['X_radiomics'], test_data['X_dl'])
    y_test = test_data['y']

    test_dataset = GatedFusionDataset(X_rad_test, X_dl_test, y_test)
    test_loader = DataLoader(
        test_dataset,
        batch_size=train_config['batch_size'],
        shuffle=False,
        num_workers=4
    )

    test_results = gated_trainer.evaluate_final_performance(test_loader, gated_model_path, REFIT_TAG)
    if test_results is None:
        raise RuntimeError(f"refit 모델로 test 를 평가하지 못했다: {gated_model_path}")

    # AUC와 AP 계산
    y_true = test_results['labels']
    y_proba = test_results['probabilities']
    n_classes = len(test_results['class_names'])

    if n_classes == 2:
        # Binary classification
        auc_score = roc_auc_score(y_true, y_proba[:, 1])
        ap_score = average_precision_score(y_true, y_proba[:, 1])
    else:
        # Multi-class classification (macro average)
        y_true_bin = label_binarize(y_true, classes=range(n_classes))
        auc_score = roc_auc_score(y_true_bin, y_proba, average='macro', multi_class='ovr')
        ap_score = average_precision_score(y_true_bin, y_proba, average='macro')

    # gated 헤드 결과를 model_validation_summary.csv에 병합
    gated_mlp_results = {
        'GatedMLP': {
            'Accuracy': test_results['accuracy'],
            'F1': test_results['f1_macro'],
            'AUC': auc_score,
            'AP': ap_score
        }
    }

    # 기존 파일이 있으면 읽어서 병합
    summary_path = os.path.join(output_dir, 'model_validation_summary.csv')
    if os.path.exists(summary_path):
        existing_df = pd.read_csv(summary_path, index_col='Model')
        existing_df = _drop_stale_rows(existing_df, current_models)
        gated_mlp_df = pd.DataFrame(gated_mlp_results).T
        gated_mlp_df.index.name = 'Model'
        combined_df = pd.concat([existing_df, gated_mlp_df])
        combined_df = combined_df[~combined_df.index.duplicated(keep='last')]
        combined_df = combined_df.reindex([m for m in current_models if m in combined_df.index])
        combined_df.to_csv(summary_path)
        print(f"  GatedMLP 결과를 model_validation_summary.csv에 병합: {summary_path}")
    else:
        # 기존 파일이 없으면 새로 생성
        file_handler = FileHandler(output_dir, 'gated_fusion')
        file_handler.save_model_summary(gated_mlp_results, 'model_validation_summary.csv')
        print(f"  GatedMLP 결과를 model_validation_summary.csv에 저장: {summary_path}")

    # Confusion Matrix 이미지 생성 (CSV 파일은 생성하지 않음)
    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(test_results['class_names'])

    plotter = ResultPlotter(output_dir, label_encoder)

    # metrics 딕셔너리 생성 (plotter가 필요로 하는 형식)
    metrics = {
        'Accuracy': test_results['accuracy'],
        'F1': test_results['f1_macro'],
        'AUC': auc_score,
        'AP': ap_score,
        'Confusion Matrix': test_results['confusion_matrix']
    }

    plotter._plot_confusion_matrix('gated_fusion', 'GatedMLP', test_results['confusion_matrix'], metrics)
    print(f"  Confusion Matrix 이미지 생성: {os.path.join(output_dir, 'GatedMLP_confusion_matrix.png')}")

    # Predictions 저장 (예측 확률 포함). loader 가 shuffle=False 라 행 순서가 test_features_df 그대로다.
    pred_df = pd.DataFrame({
        'case_id': test_features_df['case_id'].tolist(),
        'true_label': [test_results['class_names'][i] for i in test_results['labels']],
        'predicted_label': [test_results['class_names'][i] for i in test_results['predictions']]
    })

    # Probabilities 추가
    for i, class_name in enumerate(test_results['class_names']):
        pred_df[f'prob_{class_name}'] = test_results['probabilities'][:, i]

    pred_path = os.path.join(output_dir, 'gated_fusion_predictions.csv')
    pred_df.to_csv(pred_path, index=False)
    print(f"  예측 결과 저장: {pred_path}")

    print(f"\n  [Gated Fusion] Test Set 평가 완료!")

    # 학습된 Gated Fusion으로 fused features 추출
    print(f"\n  [Gated Fusion] Fused Features 추출 중...")

    # train+test 를 한 번에 넘기므로 refit 이 development 로 맞춘 스케일러를 그대로 써야 test 통계가 섞이지 않는다.
    gated_extractor = GatedFeatureExtractor(
        model_path=gated_model_path,
        model_config=model_config,
        scaler_radiomics=gated_trainer.scaler_radiomics,
        scaler_dl=gated_trainer.scaler_dl,
        feature_source=spec.stage2_input
    )
    print(f"  [Gated Fusion] stage 2 입력: {spec.stage2_input} · 특징 선택 {spec.feature_selection}")

    fused_features_df = gated_extractor.extract_features_from_dataframe(
        combined_features_df,
        use_fitted_scaler=True
    )

    print(f"  [Gated Fusion] Fused Features 추출 완료: {fused_features_df.shape}")

    # Fused features로 전통적 ML 분류기 학습
    print(f"\n  [Gated Fusion] stage 2 분류기 학습 중...")

    # case_id를 인덱스로 변환
    if 'case_id' in fused_features_df.columns:
        fused_features_df_processed = fused_features_df.set_index('case_id')
    else:
        fused_features_df_processed = fused_features_df.copy()

    # 1. 데이터 분할
    print(f"\n  --- Gated Fusion 데이터 분할 ---")
    data_splitter = DataSplitter()
    train_fused_df, val_fused_df = data_splitter.split_data(fused_features_df_processed, mode)

    # 2. 특징 및 분할 정보 저장
    print(f"\n  --- Gated Fusion 특징 및 분할 정보 저장 ---")
    file_handler = FileHandler(output_dir, 'gated_fusion')

    # 전체 데이터셋 저장
    file_handler.save_features_to_csv(fused_features_df, 'gated_fused_features_all.csv', "전체 (Gated Fusion)")

    # 분할된 데이터셋 저장
    file_handler.save_split_data(train_fused_df, val_fused_df, 'gated_fused_features', mode)

    # 3. 데이터 전처리
    print(f"\n  --- Gated Fusion 데이터 전처리 ---")
    preprocessor = DataPreprocessor(Config)
    processed_data = preprocessor.prepare_data(train_fused_df, val_fused_df)

    # LASSO 분석 결과 저장
    if Config.FEATURE_SELECTION_METHOD == 'lasso':
        lasso_analysis = preprocessor.get_lasso_analysis()
        if lasso_analysis is not None:
            file_handler.save_lasso_analysis(lasso_analysis, 'lasso_feature_analysis.csv')

    # 4. 모델 학습 및 평가
    print(f"\n  --- Gated Fusion 모델 학습 및 평가 ---")
    trainer = ModelTrainer(Config, preprocessor.label_encoder)
    results, prediction_results = trainer.train_and_evaluate(
        processed_data['x_train'], processed_data['y_train'],
        processed_data['x_val'], processed_data['y_val']
    )

    # 5. 결과 시각화
    print(f"\n  --- Gated Fusion 결과 시각화 ---")
    plotter = ResultPlotter(output_dir, preprocessor.label_encoder)
    plotter.plot_all_results('gated_fusion', trainer.trained_models, prediction_results, results)

    # 6. 결과 저장
    print(f"\n  --- Gated Fusion 결과 저장 ---")
    file_handler.save_prediction_results(prediction_results, 'test_cases_prediction_results.csv')

    # ML 분류기 결과를 기존 model_validation_summary.csv에 병합
    if os.path.exists(summary_path):
        # 기존 파일 읽기 (GatedMLP 포함)
        existing_df = pd.read_csv(summary_path, index_col='Model')
        existing_df = _drop_stale_rows(existing_df, current_models)

        # ML 분류기 결과 추가
        ml_df = pd.DataFrame({
            model_name: {
                'Accuracy': res.get('Accuracy', float('nan')),
                'F1': res.get('F1', float('nan')),
                'AUC': res.get('AUC', float('nan')),
                'AP': res.get('AP', float('nan'))
            } for model_name, res in results.items() if isinstance(res, dict)
        }).T
        ml_df.index.name = 'Model'

        combined_df = pd.concat([existing_df, ml_df])
        # 중복 제거 (같은 모델이 있으면 나중 것 사용)
        combined_df = combined_df[~combined_df.index.duplicated(keep='last')]

        # 원하는 순서로 정렬
        combined_df = combined_df.reindex([m for m in current_models if m in combined_df.index])

        # 학습이 행을 통째로 못 내면 GatedMLP 한 줄짜리 요약이 정상 종료로 남는다.
        absent = [name for name in current_models if name not in combined_df.index]
        if absent:
            raise RuntimeError(f"model_validation_summary.csv 에 이번 실행의 행이 없다: {', '.join(absent)}")

        combined_df.to_csv(summary_path)
        print(f"  ML 분류기 결과를 model_validation_summary.csv에 병합: {summary_path}")
    else:
        # 기존 파일이 없으면 그냥 저장
        file_handler.save_model_summary(results, 'model_validation_summary.csv')

    print("  Gated Fusion 분석 완료!")
    return {'fold_results': fold_results, 'refit_end_epoch': end_epoch,
            'model_path': gated_model_path, 'trainer': gated_trainer}
