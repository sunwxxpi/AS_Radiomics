import os
import random
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report
from tqdm import tqdm
from gated_models.gated_model import GatedFusionClassifier
from trainer.branches import build_fold_splits, select_folds


def refit_end_epoch(best_epochs):
    """fold 별 best epoch 의 중앙값. DL 팔이 refit 종료 epoch 을 정하는 방식과 같다.

    평균이 아닌 이유는 분포가 한쪽으로 늘어지기 때문이고, fold 수가 짝수면 중앙값이 정수가 아니므로 내림한다.
    """
    if len(best_epochs) == 0:
        raise ValueError("best epoch 이 하나도 없어 refit 종료 epoch 을 정할 수 없다")

    return int(np.median(best_epochs))


def set_seed(seed=42):
    """완전한 재현성을 위한 모든 random seed 고정"""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    

def calculate_class_weights(data_loader, num_classes):
    """학습 데이터셋의 클래스별 분포를 기반으로 가중치를 자동 계산

    Args:
        data_loader (DataLoader): 학습 데이터 로더
        num_classes (int): 클래스 개수

    Returns:
        torch.Tensor: 클래스별 가중치
    """
    class_counts = torch.zeros(num_classes)

    # 전체 데이터에서 클래스별 개수 계산
    for batch in data_loader:
        labels = batch['label']
        for label in labels:
            class_counts[label] += 1

    # 역가중치 계산 (전체 샘플 수 / (클래스 수 × 클래스별 샘플 수))
    total_samples = class_counts.sum()
    weights = total_samples / (num_classes * class_counts)

    # 가중치가 inf가 되는 경우 방지
    weights = torch.where(class_counts == 0, torch.tensor(1.0), weights)

    return weights


class GatedFusionDataset(Dataset):
    """Radiomics + DL Features Dataset"""

    def __init__(self, radiomics_features, dl_features, labels):
        """
        Args:
            radiomics_features (np.ndarray): [N, radiomics_dim]
            dl_features (np.ndarray): [N, dl_dim]
            labels (np.ndarray): [N]
        """
        self.radiomics_features = torch.FloatTensor(radiomics_features)
        self.dl_features = torch.FloatTensor(dl_features)
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            'radiomics': self.radiomics_features[idx],
            'dl': self.dl_features[idx],
            'label': self.labels[idx]
        }


class GatedFusionTrainer:
    """Gated Fusion Model 학습 클래스

    Args:
        model_config (dict): 모델 설정
        train_config (dict): 학습 설정
        output_dir (str): 결과 저장 디렉토리
    """

    def __init__(self, model_config, train_config, output_dir, random_seed=42):
        self.model_config = model_config
        self.train_config = train_config
        self.output_dir = output_dir
        self.random_seed = random_seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        os.makedirs(output_dir, exist_ok=True)

        self.scaler_radiomics = StandardScaler()
        self.scaler_dl = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.radiomics_cols = None
        self.dl_cols = None
        self.fitted_on = None

        # Random seed 고정
        set_seed(self.random_seed)

        self._setup_logging()

    def _setup_logging(self):
        """로깅 설정 (fold별 독립적인 로거)"""
        log_file = os.path.join(self.output_dir, 'gated_training.log')

        # 기존 핸들러 제거 (fold별 독립 로깅)
        logger = logging.getLogger(f'gated_trainer_{self.output_dir}')
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        # 아래 두 핸들러가 직접 내보내므로 root 로 올리면 같은 줄이 두 번 찍힌다.
        logger.propagate = False

        # 포매터 설정
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

        # 파일 핸들러
        file_handler = logging.FileHandler(log_file, mode='w')  # 덮어쓰기 모드
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        # 콘솔 핸들러
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        self.logger = logger

    def prepare_data(self, features_df, fit=True):
        """특징 컬럼을 가르고 라벨을 인코딩한다 — 정규화는 하지 않는다.

        정규화를 여기서 하면 fold 를 가르기 전에 전체 통계로 맞춰져 각 fold 의 val 이 자기 통계를 포함한 기준으로 정규화된다.
        스케일러는 fold 의 train 이 정해진 뒤 `fit_fold_scalers` 로 맞추고 `apply_scalers` 로 건다.

        Args:
            features_df (pd.DataFrame): Radiomics + DL features DataFrame
                - 'case_id', 'severity', 'data_source' 컬럼 포함
                - radiomics features: 'original_*', 'wavelet_*' 등
                - dl features: 'dl_embedding_feature_*'
            fit (bool): True 면 특징 컬럼 목록과 라벨 인코더를 이 데이터로 정한다. test 는 False 다.

        Returns:
            dict: 정규화 전 특징 배열과 인코딩된 라벨

        Raises:
            ValueError: `fit=False` 인데 아직 맞춘 적이 없거나 특징 컬럼이 학습 때와 다를 때.
        """
        self.logger.info("데이터 전처리 시작...")

        # 특징 컬럼 분리
        radiomics_cols = [col for col in features_df.columns
                          if col.startswith(('original_', 'wavelet_', 'log_', 'square_', 'squareroot_', 'exponential_', 'logarithm_', 'gradient_', 'lbp-'))]
        dl_cols = [col for col in features_df.columns
                   if col.startswith('dl_embedding_feature_')]

        if not radiomics_cols:
            raise ValueError("Radiomics 특징을 찾을 수 없습니다.")
        if not dl_cols:
            raise ValueError("DL embedding 특징을 찾을 수 없습니다.")

        self.logger.info(f"Radiomics 특징 수: {len(radiomics_cols)}")
        self.logger.info(f"DL embedding 특징 수: {len(dl_cols)}")

        if fit:
            self.radiomics_cols = radiomics_cols
            self.dl_cols = dl_cols
        elif self.radiomics_cols is None:
            raise ValueError("fit=True 로 한 번 맞춘 뒤에야 fit=False 를 쓸 수 있습니다.")
        elif radiomics_cols != self.radiomics_cols or dl_cols != self.dl_cols:
            raise ValueError("학습 때와 특징 컬럼이 달라 맞춰 둔 스케일러를 적용할 수 없습니다.")

        # 특징 추출
        X_radiomics = features_df[radiomics_cols].values
        X_dl = features_df[dl_cols].values
        y = features_df['severity'].values

        # 레이블 인코딩
        if fit:
            desired_order = ['normal', 'nonsevere', 'severe']
            unique_classes = np.unique(y)
            classes_to_fit = [cls for cls in desired_order if cls in unique_classes]
            remaining_classes = sorted([cls for cls in unique_classes if cls not in desired_order])
            classes_to_fit.extend(remaining_classes)

            self.label_encoder.classes_ = np.array(classes_to_fit, dtype=object)

        y_encoded = self.label_encoder.transform(y)
        self.logger.info(f"클래스 매핑: {dict(zip(self.label_encoder.classes_, range(len(self.label_encoder.classes_))))}")

        return {
            'X_radiomics': X_radiomics,
            'X_dl': X_dl,
            'y': y_encoded,
            'radiomics_dim': len(radiomics_cols),
            'dl_dim': len(dl_cols),
            'num_classes': len(self.label_encoder.classes_)
        }

    def fit_scalers(self, X_radiomics, X_dl, tag):
        """넘긴 학습 행으로만 스케일러를 맞춘다.

        `tag` 는 fold 번호이거나 `'refit'` 이다. 그 모델로 하는 test 추론도 여기서 맞춘 스케일러를 그대로 써야 학습 때와 같은 기준의 입력을 본다.
        """
        self.scaler_radiomics.fit(X_radiomics)
        self.scaler_dl.fit(X_dl)
        self.fitted_on = tag
        self.logger.info(f"{tag} 스케일러 적합: train {len(X_radiomics)}행")

    def apply_scalers(self, X_radiomics, X_dl):
        """맞춰 둔 스케일러를 건다.

        Raises:
            ValueError: `fit_scalers` 를 아직 부르지 않았을 때.
        """
        if self.fitted_on is None:
            raise ValueError("fit_scalers 로 스케일러를 맞춘 뒤에야 쓸 수 있습니다.")
        return self.scaler_radiomics.transform(X_radiomics), self.scaler_dl.transform(X_dl)

    def _build_criterion(self, train_loader):
        """학습 로더의 클래스 분포로 가중치를 세운 CrossEntropyLoss."""
        weights = calculate_class_weights(train_loader, self.model_config['num_classes']).to(self.device)
        self.logger.info(f"Calculated weights for CrossEntropyLoss: {weights.cpu().numpy()}")
        return nn.CrossEntropyLoss(label_smoothing=0.1, weight=weights)

    def _build_optimizer(self, model):
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.train_config['learning_rate'],
            weight_decay=self.train_config['weight_decay']
        )
        # T_max 는 종료 epoch 이 아니라 fold 학습의 `epochs` 다. refit 도 같은 값을 써야 종료 epoch 까지의 lr 곡선이
        # 그 epoch 을 best 로 만든 fold 학습과 같은 모양이 된다.
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.train_config['epochs'],
            eta_min=self.train_config['min_lr']
        )
        return optimizer, scheduler

    def _train_epoch(self, model, train_loader, criterion, optimizer, description):
        """한 epoch 학습하고 평균 손실과 정확도를 돌려준다."""
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        with tqdm(train_loader, desc=description) as pbar:
            for batch in pbar:
                radiomics = batch['radiomics'].to(self.device)
                dl = batch['dl'].to(self.device)
                labels = batch['label'].to(self.device)

                optimizer.zero_grad()
                outputs = model(radiomics, dl)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += labels.size(0)
                train_correct += predicted.eq(labels).sum().item()

                pbar.set_postfix({'loss': loss.item(), 'acc': 100. * train_correct / train_total})

        return train_loss / len(train_loader), 100. * train_correct / train_total

    def train_fold(self, train_loader, val_loader, model, fold_idx):
        """단일 fold 학습

        Args:
            train_loader (DataLoader): 학습 데이터 로더
            val_loader (DataLoader): 검증 데이터 로더
            model (nn.Module): Gated Fusion 모델
            fold_idx (int): Fold 번호

        Returns:
            dict: `best_epoch` 은 1부터 센다. 다섯 fold 의 중앙값이 refit 의 종료 epoch 이 된다.
        """
        criterion = self._build_criterion(train_loader)
        optimizer, scheduler = self._build_optimizer(model)

        best_val_loss = float('inf')
        best_val_acc = 0.0
        best_epoch = None
        patience_counter = 0

        for epoch in range(1, self.train_config['epochs'] + 1):
            train_loss, train_acc = self._train_epoch(
                model, train_loader, criterion, optimizer,
                f"Fold {fold_idx} Epoch {epoch}/{self.train_config['epochs']}"
            )

            val_loss, val_acc = self._validate(model, val_loader, criterion)
            scheduler.step()

            self.logger.info(
                f"Fold {fold_idx} Epoch {epoch}: "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%"
            )

            # Early stopping & model saving
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_acc
                best_epoch = epoch
                patience_counter = 0

                # Save best model
                model_save_path = os.path.join(self.output_dir, f'fold_{fold_idx}_best_model.pth')
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'epoch': epoch,
                    'val_loss': val_loss,
                    'val_acc': val_acc
                }, model_save_path)
                self.logger.info(f"Best model saved: Val Loss {val_loss:.4f}, Val Acc {val_acc:.2f}%")
            else:
                patience_counter += 1
                if patience_counter >= self.train_config['patience']:
                    self.logger.info(f"Early stopping triggered at epoch {epoch}")
                    break

        if best_epoch is None:
            raise RuntimeError(f"Fold {fold_idx}: 검증이 한 번도 안 돌아 best epoch 이 없다")

        return {
            'fold': fold_idx,
            'best_epoch': best_epoch,
            'best_val_loss': best_val_loss,
            'best_val_acc': best_val_acc
        }

    def _validate(self, model, val_loader, criterion):
        """검증"""
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in val_loader:
                radiomics = batch['radiomics'].to(self.device)
                dl = batch['dl'].to(self.device)
                labels = batch['label'].to(self.device)

                outputs = model(radiomics, dl)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        val_loss /= len(val_loader)
        val_acc = 100. * correct / total

        return val_loss, val_acc

    def _build_model(self, data):
        """이 데이터의 차원으로 모델을 세우고 `model_config` 의 자동 항목을 채운다."""
        self.model_config['radiomics_dim'] = data['radiomics_dim']
        self.model_config['dl_dim'] = data['dl_dim']
        self.model_config['num_classes'] = data['num_classes']

        model = GatedFusionClassifier(
            radiomics_dim=data['radiomics_dim'],
            dl_dim=data['dl_dim'],
            num_classes=data['num_classes'],
            fusion_dim=self.model_config.get('fusion_dim'),
            hidden_dims=self.model_config.get('hidden_dims', [256, 128]),
            dropout=self.model_config.get('dropout', 0.3)
        )
        return model.to(self.device)

    def train_with_cv(self, features_df, fold_of_case, folds=None):
        """DL 팔이 남긴 fold 배정 그대로 교차검증 학습.

        분할을 자체로 다시 뽑으면 fold 번호가 DL 팔과 다른 케이스를 가리켜 갈래끼리 fold 별 성적을 견줄 수 없다.

        Args:
            features_df (pd.DataFrame): development 행의 radiomics + DL features
            fold_of_case (dict): `case_id → fold` 배정. 이 프레임의 케이스가 전부 들어 있어야 한다
            folds (list): 학습할 fold 번호. None 이면 전부. refit 종료 epoch 을 정할 때는 전부여야 한다

        Returns:
            list: fold 별 `best_epoch` 과 검증 성적
        """
        splits = select_folds(build_fold_splits(features_df, fold_of_case), folds)
        total_folds = len(fold_of_case) and len(set(fold_of_case.values()))

        # 데이터 전처리
        data = self.prepare_data(features_df)

        X_radiomics = data['X_radiomics']
        X_dl = data['X_dl']
        y = data['y']

        fold_results = []
        for fold_idx, (train_idx, val_idx) in splits:
            # 각 fold 시작 시 seed 재설정 (완전한 재현성)
            set_seed(42)
            self.logger.info(f"\n{'='*50}")
            self.logger.info(f"Fold {fold_idx}/{total_folds} 학습 시작 (train {len(train_idx)} / val {len(val_idx)})")
            self.logger.info(f"{'='*50}")

            # Split data - 스케일러는 이 fold 의 train 이 정해진 뒤에 맞춘다
            self.fit_scalers(X_radiomics[train_idx], X_dl[train_idx], fold_idx)
            X_rad_train, X_dl_train = self.apply_scalers(X_radiomics[train_idx], X_dl[train_idx])
            X_rad_val, X_dl_val = self.apply_scalers(X_radiomics[val_idx], X_dl[val_idx])
            y_train, y_val = y[train_idx], y[val_idx]

            # Create datasets
            train_dataset = GatedFusionDataset(X_rad_train, X_dl_train, y_train)
            val_dataset = GatedFusionDataset(X_rad_val, X_dl_val, y_val)

            # Create dataloaders
            train_loader = DataLoader(
                train_dataset,
                batch_size=self.train_config['batch_size'],
                shuffle=True,
                num_workers=4,
                drop_last=True  # BatchNorm 오류 방지
            )
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.train_config['batch_size'],
                shuffle=False,
                num_workers=4,
                drop_last=False  # Validation은 모든 샘플 사용
            )

            model = self._build_model(data)

            # Train fold
            result = self.train_fold(train_loader, val_loader, model, fold_idx)
            fold_results.append(result)

            self.logger.info(f"Fold {fold_idx} 완료: best epoch {result['best_epoch']}, "
                             f"Val Loss {result['best_val_loss']:.4f}, Val Acc {result['best_val_acc']:.2f}%")

        # Summary
        avg_val_loss = np.mean([r['best_val_loss'] for r in fold_results])
        avg_val_acc = np.mean([r['best_val_acc'] for r in fold_results])

        self.logger.info(f"\n{'='*50}")
        self.logger.info(f"전체 교차검증 결과")
        self.logger.info(f"{'='*50}")
        self.logger.info(f"Best epochs: {[r['best_epoch'] for r in fold_results]}")
        self.logger.info(f"Average Val Loss: {avg_val_loss:.4f}")
        self.logger.info(f"Average Val Acc: {avg_val_acc:.2f}%")

        return fold_results

    def refit(self, features_df, end_epoch):
        """development 전체로 다시 학습해 test 추론과 특징 추출에 쓸 모델 하나를 만든다.

        검증 fold 가 남지 않아 종료 epoch 을 밖에서 받는다 — fold 별 best epoch 의 중앙값이고, DL 팔이 refit 을 정하는 방식과 같다.
        스케일러도 여기서 development 전체로 다시 맞춰지므로, 이 모델로 하는 추론은 반드시 이 호출 뒤에 해야 한다.

        Returns:
            str: 저장한 체크포인트 경로
        """
        if end_epoch < 1:
            raise ValueError(f"refit 종료 epoch 이 {end_epoch} 이라 학습할 것이 없다")

        set_seed(42)
        self.logger.info(f"\n{'='*50}")
        self.logger.info(f"Refit 학습 시작: development {len(features_df)}행, 종료 epoch {end_epoch}")
        self.logger.info(f"{'='*50}")

        data = self.prepare_data(features_df)
        self.fit_scalers(data['X_radiomics'], data['X_dl'], 'refit')
        X_rad, X_dl = self.apply_scalers(data['X_radiomics'], data['X_dl'])

        train_loader = DataLoader(
            GatedFusionDataset(X_rad, X_dl, data['y']),
            batch_size=self.train_config['batch_size'],
            shuffle=True,
            num_workers=4,
            drop_last=True  # BatchNorm 오류 방지
        )

        model = self._build_model(data)
        criterion = self._build_criterion(train_loader)
        optimizer, scheduler = self._build_optimizer(model)

        for epoch in range(1, end_epoch + 1):
            train_loss, train_acc = self._train_epoch(
                model, train_loader, criterion, optimizer, f"Refit Epoch {epoch}/{end_epoch}"
            )
            scheduler.step()
            self.logger.info(f"Refit Epoch {epoch}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")

        model_save_path = os.path.join(self.output_dir, 'refit_model.pth')
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': end_epoch,
            'val_loss': float('nan'),
            'val_acc': float('nan')
        }, model_save_path)
        self.logger.info(f"Refit model saved: {model_save_path}")

        return model_save_path

    def evaluate_final_performance(self, val_loader, model_path, fold_idx):
        """학습 완료 후 최종 성능 평가

        Args:
            val_loader (DataLoader): Validation 데이터 로더
            model_path (str): 저장된 best model 경로
            fold_idx (int): Fold 번호

        Returns:
            dict: 평가 결과
        """
        self.logger.info(f"\n{'='*50}")
        self.logger.info(f"Fold {fold_idx} 최종 성능 평가 시작")
        self.logger.info(f"{'='*50}")

        # Best model 로드
        if not os.path.exists(model_path):
            self.logger.error(f"모델 파일을 찾을 수 없습니다: {model_path}")
            return None

        checkpoint = torch.load(model_path, map_location=self.device)

        # 모델 생성
        radiomics_dim = self.model_config['radiomics_dim']
        dl_dim = self.model_config['dl_dim']
        num_classes = self.model_config['num_classes']

        model = GatedFusionClassifier(
            radiomics_dim=radiomics_dim,
            dl_dim=dl_dim,
            num_classes=num_classes,
            fusion_dim=self.model_config.get('fusion_dim'),
            hidden_dims=self.model_config.get('hidden_dims', [256, 128]),
            dropout=0.0  # Evaluation에서는 dropout 비활성화
        )

        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()

        self.logger.info(f"Best model 로드 완료 (Epoch {checkpoint['epoch']})")

        # Validation set에 대한 예측
        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Fold {fold_idx} Evaluation"):
                radiomics = batch['radiomics'].to(self.device)
                dl = batch['dl'].to(self.device)
                labels = batch['label'].to(self.device)

                outputs = model(radiomics, dl)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)

        # 성능 지표 계산
        accuracy = accuracy_score(all_labels, all_preds)

        # Multi-class: macro average
        f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        precision_macro = precision_score(all_labels, all_preds, average='macro', zero_division=0)
        recall_macro = recall_score(all_labels, all_preds, average='macro', zero_division=0)

        # Per-class metrics
        f1_per_class = f1_score(all_labels, all_preds, average=None, zero_division=0)
        precision_per_class = precision_score(all_labels, all_preds, average=None, zero_division=0)
        recall_per_class = recall_score(all_labels, all_preds, average=None, zero_division=0)

        # Confusion Matrix
        cm = confusion_matrix(all_labels, all_preds)

        # 결과 로깅
        self.logger.info(f"\n=== Fold {fold_idx} 최종 성능 ===")
        self.logger.info(f"Accuracy: {accuracy:.4f}")
        self.logger.info(f"F1-Score (macro): {f1_macro:.4f}")
        self.logger.info(f"Precision (macro): {precision_macro:.4f}")
        self.logger.info(f"Recall (macro): {recall_macro:.4f}")

        self.logger.info(f"\n=== Per-Class Metrics ===")
        for i, class_name in enumerate(self.label_encoder.classes_):
            self.logger.info(f"{class_name}:")
            self.logger.info(f"  F1: {f1_per_class[i]:.4f}, Precision: {precision_per_class[i]:.4f}, Recall: {recall_per_class[i]:.4f}")

        self.logger.info(f"\n=== Confusion Matrix ===")
        self.logger.info(f"\n{cm}")

        # Classification Report
        self.logger.info(f"\n=== Classification Report ===")
        report = classification_report(all_labels, all_preds, target_names=self.label_encoder.classes_, zero_division=0)
        self.logger.info(f"\n{report}")

        # 결과 딕셔너리
        results = {
            'fold': fold_idx,
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'confusion_matrix': cm,
            'predictions': all_preds,
            'labels': all_labels,
            'probabilities': all_probs,
            'class_names': self.label_encoder.classes_
        }

        # Per-class metrics 추가
        for i, class_name in enumerate(self.label_encoder.classes_):
            results[f'f1_{class_name}'] = f1_per_class[i]
            results[f'precision_{class_name}'] = precision_per_class[i]
            results[f'recall_{class_name}'] = recall_per_class[i]

        return results