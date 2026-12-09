"""영상 인코더 · 모달별 gate · 분류 헤드를 한 그래프에 놓고 같이 학습하는 gated fusion.

embedding 을 얼린 채 뒤에 분류기를 얹으면 제안 모델의 천장이 DL 팔의 헤드 자신이다 — 같은 320차원을 받아 선형층을 새로 맞추는 꼴이라
잘해야 그 헤드를 재현한다. 인코더까지 같이 학습해야 그 밖으로 나간다.
분할·조기 종료·refit 규약은 DL 팔과 같게 맞춘다. 분할이 한 벌이 아니면 fold 별 성적을 갈래끼리 견줄 수 없다.
"""

import math
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from monai.data import worker_init_fn
from monai.utils import set_determinism
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from config import Config
from DL_Classification.dl_cls_dataset import build_transforms, load_nifti_image
from DL_Classification.dl_cls_model import nnUNetClassificationModel
from gated_models.gated_trainer import set_seed as set_torch_seed
from gated_models.modal_gate import ModalGateFusion
from gated_models.sparse_experts import SparseExpertFusion
from stats.metrics import CLASS_LABELS, metrics_from_predictions
from trainer.branches import build_fold_splits, radiomics_columns, select_folds
from trainer.development_cv import FoldPrediction

REFIT_TAG = 'refit'
REFIT_CHECKPOINT_NAME = 'refit_model.pth'
ENCODER_INITS = ('coca', 'dl')

# 체크포인트 옆에 놓이는 이 둘이 체크포인트의 내력이다 — 어느 특징 CSV 로 학습했고 어느 fold 를 held-out 으로 뒀는지.
# 그 체크포인트를 다시 읽는 쪽이 자기 입력을 여기에 견줘야 하므로 파일 이름과 컬럼 규약을 쓰는 쪽과 읽는 쪽이 같이 본다.
FOLD_EPOCHS_CSV_NAME = 'gated_fold_best_epochs.csv'
DEVELOPMENT_PROBS_CSV_NAME = 'development_probabilities.csv'
RADIOMICS_EXPERT_CSV_NAME = 'radiomics_expert_{tag}.csv'

MODEL_NAME = 'GatedEndToEnd'
PROBABILITY_VALUE_COLUMNS = tuple(f'{MODEL_NAME}_proba_{label}' for label in CLASS_LABELS)
PROBABILITY_COLUMNS = ('case_id', 'fold', 'true_label', *PROBABILITY_VALUE_COLUMNS)

# 융합 헤드 말고 망이 케이스마다 내는 것 — 환자별 영상 몫과 모달별 보조 헤드의 확률. stage 2 와 gate 분석이 읽는다.
GATE_MEAN_COLUMN = 'gate_mean'
AUXILIARY_HEADS = ('radiomics', 'dl')
AUXILIARY_VALUE_COLUMNS = {head: tuple(f'{head}_head_proba_{label}' for label in CLASS_LABELS)
                           for head in AUXILIARY_HEADS}
GATE_OUTPUT_VALUE_COLUMNS = (GATE_MEAN_COLUMN, *AUXILIARY_VALUE_COLUMNS['radiomics'], *AUXILIARY_VALUE_COLUMNS['dl'])
DEVELOPMENT_GATE_OUTPUTS_CSV_NAME = 'development_gate_outputs.csv'
TEST_GATE_OUTPUTS_CSV_NAME = 'test_gate_outputs.csv'

# 학습률 곡선은 DL 팔과 같다 — warmup 동안 `warmup_start` 배에서 1배로 오르고 그 뒤 cosine 으로 `min_lr` 까지 내린다.
# backbone_lr_ratio 는 DL 팔이 쓰는 이름 그대로다.
END_TO_END_TRAIN_CONFIG = {
    'learning_rate': 1e-4,
    'backbone_lr_ratio': 1.0,
    'weight_decay': 1e-2,
    'min_lr': 1e-6,
    'warmup_epochs': 10,
    'warmup_start': 0.01,
    'batch_size': 4,
    'epochs': 150,
    'patience': 20,
    'label_smoothing': 0.1,
    'num_workers': 4,
}

END_TO_END_MODEL_CONFIG = {
    'fusion_dim': 128,
    'hidden_dims': [256, 128],
    'dropout': 0.3,
    'gate': 'learned',
    'modality_dropout': 0.2,
    'aux_weight': 0.5,
    'fusion': 'mlp',
    'l1_strength': 0.0,
}

# mlp: 투영 둘을 gate 로 섞어 MLP 헤드에 넘긴다. sparse_experts: 두 전문가의 로짓을 환자별 gate 로 섞고 radiomics 전문가에 group lasso 를 건다.
FUSIONS = ('mlp', 'sparse_experts')

END_TO_END_RANDOM_SEED = 50
EPOCH_LOSS_AGGREGATION = 'class_weighted_mean_v1'


def set_seed(seed):
    """torch·numpy·python 에 더해 MONAI 증강의 난수까지 고정한다.

    MONAI `Randomizable` 은 자기 `RandomState` 를 들고 있어 `torch.manual_seed` 로는 안 잡힌다.
    이 값은 `Compose` 를 만드는 시점에 심기므로 변환을 만들기 전에 불러야 한다.
    """
    set_torch_seed(seed)
    set_determinism(seed=seed)


def build_nnunet_encoder():
    """COCA 사전학습 nnU-Net 인코더와 그 출력 차원.

    `nnUNetClassificationModel` 을 세워 backbone 만 떼어낸다 — 분류 헤드는 gate 뒤의 헤드가 대신하므로 버린다.
    """
    model = nnUNetClassificationModel(num_classes=len(CLASS_LABELS),
                                      pretrained_encoder_path=Config.DL_NNUNET_CONFIG)
    return model.backbone, model.classifier.in_features


def build_stub_encoder(dl_dim):
    """배선 확인용 인코더. 무작위 초기화한 conv 하나라 학습 결과에 뜻이 없다."""
    return nn.Sequential(
        nn.Conv3d(1, dl_dim, kernel_size=3, padding=1),
        nn.AdaptiveAvgPool3d(1),
        nn.Flatten()
    ), dl_dim


def load_encoder_weights(encoder, checkpoint_path):
    """DL 팔이 학습한 인코더 가중치를 싣는다.

    체크포인트의 `backbone.` 키만 쓴다 — 남은 `classifier.` 는 320차원 위의 선형층이고 여기서는 gate 뒤의 헤드가 그 자리다.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"인코더 가중치를 찾을 수 없다: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state = checkpoint.get('model_state_dict', checkpoint)
    prefix = 'backbone.'
    weights = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    if not weights:
        raise RuntimeError(f"{checkpoint_path} 에 {prefix} 로 시작하는 키가 없다 — DL 팔이 낸 체크포인트가 맞는지 본다")
    encoder.load_state_dict(weights, strict=True)


class EndToEndGatedClassifier(nn.Module):
    """영상 → 인코더 → embedding 정규화 → 모달별 gate(radiomics 와 함께) → 분류 헤드.

    인코더가 같이 학습돼 embedding 에 고정 스케일러를 못 쓰므로 `BatchNorm1d` 가 그 자리를 대신한다.
    없으면 인코더 출력이 차원당 분산 0.05 로 들어가 정규화된 radiomics 에 20배 눌린다.
    """

    def __init__(self, backbone, radiomics_dim, dl_dim, num_classes, fusion_dim=128, hidden_dims=(256, 128),
                 dropout=0.3, gate='learned', modality_dropout=0.0, aux_weight=0.0, fusion='mlp', l1_strength=0.0):
        super().__init__()
        if not 0.0 <= modality_dropout <= 1.0:
            raise ValueError(f"modality dropout 이 {modality_dropout} 이다")
        if fusion not in FUSIONS:
            raise ValueError(f"모르는 융합 {fusion} (가능: {', '.join(FUSIONS)})")
        self.backbone = backbone
        self.embedding_norm = nn.BatchNorm1d(dl_dim)
        if fusion == 'mlp':
            self.fusion = ModalGateFusion(radiomics_dim=radiomics_dim, dl_dim=dl_dim, num_classes=num_classes,
                                          fusion_dim=fusion_dim, hidden_dims=tuple(hidden_dims), dropout=dropout,
                                          gate=gate)
        else:
            self.fusion = SparseExpertFusion(radiomics_dim=radiomics_dim, dl_dim=dl_dim, num_classes=num_classes,
                                             dropout=dropout, gate=gate, l1_strength=l1_strength)
        self.modality_dropout = modality_dropout
        self.aux_weight = aux_weight

    def head_parameters(self):
        """backbone 과 학습률을 다르게 주는 쪽. 정규화 층도 여기 속한다."""
        return [parameter for module in (self.embedding_norm, self.fusion) for parameter in module.parameters()
                if parameter.requires_grad]

    def encode(self, images):
        """영상의 embedding. 학습 중에는 인코더를 stage 단위로 gradient checkpointing 한다.

        batch 4 의 activation 을 다 들고 있으면 58 GB 라 40GB 카드에 안 올라간다. 값과 기울기는 그대로이고 역전파 때 stage 를 한 번 더 계산한다.
        인코더에 running stat 을 쌓는 층이나 dropout 이 없어야 두 번째 계산이 같은 값을 낸다 — nnU-Net 인코더는 InstanceNorm 뿐이다.
        """
        encoder = getattr(self.backbone, 'encoder_module', None)
        if not self.training or encoder is None:
            return self.backbone(images)

        hidden = images
        for stage in (encoder.stem, *encoder.stages):
            hidden = checkpoint(stage, hidden, use_reentrant=False)
        return hidden.mean(dim=tuple(range(2, hidden.ndim)))

    def sample_modality_keep(self, batch_size):
        """샘플마다 확률 `modality_dropout` 으로 두 모달 중 하나를 지운다. `(radiomics 를 쓰는지, 영상을 쓰는지)` 를 돌려준다."""
        dropped = torch.rand(batch_size) < self.modality_dropout
        radiomics_side = torch.rand(batch_size) < 0.5
        return ~(dropped & radiomics_side), ~(dropped & ~radiomics_side)

    def parts(self, images, radiomics, keep_radiomics=None, keep_dl=None, blank=None):
        """융합 헤드와 보조 헤드의 로짓, gate 값. `blank` 에 `'radiomics'` 나 `'dl'` 을 주면 그 모달을 전 샘플에서 지운다."""
        if blank is not None:
            keep = torch.zeros(len(radiomics), dtype=torch.bool, device=radiomics.device)
            keep_radiomics, keep_dl = (keep, None) if blank == 'radiomics' else (None, keep)
        return self.fusion(radiomics, self.embedding_norm(self.encode(images)), keep_radiomics, keep_dl)

    def forward(self, images, radiomics):
        return self.parts(images, radiomics)['logits']

    def proximal_step(self, step_size):
        """optimizer step 뒤에 부른다. 융합에 sparsity 벌점이 없으면 아무것도 안 한다."""
        step = getattr(self.fusion, 'proximal_step', None)
        if step is not None:
            step(step_size)

    def training_loss(self, images, radiomics, labels, criterion):
        """`(융합 헤드 로짓, 융합 헤드 손실, 역전파할 손실)`.

        보조 손실은 그 모달이 지워진 샘플을 빼고 건다 — 0 입력에는 라벨을 가릴 근거가 없어 보조 헤드가 클래스 비율만 배운다.
        """
        keep_radiomics = keep_dl = None
        if self.training and self.modality_dropout > 0:
            keep_radiomics, keep_dl = (keep.to(labels.device) for keep in self.sample_modality_keep(len(labels)))

        parts = self.parts(images, radiomics, keep_radiomics, keep_dl)
        loss = criterion(parts['logits'], labels)
        objective = loss
        if self.aux_weight > 0:
            for head, keep in (('radiomics', keep_radiomics), ('dl', keep_dl)):
                logits, targets = parts[f'{head}_logits'], labels
                if keep is not None:
                    logits, targets = logits[keep], labels[keep]
                if len(targets):
                    objective = objective + self.aux_weight * criterion(logits, targets)
        return parts['logits'], loss, objective


def fusion_weights(model):
    """gate 와 모달별 층의 가중치 사본. 학습 전에 떠 두면 `fusion_weight_changes` 가 그 뒤의 움직임을 잰다."""
    return {name: layer.weight.detach().cpu().clone() for name, layer in model.fusion.tracked_layers().items()}


def fusion_weight_changes(model, initial):
    """gate 와 투영 층이 초기값에서 움직인 상대 크기 `‖W − W₀‖ / ‖W₀‖`. gate 층은 radiomics 열과 영상 열을 따로 잰다.

    두 입력이 다 정규화돼 들어오므로 두 열을 그대로 견줄 수 있다. gate 가 한 모달의 열만 움직였다면 그 모달을 보고 몫을 정하는 것이다.
    """
    def relative(now, before):
        # 0 에서 시작한 층(sparse 융합의 radiomics 전문가)은 비를 못 내므로 움직인 크기 그대로다.
        scale = torch.linalg.norm(before)
        return float(torch.linalg.norm(now - before) / (scale if scale > 0 else 1.0))

    current = fusion_weights(model)
    radiomics_dim = model.fusion.radiomics_dim
    changes = {
        'gate_radiomics_change': relative(current['gate'][:, :radiomics_dim], initial['gate'][:, :radiomics_dim]),
        'gate_dl_change': relative(current['gate'][:, radiomics_dim:], initial['gate'][:, radiomics_dim:]),
    }
    changes.update({f'{name}_change': relative(current[name], initial[name]) for name in current if name != 'gate'})
    if hasattr(model.fusion, 'selected_features'):
        changes['radiomics_selected'] = int(model.fusion.selected_features().sum())
    return changes


def macro_auroc(y_true, y_proba):
    return metrics_from_predictions(y_true, y_proba)['overall']['macro_auroc']


class GatedImageDataset(Dataset):
    """영상 한 장과 그 케이스의 radiomics 벡터, 라벨."""

    def __init__(self, image_paths, radiomics, labels, transform):
        if not (len(image_paths) == len(radiomics) == len(labels)):
            raise ValueError(f"길이가 다르다: 영상 {len(image_paths)} · radiomics {len(radiomics)} · 라벨 {len(labels)}")
        self.image_paths = list(image_paths)
        self.radiomics = np.asarray(radiomics, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image = load_nifti_image(self.image_paths[index])
        if self.transform is not None:
            image = self.transform(image)
        return {
            'image': image,
            'radiomics': torch.from_numpy(self.radiomics[index]),
            'label': int(self.labels[index])
        }


def image_path_of(case_id, data_source, base_dir=None):
    """`data_source` 가 development 와 test 의 영상 디렉토리를 가른다. `base_dir` 를 주면 그 데이터셋의 같은 자리를 본다."""
    if base_dir is None:
        directory = Config.IMAGE_TR_DIR if data_source == 'train' else Config.IMAGE_VAL_DIR
    else:
        directory = os.path.join(base_dir, 'imagesTr' if data_source == 'train' else 'imagesVal')
    return os.path.join(directory, f'{case_id}_0000.nii.gz')


class EndToEndGatedTrainer:
    """fold 5개로 조기 종료 epoch 을 정하고 그 중앙값으로 development 전체를 다시 학습한다.

    `encoder_factory` 는 `(module, dl_dim)` 을 돌려주는 호출체다 — 배선만 확인할 때 작은 인코더를 끼우는 자리다.
    """

    def __init__(self, output_dir, train_config=None, model_config=None, encoder_factory=None,
                 encoder_init='coca', random_seed=END_TO_END_RANDOM_SEED, device=None):
        if encoder_init not in ENCODER_INITS:
            raise ValueError(f"모르는 인코더 초기화 {encoder_init} (가능: {', '.join(ENCODER_INITS)})")

        self.output_dir = output_dir
        self.train_config = dict(train_config or END_TO_END_TRAIN_CONFIG)
        self.model_config = dict(model_config or END_TO_END_MODEL_CONFIG)
        self.encoder_factory = encoder_factory or build_nnunet_encoder
        self.encoder_init = encoder_init
        self.random_seed = random_seed
        if not 0 <= self.train_config['warmup_epochs'] < self.train_config['epochs']:
            raise ValueError(f"warmup {self.train_config['warmup_epochs']} epoch 이 전체 {self.train_config['epochs']} epoch 안에 안 들어간다")
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.label_encoder = LabelEncoder()
        self.label_encoder.classes_ = np.array(CLASS_LABELS, dtype=object)
        self.scaler_radiomics = StandardScaler()
        self.fitted_on = None
        self.radiomics_cols = None

        os.makedirs(output_dir, exist_ok=True)
        self._seed_run()

    def _seed_run(self):
        """난수를 잡고 증강을 새로 만든다. 학습을 시작하는 자리마다 부른다.

        증강 한 벌을 미리 만들어 돌려쓰면 fold 를 나눠 돌린 것과 한 번에 돌린 것의 `best_epoch` 이 갈린다.
        """
        set_seed(self.random_seed)
        self.train_transform, self.test_transform = build_transforms(Config.DL_IMG_SIZE)

    def prepare_data(self, features_df, fit=True, base_dir=None):
        """radiomics 열·영상 경로·라벨을 뽑는다. 정규화는 fold 의 train 이 정해진 뒤에 건다.

        `base_dir` 는 다른 데이터셋의 영상을 같은 케이스 이름으로 읽는 자리다 — GT 마스크로 자른 벌은 창이 달라 영상도 다르다.
        """
        radiomics_cols = radiomics_columns(features_df)
        if not radiomics_cols:
            raise ValueError("radiomics 특징을 찾을 수 없다")
        if fit:
            self.radiomics_cols = radiomics_cols
        elif self.radiomics_cols is None:
            raise ValueError("fit=True 로 한 번 맞춘 뒤에야 fit=False 를 쓸 수 있다")
        elif radiomics_cols != self.radiomics_cols:
            raise ValueError("학습 때와 radiomics 열이 달라 맞춰 둔 스케일러를 걸 수 없다")

        unknown = sorted(set(features_df['severity']) - set(CLASS_LABELS))
        if unknown:
            raise ValueError(f"모르는 severity {unknown}")

        image_paths = [image_path_of(case_id, data_source, base_dir)
                       for case_id, data_source in zip(features_df['case_id'], features_df['data_source'])]
        missing = [path for path in image_paths if not os.path.exists(path)]
        if missing:
            raise FileNotFoundError(f"영상 파일이 {len(missing)}건 없다: {missing[:3]}")

        return {
            'case_ids': np.asarray(features_df['case_id'], dtype=object),
            'image_paths': image_paths,
            'X_radiomics': features_df[radiomics_cols].to_numpy(dtype=float),
            'y': self.label_encoder.transform(features_df['severity']),
            'radiomics_dim': len(radiomics_cols),
        }

    def fit_scaler(self, X_radiomics, tag):
        """넘긴 학습 행으로만 radiomics 스케일러를 맞춘다."""
        self.scaler_radiomics.fit(X_radiomics)
        self.fitted_on = tag

    def apply_scaler(self, X_radiomics):
        if self.fitted_on is None:
            raise ValueError("fit_scaler 로 스케일러를 맞춘 뒤에야 쓸 수 있다")
        return self.scaler_radiomics.transform(X_radiomics)

    def _loader(self, data, indices, transform, shuffle):
        subset = np.asarray(indices)
        # drop_last 를 켠 채 행이 배치보다 적으면 로더가 비어 그 epoch 이 0으로 나눈다.
        if shuffle and len(subset) <= self.train_config['batch_size']:
            raise ValueError(f"학습 행이 {len(subset)}개라 배치 {self.train_config['batch_size']} 로 한 배치도 안 만들어진다")
        return DataLoader(
            GatedImageDataset(
                image_paths=[data['image_paths'][index] for index in subset],
                radiomics=self.apply_scaler(data['X_radiomics'][subset]),
                labels=data['y'][subset],
                transform=transform
            ),
            batch_size=self.train_config['batch_size'],
            shuffle=shuffle,
            num_workers=self.train_config['num_workers'],
            # 이것이 없으면 worker 들이 증강의 RandomState 를 복사해 받아 같은 난수를 되풀이한다 (12장이 서로 다른 증강 2벌로 나왔다).
            worker_init_fn=worker_init_fn,
            # BatchNorm 이 배치 1을 못 받는다. 마지막 배치가 1이면 학습이 그 epoch 에서 죽는다.
            drop_last=shuffle
        )

    def _build_model(self, data, tag, load_encoder=True):
        """`load_encoder` 를 끄면 인코더 가중치를 안 싣는다 — 곧바로 체크포인트를 통째로 덮어쓸 때 읽는 비용이 헛돈다."""
        backbone, dl_dim = self.encoder_factory()
        if load_encoder and self.encoder_init == 'dl':
            checkpoint = (Config.get_dl_refit_model_path() if tag == REFIT_TAG
                          else Config.get_dl_model_paths()[tag])
            load_encoder_weights(backbone, checkpoint)

        model = EndToEndGatedClassifier(
            backbone=backbone,
            radiomics_dim=data['radiomics_dim'],
            dl_dim=dl_dim,
            num_classes=len(CLASS_LABELS),
            fusion_dim=self.model_config['fusion_dim'],
            hidden_dims=self.model_config['hidden_dims'],
            dropout=self.model_config['dropout'],
            gate=self.model_config['gate'],
            modality_dropout=self.model_config['modality_dropout'],
            aux_weight=self.model_config['aux_weight'],
            fusion=self.model_config.get('fusion', 'mlp'),
            l1_strength=self.model_config.get('l1_strength', 0.0)
        )
        return model.to(self.device)

    def _build_criterion(self, labels):
        counts = np.bincount(labels, minlength=len(CLASS_LABELS)).astype(float)
        if (counts == 0).any():
            raise ValueError(f"학습 행에 없는 클래스가 있다: {counts.tolist()}")
        weights = counts.sum() / (len(CLASS_LABELS) * counts)
        return nn.CrossEntropyLoss(label_smoothing=self.train_config['label_smoothing'],
                                   weight=torch.tensor(weights, dtype=torch.float32).to(self.device))

    def _build_optimizer(self, model):
        """backbone 과 헤드를 `backbone_lr_ratio` 만큼 다른 학습률로 움직인다.

        스케줄러는 곱셈형이라 두 무리의 비가 마지막 epoch 까지 그대로다.
        `CosineAnnealingLR` 은 `eta_min` 을 절대값으로 걸어 두 무리를 같은 바닥으로 모으므로 비가 1 로 무너진다.
        """
        learning_rate = self.train_config['learning_rate']
        optimizer = torch.optim.AdamW([
            {'params': model.backbone.parameters(), 'lr': learning_rate * self.train_config['backbone_lr_ratio']},
            {'params': model.head_parameters(), 'lr': learning_rate},
        ], lr=learning_rate, weight_decay=self.train_config['weight_decay'])

        epochs, warmup = self.train_config['epochs'], self.train_config['warmup_epochs']
        start, floor = self.train_config['warmup_start'], self.train_config['min_lr'] / learning_rate

        def factor(epoch):
            if epoch < warmup:
                return start + (1.0 - start) * epoch / warmup
            progress = (min(epoch, epochs) - warmup) / (epochs - warmup)
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

        return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

    def _run_epoch(self, model, loader, criterion, optimizer, description):
        training = optimizer is not None
        model.train() if training else model.eval()
        total_loss, total_weight, correct, seen = 0.0, 0.0, 0, 0

        with torch.set_grad_enabled(training):
            for batch in tqdm(loader, desc=description, leave=False):
                images = batch['image'].to(self.device)
                radiomics = batch['radiomics'].to(self.device)
                labels = batch['label'].to(self.device)

                if training:
                    logits, loss, objective = model.training_loss(images, radiomics, labels, criterion)
                    optimizer.zero_grad()
                    objective.backward()
                    optimizer.step()
                    # 마지막 무리가 융합 쪽이다 — `_build_optimizer` 가 그 순서로 만든다.
                    model.proximal_step(optimizer.param_groups[-1]['lr'])
                else:
                    logits = model(images, radiomics)
                    loss = criterion(logits, labels)

                # CE의 분모로 합산해야 작은 마지막 batch와 클래스 구성이 종료 loss를 왜곡하지 않는다.
                batch_weight = (labels.numel() if criterion.weight is None
                                else criterion.weight[labels].sum().item())
                total_loss += loss.item() * batch_weight
                total_weight += batch_weight
                correct += logits.argmax(1).eq(labels).sum().item()
                seen += labels.size(0)

        return total_loss / total_weight, 100.0 * correct / seen

    def _checkpoint_path(self, tag):
        name = REFIT_CHECKPOINT_NAME if tag == REFIT_TAG else f'fold_{tag}_best_model.pth'
        return os.path.join(self.output_dir, name)

    def _save_radiomics_expert(self, model, tag):
        """sparse 융합의 radiomics 전문가 계수를 특징 한 행으로 쓴다. 열 노름이 0 인 특징은 그 망이 안 쓴 것이다."""
        if not hasattr(model.fusion, 'selected_features'):
            return
        weight = model.fusion.radiomics_expert.weight.detach().cpu().numpy()
        frame = pd.DataFrame({'feature': self.radiomics_cols, 'norm': np.linalg.norm(weight, axis=0),
                              **{f'coef_{label}': weight[index] for index, label in enumerate(CLASS_LABELS)}})
        frame.sort_values('norm', ascending=False).to_csv(
            os.path.join(self.output_dir, RADIOMICS_EXPERT_CSV_NAME.format(tag=tag)), index=False)

    def _predict_loader(self, model, loader, description, blank=None):
        """로더가 낸 순서 그대로의 출력 — 융합 헤드 확률 `proba`, 보조 헤드 확률 `radiomics` · `dl`, 환자별 영상 몫 `gate_mean`.

        부르는 쪽이 `shuffle=False` 로 만든 로더를 넘겨야 행이 맞는다. `blank` 는 그 모달을 지운 채 추론한다.
        """
        model.eval()
        outputs = {'proba': [], 'radiomics': [], 'dl': [], 'gate_mean': []}
        with torch.no_grad():
            for batch in tqdm(loader, desc=description, leave=False):
                parts = model.parts(batch['image'].to(self.device), batch['radiomics'].to(self.device), blank=blank)
                outputs['proba'].append(torch.softmax(parts['logits'], dim=1).cpu().numpy())
                for head in AUXILIARY_HEADS:
                    outputs[head].append(torch.softmax(parts[f'{head}_logits'], dim=1).cpu().numpy())
                outputs['gate_mean'].append(parts['gate'].mean(dim=1).cpu().numpy())
        return {name: np.concatenate(values, axis=0) for name, values in outputs.items()}

    def check_wiring(self, data):
        """두 입력이 정말 분류 헤드까지 닿는지 한 배치로 본다.

        영상만 쓰거나 radiomics 만 쓰는 그래프가 돼도 학습은 예외 없이 끝나고 표까지 나온다 — 배선은 성적으로 안 드러난다.
        가중치를 안 실은 모델에 무작위 입력을 넣으므로 데이터도 체크포인트도 건드리지 않는다.
        """
        model = self._build_model(data, REFIT_TAG, load_encoder=False)
        model.eval()
        images = torch.randn(2, 1, *Config.DL_IMG_SIZE, device=self.device)
        radiomics = torch.randn(2, data['radiomics_dim'], device=self.device)

        with torch.no_grad():
            base = model(images, radiomics)
            moved = {'radiomics': model(images, radiomics + 1.0), '영상': model(images + 1.0, radiomics)}

        for name, logits in moved.items():
            if torch.allclose(base, logits):
                raise RuntimeError(f"{name} 을 바꿔도 로짓이 그대로다 — 그 입력이 헤드까지 안 닿는다")
        del model
        return {name: float((logits - base).abs().max()) for name, logits in moved.items()}

    def train_fold(self, data, train_idx, val_idx, fold):
        """fold 하나를 학습해 best epoch 과 그 체크포인트의 held-out 예측 · gate 진단을 낸다. `best_epoch` 은 1부터 센다.

        예측을 여기서 같이 내는 것은 조기 종료가 val loss 로만 고르기 때문이다 — 손실만으로는 이 학습이 DL 팔의 macro-AUROC 를 넘었는지 알 수 없다.
        """
        self._seed_run()
        self.fit_scaler(data['X_radiomics'][train_idx], fold)
        train_loader = self._loader(data, train_idx, self.train_transform, shuffle=True)
        val_loader = self._loader(data, val_idx, self.test_transform, shuffle=False)

        model = self._build_model(data, fold)
        initial = fusion_weights(model)
        criterion = self._build_criterion(data['y'][train_idx])
        optimizer, scheduler = self._build_optimizer(model)

        best = {'fold': fold, 'best_epoch': None, 'best_val_loss': float('inf'), 'best_val_acc': 0.0}
        since_best = 0
        for epoch in range(1, self.train_config['epochs'] + 1):
            train_loss, train_acc = self._run_epoch(model, train_loader, criterion, optimizer,
                                                    f'fold {fold} epoch {epoch}')
            val_loss, val_acc = self._run_epoch(model, val_loader, criterion, None, f'fold {fold} val')
            scheduler.step()
            print(f"  fold {fold} epoch {epoch}: train {train_loss:.4f}/{train_acc:.1f}% · "
                  f"val {val_loss:.4f}/{val_acc:.1f}%", flush=True)

            if val_loss < best['best_val_loss']:
                # 마지막 epoch 에서 읽으면 표에 오르는 체크포인트를 설명하지 않는다.
                best.update(best_epoch=epoch, best_val_loss=val_loss, best_val_acc=val_acc,
                            gate=fusion_weight_changes(model, initial))
                torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch,
                            'val_loss': val_loss, 'val_acc': val_acc}, self._checkpoint_path(fold))
                since_best = 0
            else:
                since_best += 1
                if since_best >= self.train_config['patience']:
                    print(f"  fold {fold}: {self.train_config['patience']} epoch 개선 없어 멈춘다")
                    break

        if best['best_epoch'] is None:
            raise RuntimeError(f"fold {fold}: 검증이 한 번도 안 돌아 best epoch 이 없다")

        # 마지막 epoch 의 가중치가 아니라 표에 오르는 그 체크포인트가 낸 확률이어야 한다.
        model.load_state_dict(torch.load(self._checkpoint_path(fold),
                                         map_location=self.device)['model_state_dict'])
        self._save_radiomics_expert(model, f'fold_{fold}')
        y_true = data['y'][val_idx]
        outputs = self._predict_loader(model, val_loader, f'fold {fold} held-out 추론')
        best['prediction'] = FoldPrediction(fold=fold, case_ids=data['case_ids'][val_idx], y_true=y_true,
                                            y_proba=outputs['proba'])
        best['outputs'] = outputs
        best['gate'].update(
            gate_mean=float(outputs['gate_mean'].mean()), gate_sd=float(outputs['gate_mean'].std()),
            macro_auroc=macro_auroc(y_true, outputs['proba']),
            # 한 모달을 지웠을 때 떨어지는 폭이 융합 헤드가 그 모달에 기대는 정도다.
            **{f'macro_auroc_without_{name}': macro_auroc(
                y_true, self._predict_loader(model, val_loader, f'fold {fold} {name} 없이', blank=name)['proba'])
               for name in AUXILIARY_HEADS})
        return best

    def train_with_cv(self, development_df, fold_of_case, folds=None):
        """DL 팔의 배정 그대로 fold 별 학습. 돌려준 best epoch 의 중앙값이 refit 종료 epoch 이 된다."""
        splits = select_folds(build_fold_splits(development_df, fold_of_case), folds)
        data = self.prepare_data(development_df)
        return [self.train_fold(data, train_idx, val_idx, fold) for fold, (train_idx, val_idx) in splits]

    def refit(self, development_df, end_epoch):
        """development 전체로 종료 epoch 까지 학습한다. 검증 fold 가 없어 조기 종료가 없다."""
        if end_epoch < 1:
            raise ValueError(f"refit 종료 epoch 이 {end_epoch} 이다")

        self._seed_run()
        data = self.fit_refit_scaler(development_df)
        indices = np.arange(len(development_df))
        train_loader = self._loader(data, indices, self.train_transform, shuffle=True)

        model = self._build_model(data, REFIT_TAG)
        initial = fusion_weights(model)
        criterion = self._build_criterion(data['y'])
        optimizer, scheduler = self._build_optimizer(model)

        for epoch in range(1, end_epoch + 1):
            train_loss, train_acc = self._run_epoch(model, train_loader, criterion, optimizer,
                                                    f'refit epoch {epoch}')
            scheduler.step()
            print(f"  refit epoch {epoch}/{end_epoch}: train {train_loss:.4f}/{train_acc:.1f}%", flush=True)

        path = self._checkpoint_path(REFIT_TAG)
        torch.save({'model_state_dict': model.state_dict(), 'epoch': end_epoch}, path)
        self._save_radiomics_expert(model, REFIT_TAG)
        return path, fusion_weight_changes(model, initial)

    def fit_refit_scaler(self, development_df):
        """refit 이 맞추는 그 행으로 radiomics 스케일러를 맞춘다. refit 과 다른 프로세스에서 test 를 추론할 때도 이것을 부른다."""
        data = self.prepare_data(development_df)
        self.fit_scaler(data['X_radiomics'], REFIT_TAG)
        return data

    def predict(self, features_df, checkpoint_path, base_dir=None):
        """맞춰 둔 스케일러와 체크포인트로 `(case_ids, y_true, 출력)` 을 낸다. 행 순서는 넘긴 프레임 그대로다."""
        if self.fitted_on != REFIT_TAG:
            raise ValueError(f"스케일러가 {self.fitted_on} 것인데 refit 모델로 추론한다")

        data = self.prepare_data(features_df, fit=False, base_dir=base_dir)
        loader = self._loader(data, np.arange(len(features_df)), self.test_transform, shuffle=False)
        model = self._build_model(data, REFIT_TAG, load_encoder=False)
        model.load_state_dict(torch.load(checkpoint_path, map_location=self.device)['model_state_dict'])
        return data['case_ids'], data['y'], self._predict_loader(model, loader, '추론')
