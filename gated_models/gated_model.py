import torch
import torch.nn as nn

# 분류 헤드의 은닉 블록 하나가 Linear · BatchNorm · ReLU · Dropout 넷이다.
HEAD_BLOCK_LAYERS = 4


class GatedFusionLayer(nn.Module):
    """Gated Mechanism을 통한 Radiomics와 DL feature의 adaptive fusion

    수식:
        h = tanh(W_h [Radiomics; Deep Learning] + b_h)
        g = σ(w_g [Radiomics; Deep Learning] + b_g)
        F_fused = g ⊗ h  (element-wise multiplication)

    Args:
        radiomics_dim (int): Radiomics 특징 차원
        dl_dim (int): DL embedding 특징 차원
        fusion_dim (int): Fusion 후 출력 차원 (기본값: radiomics_dim + dl_dim)
        dropout (float): Dropout 비율 (기본값: 0.3)
    """

    def __init__(self, radiomics_dim, dl_dim, fusion_dim=None, dropout=0.3):
        super(GatedFusionLayer, self).__init__()

        self.radiomics_dim = radiomics_dim
        self.dl_dim = dl_dim
        self.input_dim = radiomics_dim + dl_dim
        self.fusion_dim = fusion_dim if fusion_dim else self.input_dim

        # Transformation layer: h = tanh(W_h * [Radiomics; DL] + b_h)
        self.transform_layer = nn.Linear(self.input_dim, self.fusion_dim)

        # Gate layer: g = sigmoid(w_g * [Radiomics; DL] + b_g)
        self.gate_layer = nn.Linear(self.input_dim, self.fusion_dim)

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

        # 가중치 초기화
        self._init_weights()

    def _init_weights(self):
        """Xavier uniform 초기화"""
        nn.init.xavier_uniform_(self.transform_layer.weight)
        nn.init.zeros_(self.transform_layer.bias)

        nn.init.xavier_uniform_(self.gate_layer.weight)
        nn.init.zeros_(self.gate_layer.bias)

    def forward(self, radiomics_features, dl_features):
        """Forward pass

        Args:
            radiomics_features (torch.Tensor): Radiomics 특징 [batch_size, radiomics_dim]
            dl_features (torch.Tensor): DL embedding 특징 [batch_size, dl_dim]

        Returns:
            torch.Tensor: Fused 특징 [batch_size, fusion_dim]
        """
        # Concatenate radiomics and DL features
        concat_features = torch.cat([radiomics_features, dl_features], dim=1)

        # Transformation: h = tanh(W_h * concat + b_h)
        h = torch.tanh(self.transform_layer(concat_features))

        # Gate: g = sigmoid(w_g * concat + b_g)
        g = torch.sigmoid(self.gate_layer(concat_features))

        # Gated fusion: F_fused = g ⊗ h
        fused_features = g * h

        # Apply dropout
        fused_features = self.dropout(fused_features)

        return fused_features


class GatedFusionClassifier(nn.Module):
    """Gated Fusion + Classification Head

    Two-stage 학습을 위한 모델:
    1. Stage 1: 이 모델로 Gated Fusion layer 학습
    2. Stage 2: 학습된 Gated Fusion으로 fused features 추출 → 전통적 ML 분류기 학습

    Args:
        radiomics_dim (int): Radiomics 특징 차원
        dl_dim (int): DL embedding 특징 차원
        num_classes (int): 분류 클래스 수
        fusion_dim (int): Fusion 후 출력 차원 (기본값: None, radiomics_dim + dl_dim 사용)
        hidden_dims (list): 분류 헤드의 hidden layer 차원 리스트 (기본값: [256, 128])
        dropout (float): Dropout 비율 (기본값: 0.3)
    """

    def __init__(
        self,
        radiomics_dim,
        dl_dim,
        num_classes,
        fusion_dim=None,
        hidden_dims=[256, 128],
        dropout=0.3
    ):
        super(GatedFusionClassifier, self).__init__()

        self.radiomics_dim = radiomics_dim
        self.dl_dim = dl_dim
        self.num_classes = num_classes

        # Gated Fusion Layer
        self.gated_fusion = GatedFusionLayer(
            radiomics_dim, dl_dim, fusion_dim, dropout
        )
        self.fusion_dim = fusion_dim if fusion_dim else (radiomics_dim + dl_dim)

        # Classification Head (MLP)
        layers = []
        input_dim = self.fusion_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            ])
            input_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(input_dim, num_classes))

        self.classifier = nn.Sequential(*layers)

        # 가중치 초기화
        self._init_weights()

    def _init_weights(self):
        """Xavier uniform 초기화"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, radiomics_features, dl_features):
        """Forward pass

        Args:
            radiomics_features (torch.Tensor): Radiomics 특징 [batch_size, radiomics_dim]
            dl_features (torch.Tensor): DL embedding 특징 [batch_size, dl_dim]

        Returns:
            torch.Tensor: Classification logits [batch_size, num_classes]
        """
        # Gated Fusion
        fused_features = self.gated_fusion(radiomics_features, dl_features)

        # Classification
        logits = self.classifier(fused_features)

        return logits

    def extract_fused_features(self, radiomics_features, dl_features):
        """Fused features 추출 (전통적 ML 분류기 학습용)

        Args:
            radiomics_features (torch.Tensor): [batch_size, radiomics_dim]
            dl_features (torch.Tensor): [batch_size, dl_dim]

        Returns:
            torch.Tensor: [batch_size, fusion_dim]
        """
        with torch.no_grad():
            fused_features = self.gated_fusion(radiomics_features, dl_features)
        return fused_features

    def _forward_head(self, radiomics_features, dl_features, layers):
        """gate 를 지난 표현을 분류 헤드의 `layers` 까지만 통과시킨다.

        train 모드로 부르면 헤드의 BatchNorm running stat 이 이 호출만으로 갱신된다 — 특징 추출이 모델을 바꾸면 안 된다.
        """
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                hidden = self.gated_fusion(radiomics_features, dl_features)
                for layer in layers:
                    hidden = layer(hidden)
        finally:
            self.train(was_training)
        return hidden

    def extract_penultimate_features(self, radiomics_features, dl_features):
        """분류 헤드의 마지막 선형층 직전 표현.

        `extract_fused_features` 가 내주는 것은 gate 를 막 통과한 입력일 뿐 은닉층을 안 지난 표현이다.

        Returns:
            torch.Tensor: [batch_size, hidden_dims[-1]]
        """
        return self._forward_head(radiomics_features, dl_features, self.classifier[:-1])

    def extract_hidden_features(self, radiomics_features, dl_features, block=1):
        """헤드의 `block` 번째 은닉 블록까지만 지난 표현. `block` 은 1부터 센다.

        Returns:
            torch.Tensor: [batch_size, hidden_dims[block - 1]]
        """
        layers = self.classifier[:block * HEAD_BLOCK_LAYERS]
        if len(layers) != block * HEAD_BLOCK_LAYERS:
            raise ValueError(f"헤드의 은닉 블록이 {len(self.classifier) // HEAD_BLOCK_LAYERS}개뿐이라 "
                             f"{block}번째를 못 뽑는다")
        return self._forward_head(radiomics_features, dl_features, layers)

    def extract_stage2_features(self, radiomics_features, dl_features, source):
        """stage 2 가 받을 표현.

        `'penultimate_radiomics'` 는 헤드가 427 → 256 → 128 로 누르는 동안 깎인 radiomics 를 다시 붙인 것이라,
        stage 2 가 헤드의 마지막 선형층이 못 쓰는 것을 쥔다.
        """
        if source == 'fused':
            return self.extract_fused_features(radiomics_features, dl_features)
        if source == 'penultimate':
            return self.extract_penultimate_features(radiomics_features, dl_features)
        if source == 'hidden1':
            return self.extract_hidden_features(radiomics_features, dl_features, block=1)
        if source == 'penultimate_radiomics':
            return torch.cat([self.extract_penultimate_features(radiomics_features, dl_features),
                              radiomics_features], dim=1)
        raise ValueError(f"모르는 stage 2 입력: {source}")
