"""모달별 투영을 gate 가 섞는 융합과 그 뒤의 분류 헤드."""

import torch
import torch.nn as nn

GATES = ('learned', 'fixed', 'frozen')
FIXED_GATE_VALUE = 0.5


class ModalGateFusion(nn.Module):
    """`z ⊙ h_d + (1 − z) ⊙ h_r` 로 섞어 MLP 헤드에 넘긴다. `z` 는 차원마다 영상 표현이 차지하는 몫이다.

    `h_r = tanh(W_r·x_r)`, `h_d = tanh(W_d·x_d)`, `z = σ(W_z·[x_r; x_d])` 이고, 두 투영 위에 모달별 보조 헤드가 하나씩 붙는다.
    `gate='fixed'` 는 `z` 를 0.5 로 고정한 대조이고, `gate='frozen'` 은 gate 층을 초기값에 얼려 `z` 가 입력을 따라 달라지되 학습되지 않는 대조다.
    두 대조 모두 gate 층을 그대로 만들어 두므로 나머지 층의 초기값이 `learned` 와 같다.
    """

    def __init__(self, radiomics_dim, dl_dim, num_classes, fusion_dim=128, hidden_dims=(256, 128), dropout=0.3,
                 gate='learned'):
        super().__init__()
        if gate not in GATES:
            raise ValueError(f"모르는 gate {gate} (가능: {', '.join(GATES)})")
        self.radiomics_dim = radiomics_dim
        self.gate = gate

        self.radiomics_projection = nn.Linear(radiomics_dim, fusion_dim)
        self.dl_projection = nn.Linear(dl_dim, fusion_dim)
        self.gate_layer = nn.Linear(radiomics_dim + dl_dim, fusion_dim)
        self.dropout = nn.Dropout(dropout)

        layers, input_dim = [], fusion_dim
        for hidden_dim in hidden_dims:
            layers += [nn.Linear(input_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(inplace=True),
                       nn.Dropout(dropout)]
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, num_classes))
        self.classifier = nn.Sequential(*layers)

        self.radiomics_head = nn.Linear(fusion_dim, num_classes)
        self.dl_head = nn.Linear(fusion_dim, num_classes)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        if gate != 'learned':
            self.gate_layer.requires_grad_(False)

    def forward(self, radiomics, dl, keep_radiomics=None, keep_dl=None):
        """`logits` · `radiomics_logits` · `dl_logits` · `gate` 를 담은 dict.

        `keep_*` 는 샘플마다 그 모달을 쓰는지의 bool 벡터다. False 인 샘플은 그 입력이 0, 곧 표준화된 평균으로 들어간다.
        """
        if keep_radiomics is not None:
            radiomics = radiomics * keep_radiomics[:, None]
        if keep_dl is not None:
            dl = dl * keep_dl[:, None]

        h_r = torch.tanh(self.radiomics_projection(radiomics))
        h_d = torch.tanh(self.dl_projection(dl))
        if self.gate == 'fixed':
            z = torch.full_like(h_d, FIXED_GATE_VALUE)
        else:
            z = torch.sigmoid(self.gate_layer(torch.cat([radiomics, dl], dim=1)))

        fused = self.dropout(z * h_d + (1 - z) * h_r)
        return {'logits': self.classifier(fused), 'radiomics_logits': self.radiomics_head(h_r),
                'dl_logits': self.dl_head(h_d), 'gate': z}

    def tracked_layers(self):
        return {'gate': self.gate_layer, 'radiomics_projection': self.radiomics_projection,
                'dl_projection': self.dl_projection}
