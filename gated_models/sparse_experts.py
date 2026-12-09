"""radiomics 전문가와 영상 전문가의 로짓을 환자별 gate 로 섞는 융합. 융합 MLP 가 없다."""

import torch
import torch.nn as nn

from gated_models.modal_gate import FIXED_GATE_VALUE, GATES


class SparseExpertFusion(nn.Module):
    """`z·영상 로짓 + (1 − z)·radiomics 로짓`. `z` 는 환자마다 스칼라 하나로, 그 환자가 영상에 기대는 몫이다.

    radiomics 전문가는 특징 → 클래스 선형층이고 특징마다 열 하나를 group lasso 로 0 까지 당긴다 — 열이 0 인 특징은 안 쓰인다.
    벌점은 손실에 안 넣고 optimizer step 뒤 `proximal_step` 이 soft-threshold 로 건다. 손실의 L1 기울기로는 계수가 0 근처를 맴돌 뿐 0 이 되지 않는다.
    radiomics 전문가를 0 에서 시작해 기울기가 벌점을 넘는 특징만 들어온다.
    """

    def __init__(self, radiomics_dim, dl_dim, num_classes, dropout=0.3, gate='learned', l1_strength=0.0):
        super().__init__()
        if gate not in GATES:
            raise ValueError(f"모르는 gate {gate} (가능: {', '.join(GATES)})")
        if l1_strength < 0:
            raise ValueError(f"L1 세기가 {l1_strength} 다")
        self.radiomics_dim = radiomics_dim
        self.gate = gate
        self.l1_strength = l1_strength

        self.radiomics_expert = nn.Linear(radiomics_dim, num_classes)
        self.dl_expert = nn.Linear(dl_dim, num_classes)
        self.gate_layer = nn.Linear(radiomics_dim + dl_dim, 1)
        self.dropout = nn.Dropout(dropout)

        nn.init.zeros_(self.radiomics_expert.weight)
        for layer in (self.dl_expert, self.gate_layer):
            nn.init.xavier_uniform_(layer.weight)
        for layer in (self.radiomics_expert, self.dl_expert, self.gate_layer):
            nn.init.zeros_(layer.bias)
        if gate != 'learned':
            self.gate_layer.requires_grad_(False)

    def forward(self, radiomics, dl, keep_radiomics=None, keep_dl=None):
        """`logits` · `radiomics_logits` · `dl_logits` · `gate` 를 담은 dict. `keep_*` 가 False 인 샘플은 그 입력이 0 으로 들어간다."""
        if keep_radiomics is not None:
            radiomics = radiomics * keep_radiomics[:, None]
        if keep_dl is not None:
            dl = dl * keep_dl[:, None]

        radiomics_logits = self.radiomics_expert(radiomics)
        dl_logits = self.dl_expert(self.dropout(dl))
        if self.gate == 'fixed':
            z = torch.full((len(dl), 1), FIXED_GATE_VALUE, device=dl.device, dtype=dl.dtype)
        else:
            z = torch.sigmoid(self.gate_layer(torch.cat([radiomics, dl], dim=1)))
        return {'logits': z * dl_logits + (1 - z) * radiomics_logits, 'radiomics_logits': radiomics_logits,
                'dl_logits': dl_logits, 'gate': z}

    @torch.no_grad()
    def proximal_step(self, step_size):
        """radiomics 전문가의 특징 열마다 노름을 `step_size × l1_strength` 만큼 줄이고, 그보다 짧은 열은 0 으로 만든다."""
        threshold = step_size * self.l1_strength
        if threshold <= 0:
            return
        weight = self.radiomics_expert.weight
        norms = weight.norm(dim=0, keepdim=True)
        weight.mul_(torch.clamp(1 - threshold / norms.clamp_min(torch.finfo(weight.dtype).tiny), min=0))

    def selected_features(self):
        """특징마다 radiomics 전문가가 그것을 쓰는지."""
        return self.radiomics_expert.weight.detach().norm(dim=0) > 0

    def tracked_layers(self):
        return {'gate': self.gate_layer, 'radiomics_expert': self.radiomics_expert, 'dl_expert': self.dl_expert}
