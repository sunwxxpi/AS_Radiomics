"""fold 모델이 held-out 케이스에 낸 차원별 gate 값 · 두 투영과 그 요약.

차원의 뜻은 fold 모델마다 달라, 차원별 값은 같은 fold 안에서만 견준다. 영상 몫은 차원을 접은 값이라 fold 를 넘어 견줄 수 있다.
"""

import numpy as np
import torch

from stats.metrics import CLASS_LABELS

GATE_VALUES_NPZ_NAME = 'development_gate_values.npz'
GATE_VALUE_SUMMARY_CSV_NAME = 'gate_value_summary.csv'
COMPONENTS = ('gate', 'radiomics_projection', 'dl_projection')


def gate_components(model, images, radiomics):
    """한 배치의 `gate` · `radiomics_projection` · `dl_projection` 과 그것으로 낸 융합 헤드 `logits`. 평가 모드에서 부른다."""
    fusion = model.fusion
    embedding = model.embedding_norm(model.encode(images))
    parts = fusion(radiomics, embedding)
    return {'gate': parts['gate'], 'radiomics_projection': torch.tanh(fusion.radiomics_projection(radiomics)),
            'dl_projection': torch.tanh(fusion.dl_projection(embedding)), 'logits': parts['logits']}


def image_share(gate, radiomics_projection, dl_projection):
    """환자마다 융합 표현의 크기 중 영상 쪽이 차지하는 비율 `Σ z|h_d| / (Σ z|h_d| + Σ (1 − z)|h_r|)`.

    gate 평균은 차원마다 다른 몫이 서로 지워져 0.5 근처에 머문다. 이 값은 투영의 크기까지 넣어 실제로 헤드에 들어간 양을 잰다.
    """
    image = (gate * np.abs(dl_projection)).sum(axis=1)
    radiomics = ((1 - gate) * np.abs(radiomics_projection)).sum(axis=1)
    return image / (image + radiomics)


def summary_rows(folds, labels, gate, share):
    """fold 마다 gate 의 환자 간 · 환자 안 흩어짐과 영상 몫."""
    rows = []
    for fold in sorted(set(folds.tolist())):
        held_out = folds == fold
        row = {'fold': fold, 'n': int(held_out.sum()), 'gate_mean': gate[held_out].mean(),
               'gate_sd_between_patients': gate[held_out].std(axis=0).mean(),
               'gate_sd_within_patient': gate[held_out].std(axis=1).mean(),
               'image_share_mean': share[held_out].mean(), 'image_share_sd': share[held_out].std()}
        for label in CLASS_LABELS:
            of_class = share[held_out & (labels == label)]
            row[f'image_share_{label}'] = of_class.mean() if of_class.size else float('nan')
        rows.append(row)
    return rows
