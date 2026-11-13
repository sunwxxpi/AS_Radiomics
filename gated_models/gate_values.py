"""fold 모델이 held-out 케이스에 낸 차원별 gate 값 · 두 투영과 그 요약.

차원의 뜻은 fold 모델마다 달라, 차원별 값은 같은 fold 안에서만 견준다. 영상 몫은 차원을 접은 값이라 fold 를 넘어 견줄 수 있다.
"""

import numpy as np
from scipy.stats import spearmanr
import torch

from stats.metrics import CLASS_LABELS

GATE_VALUES_NPZ_NAME = 'development_gate_values.npz'
TEST_GATE_VALUES_NPZ_NAME = 'test_gate_values.npz'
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


def gate_shift(gate, radiomics_projection, dl_projection):
    """gate 가 환자의 영상 몫을 옮긴 양. 같은 두 투영을 0.5 씩 섞었을 때의 영상 몫을 뺀 값이라 투영 크기의 몫이 빠진다."""
    even = image_share(np.full_like(gate, 0.5), radiomics_projection, dl_projection)
    return image_share(gate, radiomics_projection, dl_projection) - even


def _spearman(values, target):
    """`(n, rho, p)`. `target` 이 NaN 인 행은 빼고, 한쪽이 상수면 상관이 정의되지 않아 NaN 이다."""
    known = ~np.isnan(target)
    values, target = values[known], target[known]
    if len(values) < 3 or np.ptp(values) == 0 or np.ptp(target) == 0:
        return int(known.sum()), float('nan'), float('nan')
    rho, p_value = spearmanr(values, target)
    return int(known.sum()), float(rho), float(p_value)


def association_rows(values, targets):
    """환자별 값과 대상마다의 Spearman 상관. `targets` 는 `{이름: 환자별 배열}` 이다."""
    rows = []
    for name, target in targets.items():
        n, rho, p_value = _spearman(values, np.asarray(target, dtype=float))
        rows.append({'target': name, 'n': n, 'rho': rho, 'p_value': p_value})
    return rows


def _benjamini_hochberg(p_values):
    order = np.argsort(p_values)
    scaled = p_values[order] * len(p_values) / np.arange(1, len(p_values) + 1)
    adjusted = np.empty(len(p_values))
    adjusted[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    return adjusted


def dimension_association_rows(gate, folds, targets, alpha=0.05):
    """fold 안에서 차원마다 gate 값과 대상의 Spearman 상관을 내고 fold · 대상마다 요약한다.

    `n_significant` 는 그 fold 의 차원들에 Benjamini–Hochberg 를 건 뒤 `alpha` 아래인 차원 수다. 값이 상수인 차원은 세지 않는다.
    """
    rows = []
    for fold in sorted(set(folds.tolist())):
        held_out = folds == fold
        for name, target in targets.items():
            target = np.asarray(target, dtype=float)[held_out]
            results = [_spearman(gate[held_out, dimension], target) for dimension in range(gate.shape[1])]
            rho = np.array([result[1] for result in results])
            p_values = np.array([result[2] for result in results])
            tested = ~np.isnan(rho)
            row = {'fold': fold, 'target': name, 'n': results[0][0], 'n_dimensions': int(tested.sum()),
                   'median_abs_rho': float('nan'), 'max_abs_rho': float('nan'), 'n_significant': 0}
            if tested.any():
                row.update({'median_abs_rho': float(np.median(np.abs(rho[tested]))),
                            'max_abs_rho': float(np.abs(rho[tested]).max()),
                            'n_significant': int((_benjamini_hochberg(p_values[tested]) < alpha).sum())})
            rows.append(row)
    return rows


def class_rows(labels, values_by_name):
    """클래스마다 환자별 값들의 평균과 SD. `values_by_name` 은 `{이름: 환자별 배열}` 이다."""
    rows = []
    for label in CLASS_LABELS:
        of_class = labels == label
        row = {'class': label, 'n': int(of_class.sum())}
        for name, values in values_by_name.items():
            row[f'{name}_mean'] = values[of_class].mean() if of_class.any() else float('nan')
            row[f'{name}_sd'] = values[of_class].std() if of_class.any() else float('nan')
        rows.append(row)
    return rows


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
