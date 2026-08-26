"""DL 팔과 gated fusion 팔이 같이 따르는 학습 규칙 — refit 종료 epoch 과 클래스 가중치."""

import numpy as np
import torch


def refit_end_epoch(best_epochs):
    """5-fold best epoch 들의 중앙값을 refit 의 종료 epoch 으로 쓴다.

    평균이 아닌 이유는 분포가 한쪽으로 늘어지기 때문이다 (옛 split 실측 46 / 28 / 77 / 47 / 45).
    fold 수가 짝수면 중앙값이 정수가 아니므로 내림한다.
    """
    if len(best_epochs) == 0:
        raise ValueError("best epoch 이 하나도 없어 refit 종료 epoch 을 정할 수 없다")

    return int(np.median(best_epochs))


def calculate_class_weights(data_loader, num_classes, label_key='labels'):
    """학습 데이터셋의 클래스별 분포를 기반으로 가중치를 자동 계산"""
    class_counts = torch.zeros(num_classes)

    # 전체 데이터에서 클래스별 개수 계산
    for batch in data_loader:
        labels = batch[label_key]
        for label in labels:
            class_counts[label] += 1

    # 역가중치 계산 (전체 샘플 수 / (클래스 수 × 클래스별 샘플 수))
    total_samples = class_counts.sum()
    weights = total_samples / (num_classes * class_counts)

    # 가중치가 inf가 되는 경우 방지
    weights = torch.where(class_counts == 0, torch.tensor(1.0), weights)

    return weights
