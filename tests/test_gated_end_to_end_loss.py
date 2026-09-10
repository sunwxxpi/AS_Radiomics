"""gated end-to-end 학습의 epoch loss 집계와 기록 혼합 차단을 검증한다."""

import copy
from types import SimpleNamespace
import unittest

import pandas as pd
import torch

from gated_models.end_to_end import EndToEndGatedTrainer
from train_gated_end_to_end import check_recorded_settings


class LogitModel(torch.nn.Module):
    def forward(self, images, radiomics):
        return images


class EpochLossTests(unittest.TestCase):
    def test_reporting_fix_preserves_optimizer_updates(self):
        class LinearModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(3, 3)

            def forward(self, images, radiomics):
                return self.linear(images)

        torch.manual_seed(50)
        actual = LinearModel()
        expected = copy.deepcopy(actual)
        criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor([1., 2., 3.]), label_smoothing=0.1)
        loader = [{'image': torch.randn(4, 3), 'radiomics': torch.zeros(4, 1),
                   'label': torch.tensor([0, 1, 2, 2])} for _ in range(2)]
        optimizer = torch.optim.AdamW(expected.parameters(), lr=1e-4)
        for batch in loader:
            optimizer.zero_grad()
            criterion(expected(batch['image'], batch['radiomics']), batch['label']).backward()
            optimizer.step()
        EndToEndGatedTrainer._run_epoch(SimpleNamespace(device=torch.device('cpu')), actual, loader, criterion,
                                       torch.optim.AdamW(actual.parameters(), lr=1e-4), 'update test')
        for name, values in actual.state_dict().items():
            torch.testing.assert_close(values, expected.state_dict()[name], atol=0, rtol=0)

    def test_legacy_epoch_selection_cannot_mix_with_corrected_loss(self):
        settings = {'epoch_loss_aggregation': 'class_weighted_mean_v1'}
        for frame in (pd.DataFrame([{'fold': 1}]),
                      pd.DataFrame([{'epoch_loss_aggregation': 'batch_mean'}])):
            with self.subTest(), self.assertRaises(RuntimeError):
                check_recorded_settings(frame, settings, 'synthetic')
        check_recorded_settings(pd.DataFrame([settings]), settings, 'synthetic')

    def test_validation_loss_is_batch_partition_invariant(self):
        logits = torch.tensor([[4., 0., 0.], [0., 0., 4.], [0., 4., 0.], [0., 0., 4.], [4., 0., 0.]])
        labels = torch.tensor([0, 1, 1, 2, 2])
        trainer = SimpleNamespace(device=torch.device('cpu'))
        for weight in (None, torch.tensor([1., 2., 3.])):
            criterion = torch.nn.CrossEntropyLoss(weight=weight, label_smoothing=0.1)
            expected = criterion(logits, labels).item()
            for size in (1, 2, 4, 5):
                loader = [{'image': logits[start:start + size], 'radiomics': torch.zeros(len(labels[start:start + size]), 1),
                           'label': labels[start:start + size]} for start in range(0, len(labels), size)]
                with self.subTest(weighted=weight is not None, batch_size=size):
                    loss, accuracy = EndToEndGatedTrainer._run_epoch(trainer, LogitModel(), loader, criterion, None, 'loss test')
                    self.assertAlmostEqual(loss, expected, places=6)
                    self.assertAlmostEqual(accuracy, 60.)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
