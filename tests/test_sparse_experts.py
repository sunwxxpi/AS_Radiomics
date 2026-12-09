"""두 전문가의 로짓을 환자별 gate 로 섞는 융합과 radiomics 전문가의 group lasso 가 설계대로 도는지 검증한다."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gated_models.end_to_end import EndToEndGatedClassifier, build_stub_encoder, fusion_weight_changes, fusion_weights
from gated_models.sparse_experts import SparseExpertFusion

RADIOMICS_DIM, DL_DIM, CLASSES = 6, 8, 3


def build_fusion(l1_strength=0.5, seed=0):
    torch.manual_seed(seed)
    return SparseExpertFusion(RADIOMICS_DIM, DL_DIM, CLASSES, dropout=0.0, l1_strength=l1_strength).eval()


class SparseExpertFusionTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(1)
        self.radiomics = torch.randn(4, RADIOMICS_DIM, generator=generator)
        self.dl = torch.randn(4, DL_DIM, generator=generator)

    def test_logits_are_the_gate_weighted_sum_of_the_two_experts(self):
        fusion = build_fusion()
        with torch.no_grad():
            fusion.radiomics_expert.weight.normal_()
        parts = fusion(self.radiomics, self.dl)
        z = parts['gate']
        self.assertEqual(tuple(z.shape), (4, 1))
        self.assertTrue(((z > 0) & (z < 1)).all())
        torch.testing.assert_close(parts['radiomics_logits'], fusion.radiomics_expert(self.radiomics))
        torch.testing.assert_close(parts['dl_logits'], fusion.dl_expert(self.dl))
        torch.testing.assert_close(parts['logits'], z * parts['dl_logits'] + (1 - z) * parts['radiomics_logits'])

    def test_radiomics_expert_starts_with_no_feature(self):
        fusion = build_fusion()
        self.assertEqual(int(fusion.selected_features().sum()), 0)

    def test_proximal_step_zeroes_weak_columns_and_shrinks_the_rest_by_the_threshold(self):
        fusion = build_fusion(l1_strength=0.5)
        weight = torch.zeros(CLASSES, RADIOMICS_DIM)
        weight[:, 0] = torch.tensor([3.0, 4.0, 0.0])
        weight[:, 1] = torch.tensor([0.1, 0.0, 0.0])
        with torch.no_grad():
            fusion.radiomics_expert.weight.copy_(weight)
        fusion.proximal_step(step_size=2.0)

        after = fusion.radiomics_expert.weight
        torch.testing.assert_close(after[:, 0], torch.tensor([3.0, 4.0, 0.0]) * (1 - 1.0 / 5.0))
        self.assertTrue((after[:, 1:] == 0).all())
        self.assertEqual(fusion.selected_features().tolist(), [True] + [False] * (RADIOMICS_DIM - 1))

    def test_no_penalty_leaves_weights_alone(self):
        fusion = build_fusion(l1_strength=0.0)
        with torch.no_grad():
            fusion.radiomics_expert.weight.fill_(1e-3)
        fusion.proximal_step(step_size=1.0)
        self.assertTrue((fusion.radiomics_expert.weight == 1e-3).all())

    def test_blanked_radiomics_reach_the_gate_as_zero(self):
        fusion = build_fusion()
        keep = torch.tensor([False, True, True, True])
        parts = fusion(self.radiomics, self.dl, keep_radiomics=keep)
        expected = torch.sigmoid(fusion.gate_layer(torch.cat([self.radiomics * keep[:, None], self.dl], dim=1)))
        torch.testing.assert_close(parts['gate'], expected)


class SparseExpertClassifierTests(unittest.TestCase):
    def build(self, l1_strength=0.5):
        torch.manual_seed(0)
        backbone, dl_dim = build_stub_encoder(DL_DIM)
        return EndToEndGatedClassifier(backbone, RADIOMICS_DIM, dl_dim, CLASSES, dropout=0.0, fusion='sparse_experts',
                                       l1_strength=l1_strength, aux_weight=0.5)

    def test_classifier_builds_the_sparse_fusion_and_trains_both_experts(self):
        model = self.build()
        self.assertIsInstance(model.fusion, SparseExpertFusion)
        generator = torch.Generator().manual_seed(1)
        images = torch.randn(6, 1, 4, 6, 6, generator=generator)
        radiomics = torch.randn(6, RADIOMICS_DIM, generator=generator)
        labels = torch.tensor([0, 1, 2, 0, 1, 2])
        _, _, objective = model.training_loss(images, radiomics, labels, torch.nn.CrossEntropyLoss())
        objective.backward()
        self.assertGreater(float(model.fusion.radiomics_expert.weight.grad.abs().sum()), 0)
        self.assertGreater(float(model.fusion.dl_expert.weight.grad.abs().sum()), 0)

    def test_classifier_forwards_the_proximal_step(self):
        model = self.build(l1_strength=1.0)
        with torch.no_grad():
            model.fusion.radiomics_expert.weight.fill_(0.01)
        model.proximal_step(step_size=1.0)
        self.assertTrue((model.fusion.radiomics_expert.weight == 0).all())

    def test_weight_changes_report_selected_features(self):
        model = self.build()
        initial = fusion_weights(model)
        with torch.no_grad():
            model.fusion.radiomics_expert.weight[:, 2] = 1.0
        changes = fusion_weight_changes(model, initial)
        self.assertEqual(changes['radiomics_selected'], 1)
        self.assertAlmostEqual(changes['radiomics_expert_change'], 3 ** 0.5, places=5)
        self.assertIn('gate_radiomics_change', changes)
        self.assertIn('dl_expert_change', changes)

    def test_unknown_fusion_is_refused(self):
        backbone, dl_dim = build_stub_encoder(DL_DIM)
        with self.assertRaises(ValueError):
            EndToEndGatedClassifier(backbone, RADIOMICS_DIM, dl_dim, CLASSES, fusion='attention')


if __name__ == '__main__':
    unittest.main()
