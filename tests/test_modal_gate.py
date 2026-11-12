"""모달별 gate 융합이 영상 몫으로 읽히는 gate 를 내고, gate-off 대조 · modality dropout · 보조 손실 · gradient checkpointing 이 설계대로 도는지 검증한다."""

import copy
from pathlib import Path
import sys
import unittest

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gated_models.end_to_end import EndToEndGatedClassifier, build_stub_encoder, fusion_weight_changes, fusion_weights
from gated_models.modal_gate import FIXED_GATE_VALUE, ModalGateFusion

RADIOMICS_DIM, DL_DIM, FUSION_DIM, CLASSES = 6, 8, 5, 3


def build_fusion(gate='learned', seed=0):
    torch.manual_seed(seed)
    return ModalGateFusion(RADIOMICS_DIM, DL_DIM, CLASSES, fusion_dim=FUSION_DIM, hidden_dims=(7,), dropout=0.0,
                           gate=gate).eval()


def build_classifier(seed=0, **overrides):
    torch.manual_seed(seed)
    backbone, dl_dim = build_stub_encoder(DL_DIM)
    return EndToEndGatedClassifier(backbone, RADIOMICS_DIM, dl_dim, CLASSES, fusion_dim=FUSION_DIM, hidden_dims=(7,),
                                   dropout=0.0, **overrides)


def batch(size=6, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(size, 1, 4, 6, 6, generator=generator), torch.randn(size, RADIOMICS_DIM, generator=generator),
            torch.tensor([0, 1, 2] * (size // 3)))


class ModalGateFusionTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(1)
        self.radiomics = torch.randn(4, RADIOMICS_DIM, generator=generator)
        self.dl = torch.randn(4, DL_DIM, generator=generator)

    def test_gate_mixes_the_two_projections(self):
        fusion = build_fusion()
        parts = fusion(self.radiomics, self.dl)
        h_r = torch.tanh(fusion.radiomics_projection(self.radiomics))
        h_d = torch.tanh(fusion.dl_projection(self.dl))
        z = parts['gate']
        self.assertEqual(tuple(z.shape), (4, FUSION_DIM))
        self.assertTrue(((z > 0) & (z < 1)).all())
        torch.testing.assert_close(parts['logits'], fusion.classifier(z * h_d + (1 - z) * h_r))
        self.assertEqual(tuple(parts['radiomics_logits'].shape), (4, CLASSES))
        self.assertEqual(tuple(parts['dl_logits'].shape), (4, CLASSES))

    def test_fixed_gate_is_half_and_keeps_the_other_layers_initial_values(self):
        learned, fixed = build_fusion('learned'), build_fusion('fixed')
        self.assertTrue((fixed(self.radiomics, self.dl)['gate'] == FIXED_GATE_VALUE).all())
        for name, value in learned.state_dict().items():
            torch.testing.assert_close(fixed.state_dict()[name], value, atol=0, rtol=0)
        self.assertFalse(any(parameter.requires_grad for parameter in fixed.gate_layer.parameters()))

    def test_frozen_gate_stays_at_the_learned_gates_initial_value(self):
        learned, frozen = build_fusion('learned'), build_fusion('frozen')
        z = frozen(self.radiomics, self.dl)['gate']
        torch.testing.assert_close(z, learned(self.radiomics, self.dl)['gate'], atol=0, rtol=0)
        self.assertGreater(z.std(dim=0).min().item(), 0)
        for name, value in learned.state_dict().items():
            torch.testing.assert_close(frozen.state_dict()[name], value, atol=0, rtol=0)
        self.assertFalse(any(parameter.requires_grad for parameter in frozen.gate_layer.parameters()))

    def test_a_dropped_modality_enters_as_zero(self):
        fusion = build_fusion()
        keep = torch.tensor([True, False, True, False])
        dropped = fusion(self.radiomics, self.dl, keep_radiomics=keep)
        zeroed = fusion(self.radiomics * keep[:, None], self.dl)
        torch.testing.assert_close(dropped['logits'], zeroed['logits'])


class TrainingLossTests(unittest.TestCase):
    def setUp(self):
        self.criterion = nn.CrossEntropyLoss(weight=torch.tensor([1., 2., 3.]), label_smoothing=0.1)
        self.images, self.radiomics, self.labels = batch()

    def test_without_auxiliary_loss_and_dropout_the_objective_is_the_head_loss(self):
        model = build_classifier(modality_dropout=0.0, aux_weight=0.0).train()
        reference = copy.deepcopy(model)
        logits, loss, objective = model.training_loss(self.images, self.radiomics, self.labels, self.criterion)
        expected = self.criterion(reference(self.images, self.radiomics), self.labels)
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(objective, expected)
        self.assertEqual(tuple(logits.shape), (6, CLASSES))

    def test_auxiliary_loss_adds_both_modality_heads(self):
        model = build_classifier(modality_dropout=0.0, aux_weight=0.5).train()
        reference = copy.deepcopy(model)
        _, loss, objective = model.training_loss(self.images, self.radiomics, self.labels, self.criterion)
        parts = reference.parts(self.images, self.radiomics)
        expected = loss + 0.5 * (self.criterion(parts['radiomics_logits'], self.labels)
                                 + self.criterion(parts['dl_logits'], self.labels))
        torch.testing.assert_close(objective, expected)

    def test_modality_dropout_drops_one_modality_per_dropped_sample(self):
        model = build_classifier(modality_dropout=0.5)
        torch.manual_seed(3)
        keep_radiomics, keep_dl = model.sample_modality_keep(2000)
        self.assertTrue((keep_radiomics | keep_dl).all())
        dropped = (~keep_radiomics | ~keep_dl).float().mean().item()
        self.assertAlmostEqual(dropped, 0.5, delta=0.05)
        self.assertAlmostEqual((~keep_radiomics).float().mean().item(), 0.25, delta=0.05)

    def test_auxiliary_loss_skips_samples_whose_modality_was_dropped(self):
        model = build_classifier(modality_dropout=1.0, aux_weight=1.0).train()
        reference = copy.deepcopy(model)
        torch.manual_seed(5)
        _, loss, objective = model.training_loss(self.images, self.radiomics, self.labels, self.criterion)
        torch.manual_seed(5)
        keep_radiomics, keep_dl = reference.sample_modality_keep(len(self.labels))
        parts = reference.parts(self.images, self.radiomics, keep_radiomics=keep_radiomics, keep_dl=keep_dl)
        expected = self.criterion(parts['logits'], self.labels)
        for logits, keep in ((parts['radiomics_logits'], keep_radiomics), (parts['dl_logits'], keep_dl)):
            if keep.any():
                expected = expected + self.criterion(logits[keep], self.labels[keep])
        torch.testing.assert_close(objective, expected)

    def test_evaluation_never_drops_a_modality(self):
        model = build_classifier(modality_dropout=1.0).eval()
        first = model(self.images, self.radiomics)
        torch.testing.assert_close(model(self.images, self.radiomics), first, atol=0, rtol=0)
        blanked = model.parts(self.images, self.radiomics, blank='radiomics')['logits']
        self.assertFalse(torch.allclose(blanked, first))
        zeroed = model.parts(self.images, torch.zeros_like(self.radiomics))['logits']
        torch.testing.assert_close(blanked, zeroed)


class FrozenGateTrainingTests(unittest.TestCase):
    def test_an_optimizer_step_leaves_the_frozen_gate_layer_untouched(self):
        model = build_classifier(gate='frozen', aux_weight=0.5).train()
        initial = fusion_weights(model)
        images, radiomics, labels = batch()
        optimizer = torch.optim.AdamW(model.head_parameters(), lr=0.1, weight_decay=0.1)
        _, _, objective = model.training_loss(images, radiomics, labels, nn.CrossEntropyLoss())
        objective.backward()
        optimizer.step()
        changes = fusion_weight_changes(model, initial)
        self.assertEqual((changes['gate_radiomics_change'], changes['gate_dl_change']), (0.0, 0.0))
        self.assertGreater(changes['radiomics_projection_change'], 0)


class StagedBackbone(nn.Module):
    """nnU-Net 인코더와 같은 자리에 `stem` 과 `stages` 를 둔 작은 인코더."""

    def __init__(self):
        super().__init__()
        self.encoder_module = nn.Module()
        self.encoder_module.stem = nn.Conv3d(1, 4, 3, padding=1)
        self.encoder_module.stages = nn.Sequential(nn.Sequential(nn.Conv3d(4, 6, 3, padding=1), nn.LeakyReLU()),
                                                   nn.Sequential(nn.Conv3d(6, DL_DIM, 3, stride=2, padding=1)))

    def forward(self, images):
        hidden = self.encoder_module.stages(self.encoder_module.stem(images))
        return hidden.mean(dim=(2, 3, 4))


class GradientCheckpointingTests(unittest.TestCase):
    def test_checkpointed_training_pass_matches_the_plain_backbone(self):
        torch.manual_seed(0)
        model = EndToEndGatedClassifier(StagedBackbone(), RADIOMICS_DIM, DL_DIM, CLASSES, fusion_dim=FUSION_DIM,
                                        hidden_dims=(7,), dropout=0.0).train()
        images, radiomics, labels = batch()
        criterion = nn.CrossEntropyLoss()

        torch.testing.assert_close(model.encode(images), model.backbone(images))
        criterion(model(images, radiomics), labels).backward()
        checkpointed = {name: parameter.grad.clone() for name, parameter in model.backbone.named_parameters()}

        model.zero_grad()
        embedding = model.embedding_norm(model.backbone(images))
        criterion(model.fusion(radiomics, embedding)['logits'], labels).backward()
        for name, parameter in model.backbone.named_parameters():
            torch.testing.assert_close(checkpointed[name], parameter.grad, rtol=1e-5, atol=1e-7)


class FusionWeightChangeTests(unittest.TestCase):
    def test_reports_relative_change_per_layer_and_modality(self):
        model = build_classifier()
        initial = fusion_weights(model)
        self.assertEqual(set(fusion_weight_changes(model, initial).values()), {0.0})

        with torch.no_grad():
            model.fusion.gate_layer.weight[:, :RADIOMICS_DIM] *= 1.5
            model.fusion.dl_projection.weight *= 3.0
        changes = fusion_weight_changes(model, initial)
        self.assertAlmostEqual(changes['gate_radiomics_change'], 0.5, places=5)
        self.assertAlmostEqual(changes['gate_dl_change'], 0.0, places=6)
        self.assertAlmostEqual(changes['dl_projection_change'], 2.0, places=5)
        self.assertAlmostEqual(changes['radiomics_projection_change'], 0.0, places=6)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
