"""DL 팔 학습이 cohort.csv 의 fold 를 따르고, 탐색 설정마다 경로가 갈리며, fold 를 나눠 맡은 프로세스의 기록을 지우지 않는지 검증한다."""

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'DL_Classification'))
import dl_cls_config
import dl_cls_train
from dl_cls_train import cohort_fold_splits, save_fold_best_epochs
from config import Config


def cohort_row(case, severity, split, fold):
    patient_id = case.split('_')[0]
    return {'patient_id': patient_id, 'severity': severity, 'split': split, 'has_gt': True, 'fold': fold,
            'new_img_file': f'{case}_0000.nii.gz', 'new_label_file': f'{case}.nii.gz'}


class CohortFoldSplitsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cohort_csv = os.path.join(tmp.name, 'cohort.csv')
        pd.DataFrame([
            cohort_row('KUDH0001_0001', 'normal', 'train', 1),
            cohort_row('KUDH0002_0002', 'severe', 'train', 2),
            cohort_row('KUDH0003_0003', 'nonsevere', 'train', 1),
            cohort_row('KUDH0004_0004', 'severe', 'val', pd.NA),
        ]).to_csv(self.cohort_csv, index=False)
        self.cases = ['KUDH0001_0001', 'KUDH0002_0002', 'KUDH0003_0003']
        self.severities = ['normal', 'severe', 'nonsevere']

    def dataset(self, cases, severities):
        return SimpleNamespace(image_files=[f'/d/imagesTr/{case}_0000.nii.gz' for case in cases], labels=severities)

    def test_val_indices_follow_cohort_fold(self):
        splits = cohort_fold_splits(self.dataset(self.cases, self.severities), self.cohort_csv, n_folds=2)
        self.assertEqual([(list(train), list(val)) for train, val in splits], [([1], [0, 2]), ([0, 2], [1])])

    def test_case_set_must_match_development(self):
        with self.assertRaises(ValueError):
            cohort_fold_splits(self.dataset(self.cases[:2], self.severities[:2]), self.cohort_csv, n_folds=2)
        with self.assertRaises(ValueError):
            cohort_fold_splits(self.dataset(self.cases + ['KUDH0004_0004'], self.severities + ['severe']),
                               self.cohort_csv, n_folds=2)

    def test_severity_must_match_cohort(self):
        with self.assertRaises(ValueError):
            cohort_fold_splits(self.dataset(self.cases, ['normal', 'severe', 'severe']), self.cohort_csv, n_folds=2)

    def test_every_fold_needs_validation_cases(self):
        with self.assertRaises(ValueError):
            cohort_fold_splits(self.dataset(self.cases, self.severities), self.cohort_csv, n_folds=3)


class SaveFoldBestEpochsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = SimpleNamespace(model_path=tmp.name, writer_comment='w', fold=5, lr=5e-5, epochs=150)
        self.save_path = os.path.join(tmp.name, 'w')

    def make_weight(self, fold):
        os.makedirs(os.path.join(self.save_path, str(fold)), exist_ok=True)
        Path(self.save_path, str(fold), 'best_model.pth').touch()

    def row(self, fold, epoch):
        return {'fold': fold, 'best_epoch': epoch, 'best_val_loss': 0.5}

    def test_keeps_folds_written_by_another_process(self):
        self.make_weight(1)
        save_fold_best_epochs([self.row(1, 40)], self.save_path, self.config)
        self.make_weight(3)
        save_fold_best_epochs([self.row(3, 60)], self.save_path, self.config)

        frame = pd.read_csv(os.path.join(self.save_path, 'fold_best_epochs.csv'))
        self.assertEqual(frame['fold'].tolist(), [1, 3])
        self.assertEqual(frame['best_epoch'].tolist(), [40, 60])

    def test_drops_recorded_fold_without_weights(self):
        self.make_weight(1)
        save_fold_best_epochs([self.row(1, 40)], self.save_path, self.config)
        os.remove(os.path.join(self.save_path, '1', 'best_model.pth'))
        self.make_weight(2)
        save_fold_best_epochs([self.row(2, 50)], self.save_path, self.config)

        frame = pd.read_csv(os.path.join(self.save_path, 'fold_best_epochs.csv'))
        self.assertEqual(frame['fold'].tolist(), [2])

    def test_rejects_record_written_with_other_args(self):
        self.make_weight(1)
        save_fold_best_epochs([self.row(1, 40)], self.save_path, self.config)
        self.make_weight(2)
        other = SimpleNamespace(**{**vars(self.config), 'epochs': 100})
        with self.assertRaises(ValueError):
            save_fold_best_epochs([self.row(2, 50)], self.save_path, other)


class LoadConfigTests(unittest.TestCase):
    def parse(self, *argv):
        with mock.patch.object(sys, 'argv', ['dl_cls_train.py', *argv]):
            return dl_cls_config.load_config()

    def test_writer_comment_names_search_setting(self):
        config = self.parse('--lr', '2e-5', '--backbone_lr_ratio', '0.1')
        self.assertEqual(config.writer_comment, f'{Config.DL_COMMENT_WRITER_BASE}_lr2e-05_bb0.1')

    def test_default_setting_is_config_setting(self):
        self.assertEqual(self.parse().writer_comment, Config.DL_COMMENT_WRITER)

    def test_folds_default_to_all(self):
        self.assertEqual(self.parse('--stage', 'folds').folds, list(range(1, Config.DL_NUM_FOLDS + 1)))

    def test_fold_subset_only_for_fold_stage(self):
        self.assertEqual(self.parse('--stage', 'folds', '--folds', '3', '1').folds, [1, 3])
        with self.assertRaises(ValueError):
            self.parse('--stage', 'all', '--folds', '1')
        with self.assertRaises(ValueError):
            self.parse('--stage', 'folds', '--folds', str(Config.DL_NUM_FOLDS + 1))
        with self.assertRaises(ValueError):
            self.parse('--stage', 'folds', '--folds', '1', '1')


class TinyClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Linear(2, 2)
        self.classifier = torch.nn.Linear(2, 3)


class RefitScheduleTests(unittest.TestCase):
    """refit 은 fold 학습의 학습률 곡선을 그대로 따라가다 종료 epoch 에서 멈춘다."""

    def config(self, model_path):
        return SimpleNamespace(head_warmup_epochs=0, warmup_epochs=10, warmup_decay=0.01, min_lr=1e-8, lr=1e-4,
                               backbone_lr_ratio=1.0, scheduler='cosine', optimizer='AdamW', epochs=150, num_classes=3,
                               loss_function='CE', writer_comment='t', model_path=model_path, save_model=False)

    @staticmethod
    def lrs(optimizer, scheduler, epochs):
        values = []
        for _ in range(epochs):
            values.append(optimizer.param_groups[1]['lr'])
            scheduler.step()
        return values

    def run_refit(self, config, end_epoch):
        recorded = {}

        def fake_train_phase(config, model, train_loader, val_loader, criterion, optimizer, scheduler, writer, name,
                             phase, start_epoch, end_epoch):
            recorded['lrs'] = self.lrs(optimizer, scheduler, end_epoch - start_epoch + 1)
            return model

        with mock.patch.object(dl_cls_train, 'create_model', return_value=TinyClassifier()), \
                mock.patch.object(dl_cls_train, 'calculate_class_weights', return_value=torch.ones(3)), \
                mock.patch.object(dl_cls_train, 'SummaryWriter'), \
                mock.patch.object(dl_cls_train, 'train_phase', side_effect=fake_train_phase), \
                mock.patch('builtins.print'):
            dl_cls_train.refit(config, SimpleNamespace(dataset=[0] * 4), end_epoch)
        return recorded['lrs']

    def test_follows_fold_schedule_up_to_end_epoch(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self.config(tmp)
            refit_lrs = self.run_refit(config, 38)

            with mock.patch('builtins.print'):
                optimizer = dl_cls_train.setup_optimizer(TinyClassifier(), config, phase='full_training')
            fold_scheduler = dl_cls_train.setup_scheduler(optimizer, config, phase='full_training', total_epochs=config.epochs)
            self.assertEqual(refit_lrs, self.lrs(optimizer, fold_scheduler, 38))

    def test_end_epoch_beyond_schedule_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                self.run_refit(self.config(tmp), 151)


if __name__ == '__main__':
    unittest.main()
