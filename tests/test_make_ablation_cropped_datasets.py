"""crop 창이 무게중심 규칙을 따르고, 창이 비면 최대 연결성분으로 옮겨 가는지 검증한다."""

from pathlib import Path
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data' / 'dataprep' / 'utils'))
from make_ablation_cropped_datasets import choose_window, compute_window, crop_case, verify_radiomics
from make_ablation_pred_masks import VerificationError

SHAPE = (60, 60, 30)
CROP = (10, 10, 4)


def two_clusters():
    """큰 덩어리와 작은 덩어리가 멀리 떨어져 무게중심 창이 둘 다 놓친다."""
    mask = np.zeros(SHAPE, bool)
    mask[50:53, 50:53, 25:28] = True
    mask[5:7, 5:7, 2:4] = True
    return mask


def inside(mask, start, end):
    return int(mask[tuple(slice(s, e) for s, e in zip(start, end))].sum())


class ChooseWindowTests(unittest.TestCase):
    def test_empty_centroid_window_moves_to_largest_component(self):
        mask = two_clusters()
        _, start, end, _ = compute_window(mask, SHAPE, CROP)
        self.assertEqual(inside(mask, start, end), 0)

        _, start, end, _, basis = choose_window(mask, SHAPE, CROP)
        self.assertEqual(basis, 'largest_component')
        self.assertEqual(inside(mask, start, end), 27)

    def test_centroid_window_kept_when_it_holds_mask(self):
        mask = two_clusters()
        mask[28:31, 28:31, 13:16] = True
        expected = compute_window(mask, SHAPE, CROP)
        centroid, start, end, adjusted, basis = choose_window(mask, SHAPE, CROP)
        self.assertEqual(basis, 'centroid')
        self.assertEqual((centroid, start, end, adjusted), expected)

    def test_empty_mask_keeps_image_centre(self):
        mask = np.zeros(SHAPE, bool)
        self.assertEqual(choose_window(mask, SHAPE, CROP)[1:], (*compute_window(mask, SHAPE, CROP)[1:], 'centroid'))


class CropCaseTests(unittest.TestCase):
    def test_record_names_window_basis(self):
        with tempfile.TemporaryDirectory() as tmp:
            for sub, array in (('imagesTr', np.full(SHAPE, 100, np.int16)), ('labelsTr', two_clusters().astype(np.uint8))):
                Path(tmp, sub).mkdir()
                nib.save(nib.Nifti1Image(array, np.eye(4)), str(Path(tmp, sub, f'{sub}.nii.gz')))
            row = {'patient_id': 'a', 'severity': 'severe', 'split': 'train', 'has_gt': False,
                   'new_img_file': 'imagesTr.nii.gz', 'new_label_file': 'labelsTr.nii.gz'}
            record, _, (_, label) = crop_case(row, tmp, CROP)
        self.assertEqual(record['window_basis'], 'largest_component')
        self.assertEqual((record['n_voxel_cropped'], int(label.sum())), (27, 27))


class VerifyRadiomicsTests(unittest.TestCase):
    """특징 추출과 같은 경로로 확인한다. 리샘플링 spacing 과 같은 영상이라 마스크가 리샘플링으로 바뀌지 않는다."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.rows = []
        block = np.zeros((24, 24, 8), np.uint8)
        block[8:14, 8:14, 2:5] = 1
        single = np.zeros_like(block)
        single[12, 12, 4] = 1
        self.add_case('a', 'train', block)
        self.add_case('t', 'val', single)

    def tearDown(self):
        self.tmp.cleanup()

    def add_case(self, case, split, mask):
        images, labels = ('imagesTr', 'labelsTr') if split == 'train' else ('imagesVal', 'labelsVal')
        affine = np.diag([0.3798828125, 0.3798828125, 3.0, 1.0])
        image = np.random.default_rng(len(self.rows)).integers(100, 1200, mask.shape).astype(np.int16)
        for sub, array, name in ((images, image, f'{case}_0001_0000.nii.gz'), (labels, mask, f'{case}_0001.nii.gz')):
            (self.dir / sub).mkdir(exist_ok=True)
            nib.save(nib.Nifti1Image(array, affine), str(self.dir / sub / name))
        self.rows.append({'patient_id': case, 'severity': 'severe', 'split': split, 'has_gt': True,
                          'new_img_file': f'{case}_0001_0000.nii.gz', 'new_label_file': f'{case}_0001.nii.gz'})

    def test_degenerate_test_mask_rescued_by_dilation(self):
        rescued = verify_radiomics(pd.DataFrame(self.rows), str(self.dir), {'t'})
        self.assertEqual(rescued, {'t'})
        self.assertEqual(sorted(p.name for p in (self.dir / 'labelsVal').iterdir()), ['t_0001.nii.gz'])

    def test_case_failing_after_dilation_rejected(self):
        self.add_case('e', 'train', np.zeros((24, 24, 8), np.uint8))
        with self.assertRaises(VerificationError):
            verify_radiomics(pd.DataFrame(self.rows), str(self.dir), {'t'})


if __name__ == '__main__':
    unittest.main()
