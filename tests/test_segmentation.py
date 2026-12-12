import unittest
import cv2
import numpy as np

from src.segmentation import SegmentationConfig, segment, threshold_image


class TestSegmentation(unittest.TestCase):
    def _make_synthetic_nuclei(self) -> np.ndarray:
        """Tạo ảnh tổng hợp nền tối (20) với 2 hình tròn nhân sáng (210)."""
        img = np.full((128, 128), 20, dtype=np.uint8)
        cv2.circle(img, (40, 64), 16, 210, -1)
        cv2.circle(img, (90, 64), 16, 210, -1)
        return img

    def test_contract_and_invalid_inputs(self) -> None:
        gray = self._make_synthetic_nuclei()
        mask = segment(gray)
        self.assertEqual(mask.shape, gray.shape)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(set(np.unique(mask).tolist()), {0, 255})

        # Ảnh màu 3 kênh phải báo lỗi
        with self.assertRaises(ValueError):
            segment(np.zeros((64, 64, 3), dtype=np.uint8))

        # Ảnh float không phải uint8 phải báo lỗi
        with self.assertRaises(ValueError):
            segment(np.zeros((64, 64), dtype=np.float32))

        # block_size chẵn hoặc < 3, kernel_size chẵn phải báo lỗi
        with self.assertRaises(ValueError):
            segment(gray, SegmentationConfig(method="adaptive", block_size=20))
        with self.assertRaises(ValueError):
            segment(gray, SegmentationConfig(method="adaptive", block_size=1))
        with self.assertRaises(ValueError):
            segment(gray, SegmentationConfig(kernel_size=2))

    def test_flat_images_do_not_crash(self) -> None:
        for method in ("otsu", "adaptive"):
            for val in (0, 255):
                flat = np.full((64, 64), val, dtype=np.uint8)
                mask = segment(flat, SegmentationConfig(method=method))
                self.assertEqual(mask.shape, flat.shape)
                self.assertEqual(mask.dtype, np.uint8)
                self.assertEqual(int(mask.max()), 0)

    def test_otsu_separates_synthetic_nuclei(self) -> None:
        gray = self._make_synthetic_nuclei()
        gt = gray > 100
        pred = segment(gray, SegmentationConfig(method="otsu", use_morphology=True)) > 0
        iou = np.logical_and(gt, pred).sum() / np.logical_or(gt, pred).sum()
        self.assertGreater(iou, 0.95)

    def test_adaptive_handles_uneven_illumination(self) -> None:
        # Tạo nền có gradient chiếu sáng từ trái sang phải
        gradient = np.tile(np.linspace(10, 120, 128, dtype=np.uint8), (128, 1))
        img = gradient.copy()
        cv2.circle(img, (32, 64), 12, 180, -1)
        cv2.circle(img, (96, 64), 12, 230, -1)

        for adaptive_method in ("gaussian", "mean"):
            cfg = SegmentationConfig(
                method="adaptive",
                adaptive_method=adaptive_method,
                block_size=41,
                c_const=-15.0,
                min_area=30,
            )
            mask = segment(img, cfg)
            self.assertGreater(int((mask > 0).sum()), 500)
            self.assertEqual(mask[64, 32], 255)
            self.assertEqual(mask[64, 96], 255)

    def test_morphology_removes_noise_and_fills_holes(self) -> None:
        img = np.full((128, 128), 15, dtype=np.uint8)
        # Nhân lớn có lỗ đen ở giữa
        cv2.circle(img, (64, 64), 22, 220, -1)
        cv2.circle(img, (64, 64), 6, 15, -1)
        # Đốm nhiễu nhỏ ngoài nền (3x3 = 9 pixel < min_area)
        img[10:13, 10:13] = 220

        cfg = SegmentationConfig(
            method="otsu", use_morphology=True, kernel_size=3, min_area=25, fill_holes=True
        )
        raw = threshold_image(img, cfg)
        self.assertEqual(raw[64, 64], 0)
        self.assertEqual(raw[11, 11], 255)

        mask = segment(img, cfg)
        self.assertEqual(mask[64, 64], 255)  # Lỗ ở tâm đã được lấp
        self.assertEqual(mask[11, 11], 0)    # Đốm nhiễu nhỏ đã bị xóa

    def test_ablation_flag_disables_morphology(self) -> None:
        img = self._make_synthetic_nuclei()
        img[10:13, 10:13] = 210  # Thêm đốm nhiễu nhỏ để đảm bảo morph != raw
        cv2.circle(img, (40, 64), 4, 20, -1)  # Thêm lỗ nhỏ trong nhân

        cfg_raw = SegmentationConfig(method="otsu", use_morphology=False)
        cfg_morph = SegmentationConfig(method="otsu", use_morphology=True)
        out_raw = segment(img, cfg_raw)
        out_morph = segment(img, cfg_morph)
        self.assertTrue(np.array_equal(out_raw, threshold_image(img, cfg_raw)))
        self.assertFalse(np.array_equal(out_raw, out_morph))


if __name__ == "__main__":
    unittest.main()