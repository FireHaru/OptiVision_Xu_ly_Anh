"""Unit tests độc lập cho Module C, không đọc dataset."""

import unittest

import cv2
import numpy as np
from skimage.feature import peak_local_max

from src.splitting import (
    compute_distance_map, detect_markers, measure_areas, split_and_count,
)


class TestSplitting(unittest.TestCase):
    def _circles(self, *centers):
        mask = np.zeros((128, 128), dtype=np.uint8)
        for center in centers:
            cv2.circle(mask, center, 20, 255, -1)
        return mask

    def _check_contract(self, mask, labels, count):
        self.assertEqual(labels.shape, mask.shape)
        self.assertEqual(labels.dtype, np.int32)
        self.assertIs(type(count), int)
        self.assertTrue(np.all(labels >= 0))
        np.testing.assert_array_equal(labels > 0, mask > 0)
        ids = np.unique(labels[labels > 0])
        self.assertEqual(count, ids.size)
        np.testing.assert_array_equal(ids, np.arange(1, count + 1))
        self.assertEqual(sum(measure_areas(labels).values()), np.count_nonzero(mask))

    def test_all_background(self):
        mask = np.zeros((32, 32), dtype=np.uint8)
        for use_ws in (True, False):
            labels, count = split_and_count(mask, use_watershed=use_ws)
            self.assertEqual(count, 0)
            self._check_contract(mask, labels, count)
            self.assertEqual(measure_areas(labels), {})

    def test_one_nucleus(self):
        mask = self._circles((64, 64))
        for use_ws in (True, False):
            labels, count = split_and_count(mask, use_watershed=use_ws)
            self.assertEqual(count, 1)
            self._check_contract(mask, labels, count)

    def test_two_separate_nuclei(self):
        mask = self._circles((34, 64), (94, 64))
        for use_ws in (True, False):
            labels, count = split_and_count(mask, use_watershed=use_ws)
            self.assertEqual(count, 2)
            self._check_contract(mask, labels, count)

    def test_touching_nuclei_and_marker_distance(self):
        mask = self._circles((44, 64), (84, 64))
        for use_ws, d, expected in ((False, 5, 1), (True, 5, 2), (True, 45, 1)):
            labels, count = split_and_count(mask, use_watershed=use_ws, min_distance=d)
            self.assertEqual(count, expected)
            self._check_contract(mask, labels, count)
            if expected == 2:
                self.assertNotEqual(labels[64, 44], labels[64, 84])

    def test_eight_connectivity(self):
        mask = np.array([[255, 0], [0, 255]], dtype=np.uint8)
        labels, count = split_and_count(mask, use_watershed=False)
        self.assertEqual(count, 1)
        self._check_contract(mask, labels, count)

    def test_fallback_for_small_component(self):
        mask = np.zeros((64, 64), dtype=np.uint8)
        cv2.circle(mask, (30, 30), 8, 255, -1)
        mask[30, 40] = 255
        distance = compute_distance_map(mask)
        raw_peaks = peak_local_max(distance, min_distance=15, threshold_abs=0,
                                  labels=(mask > 0).astype(np.uint8), exclude_border=False)
        self.assertNotIn((30, 40), map(tuple, raw_peaks))
        markers = detect_markers(mask, distance, min_distance=15)
        self.assertGreater(markers[30, 40], 0)
        labels, count = split_and_count(mask, min_distance=15)
        self.assertEqual(count, 2)
        self._check_contract(mask, labels, count)
        np.testing.assert_array_equal(labels[markers > 0], markers[markers > 0])

    def test_border_nucleus(self):
        mask = self._circles((0, 64))
        mask[0, 127] = 255
        labels, count = split_and_count(mask)
        self.assertEqual(count, 2)
        self._check_contract(mask, labels, count)
        self.assertGreater(labels[64, 0], 0)
        self.assertGreater(labels[0, 127], 0)

    def test_all_foreground_and_padding(self):
        mask = np.full((5, 5), 255, dtype=np.uint8)
        expected = np.array([[1,1,1,1,1], [1,2,2,2,1], [1,2,3,2,1],
                             [1,2,2,2,1], [1,1,1,1,1]], dtype=float)
        np.testing.assert_allclose(compute_distance_map(mask), expected)
        for use_ws in (True, False):
            for full in (mask, np.full((1, 1), 255, dtype=np.uint8)):
                labels, count = split_and_count(full, use_watershed=use_ws)
                self.assertEqual(count, 1)
                self._check_contract(full, labels, count)

    def test_more_than_255_labels(self):
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[1::4, 1::4] = 255  # 16 x 16 thành phần rời
        for use_ws in (True, False):
            labels, count = split_and_count(mask, use_watershed=use_ws)
            self.assertEqual(count, 256)
            self.assertEqual(int(labels.max()), 256)
            self._check_contract(mask, labels, count)

    def test_invalid_inputs(self):
        for invalid in ([0, 255], np.zeros((2, 2, 3), dtype=np.uint8),
                        np.zeros((0, 4), dtype=np.uint8), np.zeros((2, 2), dtype=bool),
                        np.zeros((2, 2), dtype=np.float32),
                        np.array([[0, 1, 255]], dtype=np.uint8)):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    split_and_count(invalid)

    def test_invalid_parameters(self):
        mask = np.zeros((2, 2), dtype=np.uint8)
        for invalid in (0, -1, 1.5, True, np.bool_(True), "5"):
            with self.assertRaises(ValueError):
                split_and_count(mask, min_distance=invalid)
        for invalid in (1, "False", None):
            with self.assertRaises(ValueError):
                split_and_count(mask, use_watershed=invalid)

    def test_area_by_label_not_max_id(self):
        labels = np.array([[0, 2, 2], [7, 7, 2]], dtype=np.int32)
        self.assertEqual(measure_areas(labels), {2: 3, 7: 2})
        with self.assertRaises(ValueError):
            measure_areas(np.array([[-1]], dtype=np.int32))

    def test_deterministic_and_input_unchanged(self):
        mask = self._circles((44, 64), (84, 64))
        original = mask.copy()
        mask.flags.writeable = False
        for use_ws in (True, False):
            first, n1 = split_and_count(mask, use_watershed=use_ws)
            second, n2 = split_and_count(mask, use_watershed=use_ws)
            np.testing.assert_array_equal(first, second)
            self.assertEqual(n1, n2)
            np.testing.assert_array_equal(mask, original)
            self.assertFalse(np.shares_memory(mask, first))


if __name__ == "__main__":
    unittest.main()
