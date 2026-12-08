"""Module B: Phân ngưỡng (Bước 4) và Hậu xử lý hình thái học (Bước 5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes


@dataclass(frozen=True)
class SegmentationConfig:
    """Cấu hình cho bước phân ngưỡng và hình thái học."""

    # Bước 4: Phân ngưỡng
    method: Literal["otsu", "adaptive"] = "otsu"
    adaptive_method: Literal["gaussian", "mean"] = "gaussian"
    block_size: int = 35  # Số lẻ >= 3
    c_const: float = -2.0  # Số âm để ngưỡng cao hơn nền cục bộ (nhân sáng trên nền tối)

    # Bước 5: Hình thái học
    use_morphology: bool = True  # Đặt False khi chạy ablation ngày 13/12
    kernel_size: int = 3  # Số lẻ >= 1 (phần tử cấu trúc hình elip)
    apply_opening: bool = True
    apply_closing: bool = True
    fill_holes: bool = True
    min_area: int = 20  # Xóa thành phần liên thông có diện tích nhỏ hơn ngưỡng (pixel)

    def validate(self) -> None:
        if self.method not in ("otsu", "adaptive"):
            raise ValueError(f"method không hợp lệ: {self.method!r}")
        if self.adaptive_method not in ("gaussian", "mean"):
            raise ValueError(f"adaptive_method không hợp lệ: {self.adaptive_method!r}")
        if (
            isinstance(self.block_size, bool)
            or not isinstance(self.block_size, (int, np.integer))
            or self.block_size < 3
            or self.block_size % 2 == 0
        ):
            raise ValueError("block_size phải là số nguyên lẻ >= 3.")
        if (
            isinstance(self.c_const, bool)
            or not isinstance(self.c_const, (int, float, np.number))
            or not np.isfinite(float(self.c_const))
        ):
            raise ValueError("c_const phải là số thực hữu hạn.")
        if (
            isinstance(self.kernel_size, bool)
            or not isinstance(self.kernel_size, (int, np.integer))
            or self.kernel_size < 1
            or self.kernel_size % 2 == 0
        ):
            raise ValueError("kernel_size phải là số nguyên lẻ >= 1.")
        if (
            isinstance(self.min_area, bool)
            or not isinstance(self.min_area, (int, np.integer))
            or self.min_area < 0
        ):
            raise ValueError("min_area phải là số nguyên >= 0.")


def _validate_gray_input(gray: np.ndarray) -> np.ndarray:
    if not isinstance(gray, np.ndarray):
        raise ValueError("Đầu vào gray phải là numpy.ndarray.")
    if gray.ndim != 2:
        raise ValueError(f"Đầu vào gray phải là ảnh 2D, nhận được shape={gray.shape}.")
    if gray.size == 0:
        raise ValueError("Đầu vào gray không được rỗng.")
    if gray.dtype != np.uint8:
        raise ValueError(f"Đầu vào gray phải có kiểu uint8, nhận được dtype={gray.dtype}.")
    return np.ascontiguousarray(gray, dtype=np.uint8)


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Xóa các vùng sáng có diện tích nhỏ hơn min_area (pixel)."""
    binary = (mask > 0).astype(np.uint8)
    if min_area <= 0:
        return binary * np.uint8(255)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if num_labels <= 1:
        return np.zeros_like(mask, dtype=np.uint8)

    keep = np.zeros(num_labels, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.ascontiguousarray(keep[labels].astype(np.uint8) * np.uint8(255))


def threshold_image(
    gray: np.ndarray,
    config: SegmentationConfig | None = None,
) -> np.ndarray:
    """Bước 4: Phân ngưỡng ảnh xám uint8 thành mask nhị phân thô {0, 255}."""
    cfg = config if config is not None else SegmentationConfig()
    gray = _validate_gray_input(gray)
    cfg.validate()

    # Ảnh phẳng hoàn toàn (không có tương phản giữa nhân và nền)
    if int(gray.min()) == int(gray.max()):
        return np.zeros_like(gray, dtype=np.uint8)

    if cfg.method == "otsu":
        _, raw_mask = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return np.ascontiguousarray(raw_mask, dtype=np.uint8)

    adaptive_flag = (
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        if cfg.adaptive_method == "gaussian"
        else cv2.ADAPTIVE_THRESH_MEAN_C
    )
    raw_mask = cv2.adaptiveThreshold(
        gray,
        255,
        adaptive_flag,
        cv2.THRESH_BINARY,
        int(cfg.block_size),
        float(cfg.c_const),
    )
    return np.ascontiguousarray(raw_mask, dtype=np.uint8)


def refine_mask(
    raw_mask: np.ndarray,
    config: SegmentationConfig | None = None,
) -> np.ndarray:
    """Bước 5: Opening -> xóa vùng nhỏ -> Closing -> lấp lỗ."""
    cfg = config if config is not None else SegmentationConfig()
    cfg.validate()
    if not isinstance(raw_mask, np.ndarray) or raw_mask.ndim != 2 or raw_mask.size == 0:
        raise ValueError("raw_mask phải là mảng 2D không rỗng.")

    mask = np.ascontiguousarray((raw_mask > 0).astype(np.uint8) * np.uint8(255))

    if not cfg.use_morphology:
        return mask

    kernel = None
    if cfg.kernel_size > 1:
        k = int(cfg.kernel_size)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    # 1. Opening: xóa đốm nhiễu nhỏ ngoài nền và tách cầu nối mảnh
    if cfg.apply_opening and kernel is not None:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # 2. Xóa các đối tượng có diện tích nhỏ hơn ngưỡng min_area
    if cfg.min_area > 0:
        mask = remove_small_components(mask, int(cfg.min_area))

    # 3. Closing nhẹ: nối khe hẹp đứt gãy trên biên nhân
    if cfg.apply_closing and kernel is not None:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 4. Lấp lỗ đen nằm bên trong nhân tế bào
    if cfg.fill_holes:
        mask = binary_fill_holes(mask > 0).astype(np.uint8) * np.uint8(255)

    return np.ascontiguousarray(mask, dtype=np.uint8)


def segment(
    gray: np.ndarray,
    config: SegmentationConfig | None = None,
) -> np.ndarray:
    """Hàm chuẩn của Module B: preprocess(image) -> gray_uint8 -> segment(gray) -> binary_mask."""
    cfg = config if config is not None else SegmentationConfig()
    raw_mask = threshold_image(gray, cfg)
    if not cfg.use_morphology:
        return raw_mask
    return refine_mask(raw_mask, cfg)