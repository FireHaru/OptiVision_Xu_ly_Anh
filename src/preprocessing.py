"""Tiền xử lý ảnh xám cho pipeline phân đoạn nhân tế bào cổ điển."""

import cv2
import numpy as np


def preprocess(
    image,
    *,
    color_order="BGR",
    invert="auto",
    invert_threshold=127,
    border_fraction=0.05,
    clahe=True,
    clip_limit=2.0,
    tile_grid_size=(16, 16),
    denoise="median",
    gaussian_ksize=3,
    gaussian_sigma=1.0,
    median_ksize=3,
):
    """Trả về gray_uint8; đảo nền sáng để nhân có xu hướng sáng.

    image: ndarray xám, BGR/BGRA (mặc định OpenCV), hoặc RGB/RGBA.
    invert: True, False hoặc 'auto' dựa trên median vùng viền.
    denoise: 'none', 'gaussian' hoặc 'median'.
    """
    image = np.asarray(image)

    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        code = cv2.COLOR_RGB2GRAY if color_order.upper() == "RGB" else cv2.COLOR_BGR2GRAY
        gray = cv2.cvtColor(image, code)
    elif image.ndim == 3 and image.shape[2] == 4:
        code = cv2.COLOR_RGBA2GRAY if color_order.upper() == "RGBA" else cv2.COLOR_BGRA2GRAY
        gray = cv2.cvtColor(image, code)
    else:
        raise ValueError(f"Định dạng ảnh không hỗ trợ: shape={image.shape}")

    if gray.dtype != np.uint8:
        gray = gray.astype(np.float32)
        lo, hi = float(gray.min()), float(gray.max())
        if hi <= lo:
            gray = np.zeros(gray.shape, dtype=np.uint8)
        else:
            gray = np.clip((gray - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)

    if invert == "auto":
        h, w = gray.shape
        b = max(1, int(min(h, w) * border_fraction))
        border = np.concatenate((
            gray[:b, :].ravel(), gray[-b:, :].ravel(),
            gray[:, :b].ravel(), gray[:, -b:].ravel(),
        ))
        should_invert = float(np.median(border)) >= invert_threshold
    elif isinstance(invert, (bool, np.bool_)):
        should_invert = bool(invert)
    else:
        raise ValueError("invert phải là 'auto', True hoặc False")

    if should_invert:
        gray = 255 - gray

    if clahe:
        op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        gray = op.apply(gray)

    if denoise == "gaussian":
        if gaussian_ksize < 1 or gaussian_ksize % 2 == 0:
            raise ValueError("gaussian_ksize phải là số lẻ dương")
        gray = cv2.GaussianBlur(
            gray, (gaussian_ksize, gaussian_ksize), sigmaX=gaussian_sigma
        )
    elif denoise == "median":
        if median_ksize < 3 or median_ksize % 2 == 0:
            raise ValueError("median_ksize phải lẻ và ít nhất là 3")
        gray = cv2.medianBlur(gray, median_ksize)
    elif denoise != "none":
        raise ValueError("denoise phải là 'none', 'gaussian' hoặc 'median'")

    return np.ascontiguousarray(gray, dtype=np.uint8)
