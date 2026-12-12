"""Module C: tách nhân, gán nhãn, đếm và đo diện tích (bước 6–8)."""

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.feature import peak_local_max
from skimage.measure import label, regionprops
from skimage.segmentation import watershed


def _validate_binary_mask(binary_mask: np.ndarray) -> None:
    if not isinstance(binary_mask, np.ndarray):
        raise ValueError("binary_mask phải là numpy.ndarray.")
    if binary_mask.ndim != 2 or binary_mask.size == 0:
        raise ValueError("binary_mask phải là mảng 2D không rỗng.")
    if binary_mask.dtype != np.uint8:
        raise ValueError("binary_mask phải có dtype uint8.")
    if not np.all((binary_mask == 0) | (binary_mask == 255)):
        raise ValueError("binary_mask chỉ được chứa 0 và 255.")


def _validate_min_distance(min_distance: int) -> None:
    if (isinstance(min_distance, (bool, np.bool_))
            or not isinstance(min_distance, (int, np.integer))
            or min_distance < 1):
        raise ValueError("min_distance phải là số nguyên >= 1.")


def connected_components_baseline(binary_mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Gán nhãn thành phần liên thông 8, không dùng Watershed."""
    labels, count = label(
        binary_mask > 0, background=0, connectivity=2, return_num=True
    )
    return labels.astype(np.int32), int(count)


def compute_distance_map(binary_mask: np.ndarray) -> np.ndarray:
    """EDT theo pixel; coi vùng ngoài ảnh là nền (padding 1 pixel)."""
    foreground = binary_mask > 0
    padded = np.pad(foreground, 1, mode="constant", constant_values=False)
    return distance_transform_edt(padded)[1:-1, 1:-1]


def detect_markers(binary_mask: np.ndarray, distance: np.ndarray,
                   min_distance: int = 5) -> np.ndarray:
    """Tìm đỉnh EDT; bổ sung marker cho thành phần liên thông chưa có seed."""
    _validate_min_distance(min_distance)
    foreground = binary_mask > 0
    components, n_components = label(foreground, connectivity=2, return_num=True)
    markers = np.zeros(binary_mask.shape, dtype=np.int32)
    coordinates = peak_local_max(
        distance, min_distance=int(min_distance), threshold_abs=0,
        labels=foreground.astype(np.uint8), exclude_border=False,
    )
    for i, (r, c) in enumerate(coordinates, start=1):
        markers[r, c] = i

    # Bảo đảm mọi thành phần foreground đều có ít nhất một marker.
    covered = set(components[markers > 0])
    next_id = len(coordinates) + 1
    for component_id in range(1, n_components + 1):
        if component_id not in covered:
            positions = np.flatnonzero(components == component_id)
            best = positions[np.argmax(distance.ravel()[positions])]
            markers.flat[best] = next_id
            next_id += 1
    return markers


def apply_watershed(binary_mask: np.ndarray, distance: np.ndarray,
                    markers: np.ndarray) -> tuple[np.ndarray, int]:
    """Lan nhãn từ marker trên -EDT, không làm mất pixel foreground."""
    labels = watershed(
        -distance, markers=markers, mask=binary_mask > 0,
        connectivity=2, watershed_line=False,
    ).astype(np.int32)
    count = int(np.unique(labels[labels > 0]).size)
    return labels, count


def split_and_count(binary_mask: np.ndarray, *, min_distance: int = 5,
                    use_watershed: bool = True) -> tuple[np.ndarray, int]:
    """Nhận mask 2D uint8 {0,255}; trả label_mask int32 và số nhãn dương.

    min_distance=5 là mặc định thực nghiệm, chưa tối ưu trên validation.
    use_watershed=False dùng baseline liên thông 8 trên cùng foreground.
    Không thay đổi input. Các helper phía trên nhận dữ liệu trung gian hợp lệ.
    """
    _validate_binary_mask(binary_mask)
    _validate_min_distance(min_distance)
    if not isinstance(use_watershed, (bool, np.bool_)):
        raise ValueError("use_watershed phải là boolean.")

    if not np.any(binary_mask):
        return np.zeros(binary_mask.shape, dtype=np.int32), 0
    if not use_watershed:
        return connected_components_baseline(binary_mask)

    distance = compute_distance_map(binary_mask)
    markers = detect_markers(binary_mask, distance, min_distance)
    return apply_watershed(binary_mask, distance, markers)


def measure_areas(label_mask: np.ndarray) -> dict[int, int]:
    """Trả {label_id: số pixel} cho mỗi nhãn dương; bỏ qua nền 0."""
    if (not isinstance(label_mask, np.ndarray) or label_mask.ndim != 2
            or label_mask.size == 0):
        raise ValueError("label_mask phải là mảng 2D không rỗng.")
    if not np.issubdtype(label_mask.dtype, np.integer) or np.any(label_mask < 0):
        raise ValueError("label_mask phải chứa nhãn nguyên không âm.")
    return {int(region.label): int(region.area) for region in regionprops(label_mask)}
