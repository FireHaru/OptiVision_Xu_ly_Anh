# Tổng hợp Đồ án: Phần Tiền xử lý (Người A)

**Đề tài:** Phân đoạn và đếm nhân tế bào trong ảnh hiển vi bằng phương pháp xử lý ảnh cổ điển (Data Science Bowl 2018 - BBBC038).  
**Vai trò:** Người A — Dữ liệu và tiền xử lý (Bước 1–3).  
**Tập dữ liệu đánh giá:** `outputs/splits/val.csv` (100 ảnh: 17 nền sáng, 83 nền tối).

---

## 1. Lý thuyết & Quy trình từng bước (`src/preprocessing.py`)

### Bước 1: Chuyển ảnh xám & Đảo nền (`invert="auto"`)
- **Nguyên lý:** Chuyển ảnh RGB/BGR sang ảnh xám theo tổng có trọng số kênh màu. Vì tập dữ liệu gồm cả ảnh nền tối (huỳnh quang) và nền sáng (nhuộm mô), cần chuẩn hóa để **nhân tế bào luôn là vùng sáng** trên nền tối trước khi phân ngưỡng.
- **Cách làm:** Lấy mẫu 5% viền ảnh (`border_fraction=0.05`), tính `median` cường độ sáng vùng viền. Nếu `median >= 127` (`invert_threshold=127`), thực hiện đảo mức xám (`255 - gray`).

### Bước 2: CLAHE (`clahe=True`, `clip_limit`, `tile_grid_size`)
- **Nguyên lý:** Chia ảnh thành các ô lưới (`tile_grid_size`), cân bằng histogram cục bộ trên từng ô nhưng giới hạn đỉnh histogram (`clip_limit`) để tránh khuếch đại nhiễu ở vùng nền đồng nhất, sau đó nội suy song tuyến tính giữa các ô.
- **Tác dụng:** Tăng độ tương phản cục bộ, làm nổi bật các nhân tế bào mờ hoặc vùng có ánh sáng không đều.

### Bước 3: Lọc khử nhiễu (`denoise`: `median` vs `gaussian`)
- **Lọc Gaussian (`cv2.GaussianBlur`):** Tích chập với nhân phân bố chuẩn ($\sigma$, `ksize`). Làm mượt nhiễu tốt nhưng có xu hướng làm mờ nhẹ biên nhân khi cửa sổ lớn.
- **Lọc Median (`cv2.medianBlur`):** Lấy trung vị trong cửa sổ `ksize x ksize`. Khử nhiễu hạt tốt và **bảo toàn biên nhân** sắc nét hơn.

---

## 2. Lý thuyết các thông số đánh giá

- **`CNR` (Contrast-to-Noise Ratio — Tỷ số tương phản trên nhiễu):**
  $$\text{CNR} = \frac{\mu_{\text{fg}} - \mu_{\text{bg}}}{\sigma_{\text{bg}}}$$
  Đo mức độ tách biệt giữa nhân ($\mu_{\text{fg}}$) và nền ($\mu_{\text{bg}}$) so với độ nhiễu nền ($\sigma_{\text{bg}}$). `CNR > 0` chứng tỏ nhân sáng hơn nền; càng cao càng dễ phân ngưỡng.
- **`bg_std` ($\sigma_{\text{bg}}$ — Độ lệch chuẩn vùng nền):**
  Đo độ biến động (nhiễu) của các pixel vùng nền. Càng thấp nghĩa là nền càng phẳng, ổn định, ít nhiễu giả.
- **`AUC` (Area Under the ROC Curve):**
  Đo khả năng phân tách mức xám giữa pixel nhân và pixel nền theo mask thật ($[0, 1]$, càng gần `1.0` càng tốt).

---

## 3. Kết quả thực nghiệm trên tập `val` (100 ảnh)

### Thí nghiệm 1: CLAHE (cố định `tileGridSize=(8, 8)`, lọc `Median 3x3`)
| Cấu hình | `CNR` | `bg_std` | `AUC` | `fg > bg` |
| :--- | :---: | :---: | :---: | :---: |
| `CLAHE_off` | 13.5062 | 6.58 | 0.98759 | 100/100 |
| `CLAHE_on (clipLimit=1.0)` | 12.3912 | 9.14 | 0.98881 | 100/100 |
| `CLAHE_on (clipLimit=2.0)` | 11.1025 | 11.41 | 0.98870 | 100/100 |
| `CLAHE_on (clipLimit=4.0)` | 9.2989 | 14.73 | 0.98774 | 100/100 |

### Thí nghiệm 2: Lọc nhiễu (cố định CLAHE `clipLimit=2.0`, `tileGridSize=(8, 8)`)
| Cấu hình | `CNR` | `bg_std` | `AUC` | `fg > bg` |
| :--- | :---: | :---: | :---: | :---: |
| `No_filter` (mốc không lọc) | 10.4864 | 11.66 | 0.98856 | 100/100 |
| `Gaussian 3x3 (sigma=0.7)` | 10.7638 | 11.57 | 0.98873 | 100/100 |
| `Gaussian 5x5 (sigma=1.0)` | 10.4823 | 11.62 | 0.98868 | 100/100 |
| `Gaussian 7x7 (sigma=1.5)` | 9.8712 | 11.75 | 0.98837 | 100/100 |
| `Median 3x3` | 11.1025 | 11.41 | 0.98870 | 100/100 |
| `Median 5x5` | 11.3168 | 11.10 | 0.98861 | 100/100 |
| `Median 7x7` | 11.3894 | 10.79 | 0.98813 | 100/100 |

### Thí nghiệm 3: Kiểm tra Đảo ảnh tự động (`invert="auto"`)
- Nhóm `bright` (nền sáng): **17/17 (100%)** ảnh có nhân sáng hơn nền.
- Nhóm `dark` (nền tối): **83/83 (100%)** ảnh có nhân sáng hơn nền.

### Thí nghiệm 4: Mở rộng Sweep `tileGridSize` & `clipLimit` (Top cấu hình tốt nhất)
| `clip_limit` | `tile_grid_size` | Bộ lọc (`ksize=3`) | `AUC` | `CNR` | `bg_std` |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **2.0** | **(16, 16)** | **Gaussian (`sigma=0.7`)** | **0.99043** | 11.6572 | 11.39 |
| **2.0** | **(16, 16)** | **Median** | **0.99038** | **12.0850** | **11.18** |

---

## 4. Kết luận: Cấu hình tối ưu đề xuất

- **Thông số chốt:** `invert="auto"`, `clahe=True`, `clip_limit=2.0`, `tile_grid_size=(16, 16)`, `denoise="median"`, `median_ksize=3`.
- **Khác biệt so với mặc định ban đầu:** Chỉ đổi `tile_grid_size` từ `(8, 8)` sang `(16, 16)`, giúp `AUC` tăng từ `0.98870` lên `0.99038` và `CNR` tăng từ `11.1025` lên `12.0850`.
- **Lý do:** Đảo nền chính xác 100%; lưới `(16, 16)` cân bằng tương phản cục bộ tốt hơn `(8, 8)`; `Median 3x3` giữ `AUC` cao ngang `Gaussian 3x3` nhưng cho `CNR` cao hơn, nền ít nhiễu hơn và bảo toàn biên nhân sắc nét hơn.

---

## 5. Các file Output đã tạo (`outputs/preprocess_experiments/`)

- `clahe_survey.csv`, `filter_survey.csv`, `auto_invert_check.csv`
- `survey_charts.png` (biểu đồ so sánh các chỉ số)
- `clahe_survey_visual.png`, `filter_survey_visual.png` (ảnh minh họa trực quan các cấu hình khảo sát)
- `best_config_comparison.png` (ảnh so sánh cấu hình cũ `(8, 8)` và tối ưu `(16, 16)`)
