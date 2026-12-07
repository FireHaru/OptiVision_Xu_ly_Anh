# Phân đoạn và đếm nhân tế bào

Đồ án xử lý ảnh trên Data Science Bowl 2018 / BBBC038. Đầu vào là ảnh hiển vi; đầu ra dự kiến là mask gán nhãn từng nhân (0 là nền, mỗi nhân một số nguyên) và số nhân.

## Cấu trúc

```text
data/                 Dữ liệu cục bộ, không đưa lên Git
notebooks/            Notebook theo từng sản phẩm
src/                  Hàm dùng chung cho pipeline
outputs/
  splits/             Danh sách train/val/test (seed cố định)
  instance_masks/     Mask nhãn tái tạo từ các mask gốc
  figures/            Hình thống kê/kiểm tra
```

## Bắt đầu trên Windows

1. Tải và giải nén stage1_train theo hướng dẫn trong data/README.md.
2. Mở thư mục dự án trong VS Code và chọn kernel Python phù hợp.
3. Cài dependencies:

   ```powershell
   py -m pip install -r requirements.txt
   ```

4. Chạy notebook theo thứ tự:
   - notebooks/01_prepare_and_stats.ipynb: tạo mask nhãn, chia tập, thống kê và kiểm tra mẫu.
   - notebooks/02_preprocessing_experiments.ipynb: tiền xử lý, so sánh CLAHE và bộ lọc trên validation.
5. Kết quả được ghi dưới outputs/.

## Quy ước đánh giá

Chia train/validation/test là 70/15/15 với seed cố định. Chỉ dùng train/validation để phát triển và chọn tham số; chạy test một lần ở cuối. Không dùng deep learning. Một đối tượng nhân thật được xem là khớp khi IoU > 0.5 theo quy ước nhóm.

## Git và chia sẻ

Commit code, notebook, tài liệu và các bảng/biểu đồ nhỏ cần cho báo cáo. Không commit dữ liệu ảnh/mask gốc, file ZIP, kaggle.json, virtual environment hoặc mask tái tạo dung lượng lớn. Mỗi thành viên làm trên nhánh riêng rồi ghép vào main.

## Trạng thái

- Đã có notebook chuẩn bị dữ liệu 01_prepare_and_stats.ipynb.
- src/preprocessing.py cung cấp hàm preprocess(image) -> gray_uint8.
- Notebook 02 là bước tiếp theo cho các thí nghiệm tiền xử lý.
