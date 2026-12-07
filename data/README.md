# Dữ liệu

Tải bộ stage1_train của Data Science Bowl 2018 / BBBC038 từ Kaggle hoặc nguồn BBBC038 tương ứng, rồi giải nén theo cấu trúc:

```text
data/
└── stage1_train/
    ├── <image_id>/
    │   ├── images/   # đúng một ảnh
    │   └── masks/    # một file mask cho mỗi nhân
    └── ...
```

Notebook 01 tìm các thư mục ảnh/mask con trực tiếp trong data/stage1_train. Không commit ảnh gốc, mask gốc, file ZIP, API token hoặc kaggle.json lên GitHub; .gitignore đã loại trừ nội dung dữ liệu.
