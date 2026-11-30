# HỆ THỐNG THỊ GIÁC MÁY TÍNH NHẬN DIỆN BIỂN BÁO GIAO THÔNG VIỆT NAM

Hệ thống được thiết kế theo kiến trúc **5 bước tường minh (Modular & Explainable Computer Vision)**. Mỗi bước được xây dựng thành một file module độc lập, toàn bộ dữ liệu trung gian của từng bước đều được lưu trữ riêng biệt, và ảnh kết quả sau cùng được tập trung tại một nơi duy nhất.

---

## 📁 Cấu Trúc Thư Mục Hệ Thống Mới

```text
TGMT_verChung/
├── configs/
│   ├── class_map.csv            # Bảng ánh xạ ID và tên 82 lớp biển báo
│   └── via.yaml                 # Cấu hình dataset
├── datasets/                    # [DỮ LIỆU ĐƯỢC QUẢN LÝ TẬP TRUNG]
│   ├── raw/
│   ├── Traffic-sign-detection-VietNam.zip
│   └── bien_mau/                # [MỚI] 295 ảnh đồ họa chuẩn Bộ GTVT (QCVN 41:2019/BGTVT)
├── models/
│   ├── best.pt                  # Trọng số mô hình YOLO11n
│   └── best.onnx                # Bản ONNX (được ưu tiên nạp nếu có)
│
├── input/                       # [NƠI ĐẶT ẢNH GỐC CẦN NHẬN DIỆN]
│   ├── huong_dan_dat_anh.txt
│   ├── 0108.jpg
│   ├── image.png
│   ├── sample.jpg
│   └── ... (Các ảnh .png, .jpg, .webp khác)
│
├── output/                      # [KẾT QUẢ ĐẦU RA PHÂN CẤP TỪNG BƯỚC]
│   ├── step1_color_filter/      # Kết quả Bước 1: Ảnh mặt nạ màu (Mask Đỏ, Xanh, Vàng)
│   ├── step2_shape_detection/   # Kết quả Bước 2: Bounding Box YOLO + contour hình học (Tròn / Tam giác / Chữ nhật)
│   ├── step3_roi_crops/         # Kết quả Bước 3: Từng ảnh con ROI và ảnh cân chuẩn CLAHE
│   ├── step4_feature_extraction/# Kết quả Bước 4: Ảnh nhị phân hóa Otsu tách rời số & biểu tượng lõi
│   ├── step5_classification/    # Kết quả Bước 5: Báo cáo phân tích (.txt) và dữ liệu (.json) theo QCVN 41
│   └── final_results/           # [ẢNH KẾT QUẢ SAU CÙNG Ở 1 NƠI DUY NHẤT] (Vẽ bounding box & nhãn tiếng Việt)
│
├── pipeline/                    # [MỖI BƯỚC LÀ 1 FILE MODULE ĐỘC LẬP]
│   ├── __init__.py
│   ├── step1_color_filter.py    # Bước 1: Lọc màu quang học trong không gian HSV
│   ├── step2_shape_detector.py  # Bước 2: YOLO đề xuất ROI + phân tích contour trên mask màu Bước 1
│   ├── step3_roi_extractor.py   # Bước 3: Cắt ROI & Cân chuẩn ánh sáng CLAHE
│   ├── step4_feature_extractor.py # Bước 4: Nhị phân hóa Otsu & Bóc tách đặc trưng
│   ├── step5_classifier.py      # Bước 5: Động cơ luật, phân nhóm theo mã QCVN 41, đối chiếu hình học
│   ├── template_matcher.py      # [MỚI] So khớp đối chiếu 295 biển mẫu đồ họa chuẩn QCVN 41
│   ├── visualizer.py            # Vẽ nhãn, gắn icon biển mẫu đồ họa chuẩn và lưu kết quả
│   ├── io_utils.py              # Đọc/ghi ảnh an toàn với tên file tiếng Việt, nạp font
│   └── pipeline_runner.py       # Bộ điều phối luồng 5 bước và lưu trung gian
│
├── scripts/                     # [CÁC SCRIPT CHẠY HỆ THỐNG]
│   ├── run_single.py            # Script chạy riêng từng ảnh (hỗ trợ tương tác chọn số)
│   ├── run_all.py               # Script chạy toàn bộ ảnh trong input/
│   ├── predict.py               # CLI nhận diện nhanh bằng YOLO thuần
│   ├── train.py                 # Script huấn luyện lại mô hình YOLO
│   └── benchmark_colab.py       # Script benchmark trên Colab
│
├── notebooks/                   # [NOTEBOOK HUẤN LUYỆN & BENCHMARK]
│   ├── train_vietnam_traffic_signs_colab.ipynb
│   └── benchmark_colab.ipynb
│
├── run_single.bat               # Click đúp để chạy riêng từng ảnh
├── run_all.bat                  # Click đúp để quét và chạy toàn bộ ảnh
└── run.bat                      # Bảng menu chọn chức năng tổng hợp
```

---

## ⚙️ Cơ Chế Hoạt Động Tóm Tắt

| Bước | Kỹ thuật | Vai trò trong kết quả |
|------|----------|------------------------|
| 1 | Lọc màu HSV (Đỏ / Xanh lam / Vàng) + mở hình thái học | Tạo mặt nạ màu, chuyển sang Bước 2 |
| 2 | YOLO11n đề xuất box; contour + `approxPolyDP` + độ tròn trên mặt nạ màu | Vị trí biển, tỷ lệ phủ màu, hình dạng (Tròn / Tam giác / Chữ nhật) |
| 3 | Cắt ROI + CLAHE trên kênh L (LAB) | Chuẩn hóa ánh sáng cho Bước 4–5 |
| 4 | Nhị phân hóa Otsu + đếm thành phần nét | Số nét ký tự, tỷ lệ tiền cảnh (dùng cho luật) |
| 5 | Động cơ luật + so khớp biển mẫu QCVN 41 + phân nhóm theo mã (P, DP, R, W, I) | Nhãn cuối, mã hiệu, nhóm, đối chiếu hình học Khớp / Lệch |

- Nhãn nhận diện chính đến từ YOLO; các bước thị giác máy tính truyền thống dùng để **kiểm chứng, giải thích và sửa một số nhầm lẫn đã biết**.
- Độ tin cậy hiển thị luôn là độ tin cậy gốc của YOLO. Biển bị luật đổi nhãn được ghi `(luật sửa)` trên ảnh và có lý do chi tiết trong báo cáo `.txt` / `.json`.
- Chi tiết kỹ thuật xem [`SYSTEM_ARCHITECTURE.md`](SYSTEM_ARCHITECTURE.md).

---

## 🚀 Hướng Dẫn Sử Dụng Cục Bộ

### 1. Nơi đặt ảnh cần nhận diện:
Bạn chỉ cần copy hoặc kéo thả bất kỳ file ảnh nào (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, tên file có dấu tiếng Việt vẫn được) vào thư mục:
📁 **[`input/`](file:///d:/TGMT_verChung/input)**

---

### 2. Chạy TOÀN BỘ ảnh trong thư mục:
- Nhấp đúp chuột vào file: **`run_all.bat`**  
- Hoặc gõ lệnh:
  ```powershell
  .\.venv\Scripts\python.exe scripts/run_all.py
  ```
- Hệ thống sẽ quét toàn bộ ảnh, lưu lại toàn bộ kết quả của 5 bước, xuất các ảnh kết quả sau cùng vào `output/final_results/` và tự động mở thư mục lên.

---

### 3. Chạy RIÊNG 1 ảnh cụ thể:
- Nhấp đúp chuột vào file: **`run_single.bat`**  
- Hệ thống sẽ liệt kê danh sách ảnh trong `input/` với số thứ tự `[1]`, `[2]`, `[3]`. Bạn chỉ cần gõ số hoặc kéo thả file ảnh vào cửa sổ.
- Hoặc truyền trực tiếp đường dẫn file ảnh:
  ```powershell
  .\.venv\Scripts\python.exe scripts/run_single.py --image input/sample.jpg
  ```
- Hệ thống sẽ chạy 5 bước, in chi tiết kết quả từng bước và tự động mở bức ảnh kết quả sau cùng.

---

### 4. Menu tiện ích:
Nhấp đúp chuột vào **`run.bat`** để chọn chạy toàn bộ, chạy riêng từng ảnh hoặc mở thư mục kết quả.
