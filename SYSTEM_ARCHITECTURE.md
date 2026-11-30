# HỆ THỐNG THỊ GIÁC MÁY TÍNH NHẬN DIỆN BIỂN BÁO GIAO THÔNG VIỆT NAM
## SYSTEM ARCHITECTURE & TECHNICAL SPECIFICATION (CHO AI MODEL & DEVELOPERS)

> **Mục đích tài liệu:**  
> Tài liệu này mô tả toàn diện kiến trúc kỹ thuật, luồng dữ liệu (Dataflow), các mô-đun xử lý, bảng tham số và cơ chế hoạt động của toàn bộ dự án `TGMT_verChung`.  
> Tài liệu được thiết kế với cấu trúc chuẩn hóa, rõ ràng để bất kỳ mô hình AI (LLM / VLM) hoặc kỹ sư phần mềm nào đọc vào cũng có thể hiểu thấu đáo, tiếp tục bảo trì, tích hợp hoặc mở rộng hệ thống mà không cần giải thích thêm.

---

## 1. TỔNG QUAN HỆ THỐNG (SYSTEM OVERVIEW)

* **Tên hệ thống:** Hệ thống Thị giác Máy tính Nhận diện Biển báo Giao thông Việt Nam (Vietnam Traffic Sign Recognition & Explainable Computer Vision System).
* **Quy chuẩn đối chiếu cốt lõi:** **QCVN 41:2019/BGTVT** (Quy chuẩn Kỹ thuật Quốc gia về Báo hiệu Đường bộ - Bộ Giao thông Vận tải Việt Nam).
* **Kiến trúc cốt lõi:** **Thị giác Máy tính Tường minh 5 bước (Modular & Explainable CV Pipeline)** kết hợp:
  1. **Mô hình Học sâu (Deep Learning):** YOLO11 Nano (`yolo11n`) đã được huấn luyện trên 82 lớp biển báo giao thông Việt Nam thực tế.
  2. **Thị giác máy tính truyền thống (Classical Computer Vision):** Phân tích màu trong không gian HSV, phát hiện hình học/đường biên (Contours), cân bằng sáng thích nghi (CLAHE), phân ngưỡng nhị phân thích nghi (Otsu Thresholding).
  3. **Động cơ luật suy diễn & sửa sai (Rule-based Decision & Anti-hallucination Engine):** Phát hiện và sửa một số nhầm lẫn đã biết của mô hình (xem Bước 5) bằng ràng buộc màu sắc, nét ký tự và so khớp mẫu. Độ tin cậy gốc của YOLO luôn được giữ nguyên; mọi lần sửa đều được ghi rõ lý do trong báo cáo.
  4. **So khớp mẫu chuẩn (Template Matching):** Đối chiếu trực tiếp với kho **295 biển mẫu đồ họa vector chuẩn của Bộ GTVT**, hỗ trợ định danh mã biển chính thức (P.xxx, W.xxx, R.xxx, I.xxx, DP.xxx).

---

## 2. KIẾN TRÚC THƯ MỤC DỰ ÁN (PROJECT REPOSITORY LAYOUT)

```text
D:\TGMT_verChung/
├── configs/
│   ├── class_map.csv               # Bảng ánh xạ 82 lớp: ID, tên tiếng Anh, tên tiếng Việt, số lượng mẫu
│   └── via.yaml                    # Cấu hình dataset Ultralytics YOLO (đường dẫn train/val/test, 82 classes)
│
├── datasets/
│   ├── raw/                        # Bộ dữ liệu gốc (ảnh train/val/test và metadata)
│   ├── Traffic-sign-detection-VietNam.zip
│   └── bien_mau/                   # [295 ảnh đồ họa chuẩn vector 250x250 RGBA của Bộ GTVT]
│       ├── P.101.png, P.102.png... # Nhóm P (Biển cấm)
│       ├── W.201a.png, W.209.png.. # Nhóm W (Biển cảnh báo)
│       ├── R.122.png, R.301b.png.. # Nhóm R (Biển hiệu lệnh)
│       ├── I.401.png, DP.135.png.. # Nhóm I & DP (Biển chỉ dẫn & Hết cấm)
│       └── BienThe/                # Các biển biến thể trọng tải, ghép xe...
│
├── models/
│   ├── best.pt                     # Trọng số mô hình YOLO11n đã huấn luyện
│   └── best.onnx                   # Bản export ONNX (được ưu tiên nạp nếu tồn tại)
│
├── input/                          # Thư mục tiếp nhận ảnh đầu vào cần nhận diện (.jpg, .png, .webp...)
│
├── output/                         # Thư mục lưu trữ kết quả phân tầng 5 bước
│   ├── step1_color_filter/         # Ảnh mặt nạ phân tích màu quang học (HSV)
│   ├── step2_shape_detection/      # Ảnh khoanh vùng hình học và đề xuất ROI
│   ├── step3_roi_crops/            # Ảnh các ROI được cắt rời và ảnh cân chuẩn CLAHE
│   ├── step4_feature_extraction/   # Ảnh nhị phân hóa Otsu tách chữ số và biểu tượng lõi
│   ├── step5_classification/       # Báo cáo phân tích (.txt) và dữ liệu chi tiết (.json)
│   └── final_results/              # [DUY NHẤT] Ảnh sau cùng vẽ Bounding Box, nhãn tiếng Việt & Icon mẫu
│
├── pipeline/                       # Các mô-đun chức năng độc lập của quy trình 5 bước
│   ├── __init__.py
│   ├── step1_color_filter.py       # Bước 1: Lọc màu quang học trong không gian HSV
│   ├── step2_shape_detector.py     # Bước 2: Định vị hình học & Tìm ROI (kết hợp YOLO)
│   ├── step3_roi_extractor.py      # Bước 3: Cắt ROI & Cân chuẩn ánh sáng CLAHE
│   ├── step4_feature_extractor.py  # Bước 4: Nhị phân hóa Otsu & Bóc tách đặc trưng nét vẽ
│   ├── step5_classifier.py         # Bước 5: Phân loại theo QCVN 41, động cơ luật sửa sai
│   ├── template_matcher.py         # So khớp 295 biển mẫu chuẩn và tính similarity
│   ├── visualizer.py               # Thuật toán vẽ nhãn so le chống đè, gắn HUD icon mẫu
│   ├── io_utils.py                 # Đọc/ghi ảnh an toàn Unicode, nạp font tiếng Việt (có cache)
│   └── pipeline_runner.py          # Bộ điều phối luồng thực thi tổng (Pipeline Coordinator)
│
├── src/                            # Thư viện phụ trợ cho chế độ chạy độc lập (Standalone)
│   ├── detector.py                 # Class TrafficSignDetector nạp YOLO và vẽ nhãn Unicode
│   └── explainer.py                # Class phân tích XAI giải thích phổ màu và nhóm luật
│
├── scripts/                        # Các script CLI huấn luyện, dự đoán & benchmark
│   ├── predict.py                  # CLI nhận diện nhanh bằng YOLO thuần
│   ├── run_single.py               # Script chạy 1 ảnh qua 5 bước (có menu chọn ảnh tương tác)
│   ├── run_all.py                  # Script chạy quét toàn bộ ảnh trong input/ qua 5 bước
│   ├── train.py                    # Script huấn luyện lại mô hình YOLO
│   └── benchmark_colab.py          # Script benchmark trên Colab
│
├── notebooks/                      # Notebook huấn luyện & benchmark trên Colab
│   ├── train_vietnam_traffic_signs_colab.ipynb
│   └── benchmark_colab.ipynb
│
├── run_single.bat                  # Shortcut click đúp cho người dùng chạy 1 ảnh
├── run_all.bat                     # Shortcut click đúp quét toàn bộ ảnh
└── run.bat                         # Menu tương tác chính trên Windows
```

---

## 3. QUY TRÌNH 5 BƯỚC THỊ GIÁC MÁY TÍNH (5-STEP PIPELINE DETAILS)

```
              ┌─────────────────────────────────────────────────────────┐
              │                   INPUT IMAGE (BGR)                     │
              └────────────────────────────┬────────────────────────────┘
                                           │
 ┌─────────────────────────────────────────┴─────────────────────────────────────────┐
 │                                                                                   │
 ▼                                                                                   ▼
┌─────────────────────────────────┐                               ┌──────────────────────────────────┐
│      BƯỚC 1: LỌC MÀU HSV        │                               │    BƯỚC 2: ĐỊNH VỊ HÌNH HỌC &    │
│  - Tách dải phổ Đỏ, Xanh, Vàng  │                               │          ĐỀ XUẤT ROI             │
│  - Tạo mặt nạ màu tổng hợp      │                               │  - YOLO11n dự đoán vị trí & nhãn │
│  - Lưu: step1_color_filter/     │──── (combined_mask) ─────────▶│  - Contour trên mask -> hình học │
└─────────────────────────────────┘                               │  - Lưu: step2_shape_detection/   │
                                                                  └─────────────────┬────────────────┘
                                                                                    │ (Bounding Boxes)
                                                                                    ▼
                                                                  ┌──────────────────────────────────┐
                                                                  │     BƯỚC 3: CẮT & CÂN CHUẨN ROI  │
                                                                  │  - Crop từng vùng quan tâm (ROI) │
                                                                  │  - Cân bằng tương phản CLAHE     │
                                                                  │  - Lưu: step3_roi_crops/         │
                                                                  └─────────────────┬────────────────┘
                                                                                    │ (Normalized ROIs)
                                                                                    ▼
                                                                  ┌──────────────────────────────────┐
                                                                  │     BƯỚC 4: BÓC TÁCH ĐẶC TRƯNG   │
                                                                  │  - Nhị phân hóa Otsu Threshold   │
                                                                  │  - Đếm số đường nét Contours     │
                                                                  │  - Tính tỷ lệ điểm ảnh lõi (FG)  │
                                                                  │  - Lưu: step4_feature_extraction/│
                                                                  └─────────────────┬────────────────┘
                                                                                    │ (Binary Features)
                                                                                    ▼
                                                                  ┌──────────────────────────────────┐
                                                                  │   BƯỚC 5: PHÂN LOẠI & SO KHỚP    │
                                                                  │  - Động cơ luật sửa sai          │
                                                                  │  - Đối soát QCVN 41:2019         │
                                                                  │  - Template Matching 295 mẫu GTVT│
                                                                  │  - Xuất file .txt và .json       │
                                                                  │  - Lưu: step5_classification/    │
                                                                  └─────────────────┬────────────────┘
                                                                                    │ (Final Sign Metadata)
                                                                                    ▼
                                                                  ┌──────────────────────────────────┐
                                                                  │      FINAL RESULT VISUALIZER     │
                                                                  │  - Sắp xếp trái -> phải          │
                                                                  │  - Thuật toán chống va chạm nhãn │
                                                                  │  - Gắn icon biển mẫu đồ họa GTVT │
                                                                  │  - Lưu: output/final_results/    │
                                                                  └──────────────────────────────────┘
```

### Chi tiết từng bước kỹ thuật:

#### Bước 1: Lọc màu quang học trong không gian HSV (`pipeline/step1_color_filter.py`)
* Chuyển đổi không gian màu: `BGR -> HSV`.
* Định nghĩa ngưỡng dải màu vật lý chuẩn của biển báo:
  * **Màu Đỏ (Red):** 2 dải bù trừ do trục Hue hình tròn:
    * Dải 1: $H \in [0, 10], S \in [60, 255], V \in [50, 255]$
    * Dải 2: $H \in [165, 180], S \in [60, 255], V \in [50, 255]$
  * **Màu Xanh Lam (Blue):** $H \in [95, 135], S \in [60, 255], V \in [50, 255]$
  * **Màu Vàng (Yellow):** $H \in [15, 38], S \in [70, 255], V \in [70, 255]$
* Khử nhiễu bằng phép mở hình thái học (Morphology Opening) với kernel ellipse 3x3.
* Gộp 3 mặt nạ thành `combined_mask` và **chuyển sang Bước 2** để phân tích hình học.
* Kết quả xuất ra: Ảnh ghép 4 góc hiển thị ảnh gốc và 3 mặt nạ lọc màu quang học được lưu vào `output/step1_color_filter/`.

#### Bước 2: Định vị hình học & Tìm ROI (`pipeline/step2_shape_detector.py`)
* **Đề xuất vùng (YOLO):** Mô hình YOLO11n suy luận trên ảnh gốc với ngưỡng tin cậy mặc định `conf = 0.15`, trả về Bounding Box $x_1, y_1, x_2, y_2$, lớp nhận diện ban đầu và xác suất. Box được cắt theo biên ảnh; box rỗng bị loại.
* **Đo tỷ lệ phủ màu:** Cắt `combined_mask` của Bước 1 theo từng box, tính `color_coverage` = % điểm ảnh thuộc dải màu biển báo.
* **Phân tích hình học bằng contour (thị giác máy tính truyền thống):**
  1. Mở rộng vùng phân tích thêm 15% mỗi chiều để contour không bị box cắt mất đỉnh.
  2. Phép đóng hình thái học (Morphology Closing, kernel ellipse 3x3), `cv2.findContours`, ưu tiên contour chứa / gần tâm box và lớn nhất (bỏ qua nếu nhỏ hơn 5% diện tích box), lấy bao lồi `convexHull`.
  3. Tính độ khớp diện tích với 3 hình bao nhỏ nhất:
     * Tam giác: $A / A_{\text{minEnclosingTriangle}}$
     * Chữ nhật: $A / A_{\text{minAreaRect}}$
     * Tròn: $A / (\pi r^2_{\text{minEnclosingCircle}})$
     * Chọn hình có độ khớp cao nhất; nếu dưới 0.75 $\rightarrow$ **Không xác định**.
* Kết quả `shape_guess` và `color_coverage` được truyền qua Bước 3 tới Bước 5 để đối chiếu với hình dạng chuẩn của nhóm biển.
* Kết quả xuất ra: Ảnh vẽ bounding box (xanh lá), contour hình học (tím), tâm chữ thập đỏ và nhãn `ROI #i: <hình> | mau <x>%` được lưu vào `output/step2_shape_detection/`.

#### Bước 3: Cắt ROI & Cân chuẩn ánh sáng CLAHE (`pipeline/step3_roi_extractor.py`)
* Cắt rời từng vùng ảnh biển báo theo tọa độ đề xuất từ Bước 2.
* Áp dụng thuật toán cân bằng tương phản thích nghi giới hạn độ lệch **CLAHE (Contrast Limited Adaptive Histogram Equalization)**:
  * `clipLimit = 2.5`, `tileGridSize = (8, 8)` trên kênh cường độ sáng $L$ (không gian màu LAB).
  * Giúp triệt tiêu hiện tượng bóng râm, đèn đường chói, hoặc biển bị tối màu khi chụp ngoài trời.
* Kết quả xuất ra: Từng ảnh ROI con và ảnh bảng tổng hợp toàn bộ các ROI được lưu vào `output/step3_roi_crops/`.

#### Bước 4: Nhị phân hóa Otsu & Bóc tách đặc trưng (`pipeline/step4_feature_extractor.py`)
* Áp dụng nhị phân hóa tự động tìm ngưỡng tối ưu **Otsu Thresholding** trên kênh độ sáng để tách biệt hoàn toàn biểu tượng lõi (chữ số tốc độ, hình mũi tên, xe cộ) khỏi nền biển báo.
* Thuật toán lọc hình thái học (Morphological Operations) khử nhiễu đốm nhỏ.
* Dò tìm đường viền (`cv2.findContours`) để đếm:
  * `num_contours`: Số nét ký tự/ký hiệu rời rạc bên trong lõi.
  * `fg_ratio`: Tỷ lệ phần trăm diện tích điểm ảnh tiền cảnh (Foreground Area Ratio).
* Kết quả xuất ra: Ảnh nhị phân tách nét được lưu vào `output/step4_feature_extraction/`.

#### Bước 5: Phân loại theo QCVN 41 & Động cơ luật sửa sai (`pipeline/step5_classifier.py`)
Thứ tự xử lý cho mỗi ROI:
1. **Đo phổ màu** (Đỏ / Xanh lam / Vàng / Trắng) trên ROI đã CLAHE.
2. **Động cơ luật sửa nhầm lẫn của AI (Anti-Hallucination Rules):**
   * *Luật 1 (Phủ quyết biển Hết cấm):* Nếu mô hình đoán một biển "Hết ..." (nền trắng) nhưng đo được phổ Xanh lam $> 35\%$ $\rightarrow$ So khớp ROI với **các biển mẫu nhóm R và I có nền xanh** (mẫu có > 20% điểm ảnh xanh lam; loại các mẫu đỏ như R.122 "Dừng lại") và chọn biển có độ tương đồng cao nhất (ví dụ phân biệt được "Đi về bên trái" và "Đi về bên phải"). Nếu không có mẫu nào khớp, giữ nguyên nhãn và ghi cảnh báo.
   * *Luật 2 (Nhận diện biển Đi chậm W.245a):* Nếu mô hình đoán "Người đi bộ" với độ tin cậy $< 35\%$, phổ Vàng hoặc Đỏ $> 15\%$ và Bước 4 đếm được $\ge 4$ nét ký tự $\rightarrow$ Chuyển thành "Biển cảnh báo: Đi chậm (W.245a)".
   * Luật **không thay đổi độ tin cậy** của YOLO. Kết quả lưu cả `model_class_name` (nhãn gốc), `class_name` (nhãn sau luật), `rule_corrected` và `correction_reason`.
3. **Tra mã hiệu & so khớp mẫu chuẩn** bằng `template_matcher` (xem mục 4).
4. **Phân nhóm theo tiền tố mã hiệu QCVN 41:2019/BGTVT** (`group_from_code`):
   * **P** $\rightarrow$ Nhóm P – Biển cấm (tròn, viền đỏ, nền trắng).
   * **DP** $\rightarrow$ Nhóm DP – Biển hết lệnh cấm (tròn, nền trắng, vạch chéo).
   * **R** $\rightarrow$ Nhóm R – Biển hiệu lệnh (tròn, nền xanh lam; riêng R.4xx là hình chữ nhật).
   * **W** $\rightarrow$ Nhóm W – Biển cảnh báo nguy hiểm (tam giác, viền đỏ, nền vàng).
   * **I** $\rightarrow$ Nhóm I – Biển chỉ dẫn (chữ nhật / vuông, nền xanh lam).
   * Chỉ khi không tra được mã mới suy luận nhóm từ phổ màu.
5. **Đối chiếu hình học:** So `shape_guess` từ Bước 2 với hình dạng chuẩn của nhóm, ghi "Khớp" / "Lệch" / "Không đủ dữ liệu" vào `shape_check`. Biển có cạnh ngắn dưới 48 px được ghi "Bỏ qua" vì mask màu quá vụn để kết luận tin cậy.
* Kết quả xuất ra: File báo cáo ngôn ngữ tự nhiên `_report.txt` và file dữ liệu cấu trúc `_classification.json` được lưu vào `output/step5_classification/`.

---

## 4. MODULE SO KHỚP BIỂN MẪU ĐỒ HỌA CHUẨN (`pipeline/template_matcher.py`)

Hệ thống tích hợp bộ dữ liệu **295 ảnh đồ họa chuẩn vector** (định dạng PNG 250x250 px, nền trong suốt RGBA) lấy trực tiếp từ thiết kế chuẩn của Bộ Giao thông Vận tải.

### Cơ chế hoạt động:
1. **Ánh xạ danh mục (Exact QCVN Mapping):**
   * Module duy trì một từ điển ánh xạ toàn bộ 82 lớp YOLO sang mã định danh chính thức của QCVN 41:
     * Ví dụ: `"Cấm đi ngược chiều" -> "P.102"`
     * `"Giới hạn tốc độ 50km/h" -> "P.127_50"`
     * `"Dừng lại" -> "R.122"`
     * `"Cấm đỗ xe" -> "P.131a"`
     * `"Giao nhau có đèn" -> "W.209"`
2. **Chuẩn hóa ảnh mẫu (RGBA to White-Background BGR):**
   * Đọc kênh Alpha, tiến hành alpha-compositing lên nền trắng thuần để loại bỏ viền đen trong suốt.
   * Đưa về kích thước tiêu chuẩn và lưu vào bộ đệm RAM (`_TEMPLATE_CACHE`) để tăng tốc tối đa.
3. **Tính toán độ tương đồng (Visual Template Similarity):**
   * Cân bằng lược đồ xám (Histogram Equalization) trên cả ảnh ROI thực tế và ảnh mẫu.
   * Sử dụng thuật toán tương quan chéo chuẩn hóa:
     $$\text{Similarity Score} = \frac{\text{TM\_CCOEFF\_NORMED}(I_{ROI}, I_{Template}) + 1.0}{2.0} \times 100\%$$
   * Trả về độ tương đồng phần trăm giúp đánh giá mức độ hao mòn, méo mó của biển báo ngoài thực tế so với mẫu thiết kế gốc.
4. **Chọn mẫu tốt nhất trong một tập ứng viên (`best_match_among`):**
   * Tính similarity của ROI với từng lớp trong danh sách ứng viên (ví dụ mọi lớp có mã R.* và I.* qua `classes_with_prefix`) và trả về lớp khớp nhất. Được Luật 1 của Bước 5 sử dụng.
5. **Phân nhóm theo mã (`group_from_code`):** Trả về tên nhóm, hình dạng chuẩn và ý nghĩa pháp lý dựa trên tiền tố mã (P, DP, R, W, I).
6. **Lưu ý:** Nếu không có file mẫu cho một mã (ví dụ `P.127_10`), biển vẫn có mã hiệu nhưng không có icon và similarity = 0.

---

## 5. THUẬT TOÁN HIỂN THỊ KẾT QUẢ SAU CÙNG (`pipeline/visualizer.py`)

Ảnh kết quả sau cùng duy nhất được lưu tại `output/final_results/result_<tên_ảnh>.jpg` với các thuật toán đồ họa đặc biệt:

1. **Sắp xếp theo thứ tự không gian (Spatial Sorting):**
   * Sắp xếp danh sách biển báo theo trục tọa độ X từ TRÁI sang PHẢI ($x_1$ tăng dần).
2. **Thuật toán so le & Chống va chạm nhãn (Staggering & Collision-Free Tags):**
   * Tránh hoàn toàn việc các nhãn chữ đè lấn lên nhau khi có 2 hoặc nhiều biển báo nằm sát nhau trên cùng hàng ngang.
   * Biển có chỉ số chẵn ưu tiên đặt nhãn ở phía TRÊN đỉnh bounding box.
   * Biển có chỉ số lẻ ưu tiên đặt nhãn ở phía DƯỚI đáy bounding box.
   * Tự động kiểm tra giao cắt hình chữ nhật `rects_overlap(r1, r2)`. Nếu phát hiện chạm nhau hoặc chạm biên ảnh, nhãn sẽ tự động lật ngược vị trí.
   * Nhãn sát mép phải ảnh được dời sang trái để không bị tràn ra ngoài.
   * Biển bị động cơ luật sửa nhãn được đánh dấu thêm chữ `(luật sửa)` ở dòng thứ hai.
3. **Hiển thị HUD Vector Icon của Bộ GTVT:**
   * Ngay bên cạnh tên biển báo tiếng Việt và mã hiệu `[P.xxx]`, hệ thống tự động vẽ một ô biểu tượng thu nhỏ (Miniature Thumbnail) chứa chính xác hình vẽ đồ họa vector từ kho 295 biển mẫu của Bộ GTVT.
   * Người dùng nhìn vào ảnh kết quả có thể đối chiếu tức thì giữa biển thực tế ngoài đời và biển mẫu quy chuẩn.

---

## 6. ĐO ĐẠC HIỆU NĂNG THỰC TẾ (BENCHMARK METRICS)

Đo đạc trên phần cứng thực tế của hệ thống (Intel Core i7-6700HQ, NVIDIA Quadro M1000M 2GB VRAM, ảnh chuẩn 640x640):

| Chế độ thực thi | Chạy trên CPU | Chạy trên GPU NVIDIA Quadro M1000M (DirectML) | Đánh giá & Khả năng đáp ứng |
| :--- | :---: | :---: | :--- |
| **Chỉ chạy riêng mô hình YOLO** | **~139 ms** *(~7.2 FPS)* | **~44 ms** 👉 **(~22.5 FPS)** | **Tăng tốc gấp hơn 3 lần!** Đáp ứng mượt mà nhận diện video/camera thời gian thực |
| *-- Suy luận mạng (Inference)* | *~103.8 ms* | *~34.9 ms* | Phần cứng GPU Quadro gánh toàn bộ phép tính ma trận nơ-ron |
| **Toàn bộ Pipeline 5 bước** | **~240 ms** *(~4.1 FPS)* | **~150 ms** 👉 **(~6.7 FPS)** | Bao gồm cả xử lý ảnh đĩa, lọc màu HSV, CLAHE, Otsu, 295 biển mẫu & vẽ HUD |

> **Lưu ý:** Số đo pipeline ở trên được đo trước khi Bước 2 bổ sung phân tích contour và Luật 1 bổ sung so khớp nhiều mẫu. Cần đo lại bằng `scripts/benchmark_colab.py` / `scripts/run_all.py` để cập nhật.

---

## 7. GIAO DIỆN LẬP TRÌNH VÀ CÁCH SỬ DỤNG (API & USAGE)

### 7.1. Chạy từ dòng lệnh (CLI Scripts)

* **Chạy phân tích toàn bộ 5 bước cho 1 ảnh cụ thể:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/run_single.py --image input/sample.jpg
  ```
* **Chạy phân tích toàn bộ ảnh trong thư mục `input/`:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/run_all.py --input-dir input/ --conf 0.15
  ```
* **Chạy nhận diện nhanh bằng mô hình YOLO thuần (CLI):**
  ```powershell
  .\.venv\Scripts\python.exe scripts/predict.py --source input/sample.jpg --conf 0.20
  ```
  Thêm `--no-explain` để tắt phần giải thích màu sắc / nhóm biển.

### 7.2. Tích hợp mã nguồn vào chương trình khác (Python API)

```python
from pathlib import Path
from pipeline.pipeline_runner import TrafficSignPipeline

pipeline = TrafficSignPipeline(model_path=Path("models/best.pt"))

result = pipeline.process_image(
    image_path=Path("input/sample.jpg"),
    output_root=Path("output"),
    conf=0.15
)

print(f"Ảnh kết quả: {result['final_image_path']}")
print(f"File báo cáo: {result['step5_report']}")
for sign in result["detected_signs"]:
    print(f"- Biển: {sign['class_name']} [{sign.get('qcvn_sign_id')}] - Độ tin cậy: {sign['confidence']*100:.1f}%")
    print(f"  Độ khớp mẫu chuẩn: {sign.get('template_similarity')}% | Nhóm: {sign['qcvn_group']}")
    print(f"  Hình học: {sign['shape_check']}")
    if sign["rule_corrected"]:
        print(f"  YOLO dự đoán: {sign['model_class_name']} -> {sign['correction_reason']}")
```

---

## 8. CÁC ĐẶC ĐIỂM BẢO MẬT & TƯƠNG THÍCH MÔI TRƯỜNG

* **Tương thích hoàn toàn đường dẫn Unicode trên Windows:**
  Mọi hàm đọc/ghi ảnh trong `pipeline/` và `src/` đều dùng `safe_read_image()` (`np.fromfile + cv2.imdecode`) và `safe_imwrite()` (`cv2.imencode + tofile`) trong `pipeline/io_utils.py`, nên ảnh có tên tiếng Việt có dấu, khoảng trắng hoặc ký tự đặc biệt vẫn đọc và ghi được (`cv2.imread` / `cv2.imwrite` thuần sẽ thất bại không báo lỗi trên Windows).
* **Tự động tìm nạp Font chữ Unicode hệ thống:**
  `get_vietnamese_font()` trong `pipeline/io_utils.py` tìm `arialbd.ttf`, `arial.ttf`, `tahoma.ttf` trong `C:\Windows\Fonts`, sau đó tới DejaVu Sans (Linux / Colab) và Arial (macOS). Font được cache theo cỡ chữ (`lru_cache`) nên không phải đọc lại từ đĩa cho mỗi biển.
* **Không làm ô nhiễm mã nguồn gốc:**
  Dữ liệu mẫu chuẩn `datasets/bien_mau` nằm độc lập, không can thiệp hay làm thay đổi cấu trúc dữ liệu gốc của YOLO dataset trong `datasets/raw/`.

---
*Tài liệu được sinh tự động và chuẩn hóa bởi Antigravity AI Engine.*
