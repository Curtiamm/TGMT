"""Bước 4: Nhị phân hóa & Bóc tách đặc trưng / ký tự lõi (Binary Feature Extraction).

Nhiệm vụ:
- Tách biệt phần lõi bên trong biển báo, loại bỏ hoàn toàn màu viền ngoài.
- Áp dụng thuật toán nhị phân hóa tự thích nghi Otsu để đưa ký tự/chữ số hoặc biểu tượng về dạng đen-trắng thuần túy.
- Phân tích các thành phần liên thông (Connected Components) và đường nét hình học cốt lõi.
- Lưu trữ từng ảnh nhị phân và ảnh tổng hợp các đặc trưng vào thư mục output/step4_feature_extraction/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List, Tuple
import cv2
import numpy as np

from pipeline.io_utils import safe_imwrite


def extract_binary_features(roi_bgr: np.ndarray) -> Tuple[np.ndarray, int, float]:
    """Bóc tách ảnh nhị phân và đếm số thành phần hình học/ký tự cốt lõi."""
    rh, rw = roi_bgr.shape[:2]
    # 1. Trích xuất vùng lõi 75% ở giữa (bỏ 12.5% mép viền mỗi phía)
    y_start, y_end = int(rh * 0.12), int(rh * 0.88)
    x_start, x_end = int(rw * 0.12), int(rw * 0.88)
    inner = roi_bgr[y_start:y_end, x_start:x_end]
    if inner.size == 0:
        inner = roi_bgr

    # 2. Chuyển sang Grayscale
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)

    # 3. Đánh giá độ sáng nền để chọn kiểu nhị phân phù hợp
    mean_brightness = np.mean(gray)
    if mean_brightness > 115:
        # Nền sáng (trắng / vàng), ký tự màu tối (biển cấm, biển nguy hiểm)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        # Nền tối (xanh lam), ký tự màu sáng (biển hiệu lệnh, biển chỉ dẫn)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 4. Khử nhiễu chấm hạt (Morphological Opening)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    clean_binary = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # 5. Đếm số lượng đường nét thành phần liên thông (Contours)
    contours, _ = cv2.findContours(clean_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [c for c in contours if cv2.contourArea(c) > 20]

    # Tính tỷ lệ diện tích ký tự so với tổng thể
    total_area = clean_binary.shape[0] * clean_binary.shape[1]
    foreground_area = np.count_nonzero(clean_binary)
    fg_ratio = (foreground_area / total_area) * 100 if total_area > 0 else 0.0

    return clean_binary, len(valid_contours), fg_ratio


def run_step4_feature_extractor(
    step3_result: Dict[str, Any],
    output_dir: Path,
    stem: str,
) -> Dict[str, Any]:
    """Thực thi Bước 4: Nhị phân hóa và bóc tách đặc trưng lõi."""
    output_dir.mkdir(parents=True, exist_ok=True)
    crops = step3_result.get("crops", [])

    features_data: List[Dict[str, Any]] = []

    if not crops:
        dummy_vis = np.zeros((200, 500, 3), dtype=np.uint8)
        cv2.putText(dummy_vis, "BUOC 4: Khong co ROI de nhi phan hoa", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        out_summary = output_dir / f"{stem}_step4_all_binaries.jpg"
        safe_imwrite(out_summary, dummy_vis)
        return {
            "features": [],
            "step4_saved_path": str(out_summary),
        }

    summary_tiles = []

    for item in crops:
        idx = item["idx"]
        crop_clahe = item["crop_clahe"]
        binary, num_contours, fg_ratio = extract_binary_features(crop_clahe)

        # Lưu ảnh nhị phân riêng của ROI này
        single_bin_file = output_dir / f"{stem}_binary_roi_{idx}.jpg"
        safe_imwrite(single_bin_file, binary)

        # Chuẩn bị tile hiển thị gồm [ROI BGR | Nhị phân đen trắng]
        c_clahe_160 = cv2.resize(crop_clahe, (160, 160))
        bin_3ch = cv2.cvtColor(cv2.resize(binary, (160, 160)), cv2.COLOR_GRAY2BGR)

        pair = np.hstack([c_clahe_160, bin_3ch])
        cv2.rectangle(pair, (0, 0), (320, 26), (20, 20, 20), -1)
        tag_text = f"ROI #{idx}: {num_contours} net ky tu ({fg_ratio:.1f}% dien tich)"
        cv2.putText(pair, tag_text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 100), 1)
        summary_tiles.append(pair)

        features_data.append({
            "idx": idx,
            "binary_mask": binary,
            "num_contours": num_contours,
            "fg_ratio": fg_ratio,
            "single_saved_path": str(single_bin_file),
        })

    all_binaries_vis = np.vstack(summary_tiles) if summary_tiles else np.zeros((100, 320, 3), dtype=np.uint8)
    out_summary = output_dir / f"{stem}_step4_all_binaries.jpg"
    safe_imwrite(out_summary, all_binaries_vis)

    return {
        "features": features_data,
        "step4_saved_path": str(out_summary),
    }
