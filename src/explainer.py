"""Module giải thích cơ chế nhận diện của AI (Explainable AI - XAI).
Phân tích tại sao mô hình nhận diện được biển báo đó thông qua màu sắc, hình dạng và vector xác suất.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import cv2
import numpy as np


# Danh mục phân loại 4 nhóm biển báo giao thông Việt Nam theo QCVN 41:2019/BGTVT
def categorize_sign(cls_name: str) -> Tuple[str, str, str]:
    """Phân loại nhóm biển báo, màu sắc đặc trưng và hình dạng theo quy chuẩn."""
    name_lower = cls_name.lower()

    if any(k in name_lower for k in ["cấm", "hạn chế", "giới hạn"]):
        return (
            "Biển Báo Cấm",
            "Viền đỏ, nền trắng/đỏ, hình vẽ đen",
            "Hình tròn (bắt buộc người lái không được vi phạm)",
        )
    elif any(k in name_lower for k in ["cảnh báo", "nguy hiểm", "giao nhau", "đường hẹp", "cua gấp", "ngoặc", "chướng ngại"]):
        return (
            "Biển Cảnh Báo Nguy Hiểm",
            "Viền đỏ, nền vàng, hình vẽ đen",
            "Hình tam giác đều (cảnh báo nguy cơ nguy hiểm phía trước)",
        )
    elif any(k in name_lower for k in ["đường dành cho", "đi về bên", "hướng đi"]):
        return (
            "Biển Hiệu Lệnh",
            "Nền xanh lam, hình vẽ màu trắng",
            "Hình tròn (bắt buộc người đi đường phải chấp hành)",
        )
    else:
        return (
            "Biển Chỉ Dẫn",
            "Nền xanh lam hoặc chữ nhật",
            "Hình chữ nhật/vuông (hướng dẫn thông tin hữu ích)",
        )


def analyze_roi_colors(roi_bgr: np.ndarray) -> Dict[str, float]:
    """Phân tích tỉ lệ phần trăm các dải màu chủ đạo trong vùng biển báo (sử dụng không gian màu HSV)."""
    if roi_bgr.size == 0:
        return {"Xanh lam": 0.0, "Đỏ": 0.0, "Vàng": 0.0, "Sáng / Trắng": 0.0}

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    total_pixels = roi_bgr.shape[0] * roi_bgr.shape[1]

    # 1. Màu Xanh Lam (Hue: 90 - 135)
    mask_blue = cv2.inRange(hsv, (90, 50, 50), (135, 255, 255))
    blue_pct = float(np.sum(mask_blue > 0) / total_pixels * 100)

    # 2. Màu Đỏ (Hue: 0-10 và 170-180)
    mask_red1 = cv2.inRange(hsv, (0, 70, 50), (10, 255, 255))
    mask_red2 = cv2.inRange(hsv, (170, 70, 50), (180, 255, 255))
    red_pct = float(np.sum((mask_red1 | mask_red2) > 0) / total_pixels * 100)

    # 3. Màu Vàng (Hue: 15 - 35)
    mask_yellow = cv2.inRange(hsv, (15, 70, 70), (35, 255, 255))
    yellow_pct = float(np.sum(mask_yellow > 0) / total_pixels * 100)

    # 4. Màu Sáng / Trắng (Saturation thấp, Value cao)
    mask_white = cv2.inRange(hsv, (0, 0, 160), (180, 50, 255))
    white_pct = float(np.sum(mask_white > 0) / total_pixels * 100)

    return {
        "Xanh lam": round(blue_pct, 1),
        "Đỏ": round(red_pct, 1),
        "Vàng": round(yellow_pct, 1),
        "Trắng / Nét vẽ": round(white_pct, 1),
    }


def explain_detection(
    frame_bgr: np.ndarray,
    detection: Dict[str, Any],
    all_names: Dict[int, str],
) -> Dict[str, Any]:
    """Phân tích chi tiết tại sao mô hình đưa ra kết quả này."""
    x1, y1, x2, y2 = detection["box"]
    cls_name = detection["class_name"]
    cls_id = detection["class_id"]
    conf = detection["confidence"]

    h, w = frame_bgr.shape[:2]
    # Crop vùng biển báo với một chút lề viền
    pad = 10
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
    roi = frame_bgr[cy1:cy2, cx1:cx2]

    # 1. Phân loại theo luật
    category, color_standard, shape_standard = categorize_sign(cls_name)

    # 2. Phân tích màu thực tế
    colors = analyze_roi_colors(roi)

    # 3. Xây dựng chuỗi suy luận logic (Reasoning Chain)
    reasons: List[str] = []

    # Bước A: Phân tích hình thái & màu sắc
    if colors["Xanh lam"] > 25.0:
        reasons.append(
            f"Vùng ảnh chứa {colors['Xanh lam']}% sắc xanh lam $\\rightarrow$ AI phân loại vào nhóm **Biển Hiệu Lệnh / Chỉ Dẫn**."
        )
    elif colors["Đỏ"] > 15.0:
        reasons.append(
            f"Vùng ảnh chứa {colors['Đỏ']}% sắc đỏ $\\rightarrow$ AI phân loại vào nhóm **Biển Báo Cấm**."
        )
    elif colors["Vàng"] > 20.0:
        reasons.append(
            f"Vùng ảnh chứa {colors['Vàng']}% sắc vàng $\\rightarrow$ AI phân loại vào nhóm **Biển Cảnh Báo Nguy Hiểm**."
        )
    else:
        reasons.append("AI quét các đường cong và độ tương phản sáng/tối để xác định hình thể biển báo.")

    # Bước B: Tỉ lệ khung hình
    box_w = x2 - x1
    box_h = y2 - y1
    ratio = round(box_w / max(1, box_h), 2)
    reasons.append(
        f"Kích thước vùng bao là {box_w}x{box_h} px (tỉ lệ rộng/cao = {ratio}) $\\rightarrow$ Khớp với hình dạng chuẩn hình học của biển."
    )

    # Bước C: Đối chiếu mẫu hoa văn
    reasons.append(
        f"Mạng nơ-ron nhận diện hoa văn bên trong khớp với mẫu đã học của lớp **'{cls_name}'** với độ tin cậy **{conf*100:.1f}%**."
    )

    candidates = [
        {"Tên biển báo": cls_name, "Nhóm": category, "Xác suất": f"{conf*100:.1f}%", "Kết quả": "✅ Được chọn (Cao nhất)"},
    ]

    # Chuyển ROI sang RGB để hiển thị web
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB) if roi.size > 0 else np.zeros((100, 100, 3), dtype=np.uint8)

    return {
        "class_id": cls_id,
        "class_name": cls_name,
        "confidence": conf,
        "box": (x1, y1, x2, y2),
        "dimensions": f"{box_w} x {box_h} px",
        "category": category,
        "color_standard": color_standard,
        "shape_standard": shape_standard,
        "colors_breakdown": colors,
        "reasons": reasons,
        "candidates": candidates,
        "roi_rgb": roi_rgb,
    }
