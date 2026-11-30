"""Bước 1: Phân tách màu sắc trong không gian màu HSV (Color Filtering).

Nhiệm vụ:
- Chuyển đổi ảnh gốc BGR sang không gian màu HSV để độc lập với độ rọi sáng.
- Bóc tách 3 hệ màu quy chuẩn theo QCVN 41:2019/BGTVT:
  + Màu Đỏ: Biển báo cấm và viền cảnh báo nguy hiểm.
  + Màu Xanh Lam: Biển hiệu lệnh và biển chỉ dẫn.
  + Màu Vàng: Nền cảnh báo nguy hiểm.
- Lưu trữ kết quả trực quan hóa của bước 1 vào thư mục output/step1_color_filter/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any
import cv2
import numpy as np

from pipeline.io_utils import safe_imwrite


def run_step1_color_filter(
    image_bgr: np.ndarray,
    output_dir: Path,
    stem: str,
) -> Dict[str, Any]:
    """Thực thi Bước 1: Lọc màu quang học và lưu ảnh kết quả trung gian."""
    output_dir.mkdir(parents=True, exist_ok=True)
    h, w = image_bgr.shape[:2]

    # 1. Chuyển sang không gian màu HSV
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    # 2. Tạo mặt nạ màu Đỏ (kết hợp 2 dải ở 2 đầu quang phổ Hue)
    mask_red1 = cv2.inRange(hsv, np.array([0, 60, 50]), np.array([10, 255, 255]))
    mask_red2 = cv2.inRange(hsv, np.array([165, 60, 50]), np.array([180, 255, 255]))
    mask_red = mask_red1 | mask_red2

    # 3. Tạo mặt nạ màu Xanh Lam
    mask_blue = cv2.inRange(hsv, np.array([95, 60, 50]), np.array([135, 255, 255]))

    # 4. Tạo mặt nạ màu Vàng
    mask_yellow = cv2.inRange(hsv, np.array([15, 70, 70]), np.array([38, 255, 255]))

    # 5. Khử nhiễu hình thái học (Morphology Opening & Closing)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel)
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel)
    mask_yellow = cv2.morphologyEx(mask_yellow, cv2.MORPH_OPEN, kernel)

    # 6. Tạo ảnh trực quan hóa tổng hợp lưới 2x2 cho Bước 1
    cell_w, cell_h = 480, int(480 * h / w) if w > 0 else 360
    orig_resized = cv2.resize(image_bgr, (cell_w, cell_h))

    # Chuyển mask nhị phân 1 kênh sang 3 kênh màu có nhãn trực quan
    def mask_to_color(mask: np.ndarray, color_bgr: tuple[int, int, int], title: str) -> np.ndarray:
        m_resized = cv2.resize(mask, (cell_w, cell_h))
        vis = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
        vis[m_resized > 0] = color_bgr
        # Vẽ banner tiêu đề
        cv2.rectangle(vis, (0, 0), (cell_w, 32), (30, 30, 30), -1)
        cv2.putText(vis, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        return vis

    cell_orig = orig_resized.copy()
    cv2.rectangle(cell_orig, (0, 0), (cell_w, 32), (30, 30, 30), -1)
    cv2.putText(cell_orig, "1. Anh goc dau vao", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    cell_red = mask_to_color(mask_red, (0, 0, 230), "2. Mask Mau Do (Bien Cam / Nguy Hiem)")
    cell_blue = mask_to_color(mask_blue, (230, 120, 0), "3. Mask Mau Xanh Lam (Hieu Lenh / Chi Dan)")
    cell_yellow = mask_to_color(mask_yellow, (0, 215, 255), "4. Mask Mau Vang (Canh Bao Nguy Hiem)")

    # Ghép 4 ô thành 1 ảnh kết quả duy nhất cho Bước 1
    top_row = np.hstack([cell_orig, cell_red])
    bot_row = np.hstack([cell_blue, cell_yellow])
    grid_vis = np.vstack([top_row, bot_row])

    # 7. Lưu file kết quả của Bước 1
    out_file = output_dir / f"{stem}_step1_color_filter.jpg"
    safe_imwrite(out_file, grid_vis)

    return {
        "mask_red": mask_red,
        "mask_blue": mask_blue,
        "mask_yellow": mask_yellow,
        "combined_mask": mask_red | mask_blue | mask_yellow,
        "step1_saved_path": str(out_file),
    }
