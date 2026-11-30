"""Module vẽ và lưu trữ ảnh kết quả sau cùng (Final Result Visualizer).

Nhiệm vụ:
- Sắp xếp các biển báo theo thứ tự từ TRÁI sang PHẢI.
- Rút gọn nhãn thông minh (2 dòng nhỏ gọn: Tên biển + Độ tin cậy %) để nhãn nằm gọn trong bounding box.
- Thuật toán so le (Staggering) & Chống va chạm nhãn (Collision-Free):
  Đảo vị trí TRÊN / DƯỚI xen kẽ nhau để các biển báo nằm sát nhau trên cùng hàng ngang
  không bao giờ bị đè lấn nhãn chữ lên nhau.
- Lưu ảnh kết quả sau cùng duy nhất vào thư mục: output/final_results/.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any, Tuple
import cv2
import numpy as np

from pipeline.io_utils import get_vietnamese_font, safe_imwrite
from PIL import Image, ImageDraw

# Bảng màu sắc chuẩn trực quan
PALETTE = [
    (235, 64, 52),   # Đỏ
    (52, 131, 235),  # Xanh dương
    (52, 235, 110),  # Xanh lá
    (235, 180, 52),  # Vàng cam
    (180, 52, 235),  # Tím
    (52, 235, 226),  # Xanh ngọc
    (235, 52, 140),  # Hồng
    (255, 128, 0),   # Cam đậm
]


def format_full_display_name(cls_name: str, qcvn_code: str = "", group_code: str = "") -> str:
    """Giữ đầy đủ tên biển báo và bổ sung tiền tố nhóm (Cảnh báo / Hiệu lệnh / Chỉ dẫn) nếu thiếu."""
    name = cls_name.strip()
    lower = name.lower()
    code_upper = qcvn_code.upper()

    if group_code == "Nhóm W" or code_upper.startswith("W."):
        if "cảnh báo" not in lower:
            return f"Cảnh báo: {name}"
    elif group_code == "Nhóm P" or code_upper.startswith("P."):
        if not lower.startswith(("cấm", "biển cấm", "giới hạn")):
            return f"Biển cấm: {name}"
    elif group_code == "Nhóm R" or code_upper.startswith("R."):
        if "hiệu lệnh" not in lower:
            return f"Hiệu lệnh: {name}"
    elif group_code == "Nhóm I" or code_upper.startswith("I."):
        if "chỉ dẫn" not in lower:
            return f"Chỉ dẫn: {name}"
    return name


def rects_overlap(r1: Tuple[int, int, int, int], r2: Tuple[int, int, int, int]) -> bool:
    """Kiểm tra 2 hình chữ nhật nhãn có bị đè lên nhau hay không."""
    return not (r1[2] < r2[0] or r1[0] > r2[2] or r1[3] < r2[1] or r1[1] > r2[3])


def render_and_save_final_image(
    image_bgr: np.ndarray,
    signs: List[Dict[str, Any]],
    output_dir: Path,
    filename: str,
) -> Path:
    """Vẽ bounding box, nhãn tiếng Việt 2 dòng chống đè nhau và lưu ảnh kết quả."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"result_{filename}"

    if not signs:
        safe_imwrite(out_file, image_bgr)
        return out_file

    # 1. BẮT BUỘC: Sắp xếp các biển báo theo trục X từ TRÁI sang PHẢI
    sorted_signs = sorted(signs, key=lambda s: s["box"][0])

    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw_tool = ImageDraw.Draw(pil_img)
    img_w, img_h = pil_img.size

    occupied_tags: List[Tuple[int, int, int, int]] = []

    for idx, sign in enumerate(sorted_signs):
        x1, y1, x2, y2 = sign["box"]
        raw_name = sign["class_name"]
        conf = sign["confidence"]

        box_w = max(10, x2 - x1)
        box_h = max(10, y2 - y1)

        qcvn_code = sign.get("qcvn_sign_id", "")
        tpl_img = sign.get("template_img")

        # 2. Hiển thị đầy đủ tên biển báo kèm nhóm phân loại rõ ràng
        line1 = sign.get("display_name") or format_full_display_name(raw_name, qcvn_code, sign.get("qcvn_code", ""))
        if qcvn_code and qcvn_code != "QCVN 41":
            line2 = f"[{qcvn_code}] {conf * 100:.1f}%"
        else:
            line2 = f"{conf * 100:.1f}%"
        if sign.get("rule_corrected"):
            line2 += " (luật sửa)"

        # Tính cỡ chữ gọn gàng
        font_size = max(12, min(16, int(box_w * 0.12)))
        font = get_vietnamese_font(size=font_size)

        color = PALETTE[idx % len(PALETTE)]

        # 3. Vẽ Bounding Box sắc nét
        draw_tool.rectangle([(x1, y1), (x2, y2)], outline=color, width=3)

        # 4. Tính toán kích thước 2 dòng chữ
        try:
            b1 = draw_tool.textbbox((0, 0), line1, font=font)
            w1 = b1[2] - b1[0]
            h1 = b1[3] - b1[1]

            b2 = draw_tool.textbbox((0, 0), line2, font=font)
            w2 = b2[2] - b2[0]
            h2 = b2[3] - b2[1]
        except Exception:
            w1, h1 = 70, font_size + 2
            w2, h2 = 40, font_size

        pad_x = 5
        pad_y = 3
        line_spacing = 2

        tag_h = h1 + h2 + line_spacing + pad_y * 2
        icon_size = max(24, min(42, tag_h - 4)) if tpl_img is not None else 0
        icon_gap = 6 if icon_size > 0 else 0

        tag_w = icon_size + icon_gap + max(w1, w2) + pad_x * 2

        tag_x1 = max(0, min(x1, img_w - tag_w))
        tag_x2 = min(img_w, tag_x1 + tag_w)

        # 5. Thuật toán so le (Staggering) & Chống va chạm nhãn với nhãn khác và box của biển khác
        other_boxes = [tuple(o["box"]) for o in sorted_signs if o is not sign]
        top_rect = (tag_x1, max(0, y1 - tag_h), tag_x2, y1)
        bottom_rect = (tag_x1, y2, tag_x2, min(img_h, y2 + tag_h))
        fits_top = y1 - tag_h >= 0
        fits_bottom = y2 + tag_h <= img_h
        candidates = [(top_rect, fits_top), (bottom_rect, fits_bottom)]
        if idx % 2 == 1:
            candidates.reverse()

        def is_free(r):
            return not any(rects_overlap(r, o) for o in occupied_tags + other_boxes)

        tag_rect = next((r for r, ok in candidates if ok and is_free(r)), None)
        if tag_rect is None:
            tag_rect = next((r for r, ok in candidates if ok), candidates[0][0])
        tag_x1, tag_y1, tag_x2, tag_y2 = tag_rect

        occupied_tags.append(tag_rect)

        # 6. Vẽ nền nhãn
        draw_tool.rectangle([(tag_x1, tag_y1), (tag_x2, tag_y2)], fill=color)

        # Vẽ icon biển mẫu đồ họa chuẩn QCVN (nếu có)
        text_x_start = tag_x1 + pad_x
        if icon_size > 0 and tpl_img is not None:
            try:
                resized_icon = cv2.resize(tpl_img, (icon_size, icon_size), interpolation=cv2.INTER_AREA)
                icon_rgb = cv2.cvtColor(resized_icon, cv2.COLOR_BGR2RGB)
                pil_icon = Image.fromarray(icon_rgb)
                icon_y = tag_y1 + (tag_h - icon_size) // 2
                pil_img.paste(pil_icon, (tag_x1 + 3, icon_y))
                # Vẽ viền mỏng quanh icon
                draw_tool.rectangle(
                    [(tag_x1 + 2, icon_y - 1), (tag_x1 + 3 + icon_size, icon_y + icon_size)],
                    outline=(255, 255, 255),
                    width=1,
                )
                text_x_start = tag_x1 + icon_size + icon_gap + 2
            except Exception:
                text_x_start = tag_x1 + pad_x

        # 7. Vẽ 2 dòng chữ màu trắng nổi bật
        draw_tool.text((text_x_start, tag_y1 + pad_y), line1, font=font, fill=(255, 255, 255))
        draw_tool.text((text_x_start, tag_y1 + pad_y + h1 + line_spacing), line2, font=font, fill=(255, 255, 220))

    annotated_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    safe_imwrite(out_file, annotated_bgr)
    return out_file
