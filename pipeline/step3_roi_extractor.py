"""Bước 3: Cắt vùng quan tâm (ROI Cropping) & Cân chuẩn ánh sáng (CLAHE Normalization).

Nhiệm vụ:
- Cắt riêng từng biển báo (ROI) ra khỏi bức ảnh gốc với padding cân đối.
- Áp dụng cân bằng độ tương phản cục bộ CLAHE (trong không gian màu LAB) để khử nhiễu,
  xóa bóng mờ, vệt nước mưa trên kính xe và làm sắc nét các chi tiết.
- Lưu trữ từng ảnh con ROI và ảnh tổng hợp các ROI vào thư mục output/step3_roi_crops/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List
import cv2
import numpy as np

from pipeline.io_utils import safe_imwrite


def apply_clahe(img_bgr: np.ndarray) -> np.ndarray:
    """Cân bằng độ tương phản thích nghi cục bộ trên kênh ánh sáng L."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _rectify_tilted_roi(
    crop_raw: np.ndarray,
    offset_xy: tuple[int, int],
    contour: np.ndarray | None,
    shape_guess: str,
    rotation_angle: float = 0.0,
) -> np.ndarray:
    """Nắn thẳng ROI khi biển bị xoay phẳng hoặc méo phối cảnh nhẹ."""
    ch, cw = crop_raw.shape[:2]
    if ch < 12 or cw < 12:
        return crop_raw

    # Nếu Bước 2 phát hiện ở góc xoay fallback, xoay ngược ROI về phương thẳng đứng
    if abs(rotation_angle) > 1e-3:
        M = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), rotation_angle, 1.0)
        return cv2.warpAffine(crop_raw, M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    if contour is None or len(contour) < 4:
        return crop_raw

    ox, oy = offset_xy
    local_cnt = contour.astype(np.float32) - np.array([[ox, oy]], dtype=np.float32)

    # Biển tròn bị chụp xiên thành elip -> kéo dãn trục ngắn về tỷ lệ tròn
    if shape_guess == "Tron" and len(local_cnt) >= 5:
        try:
            (ecx, ecy), (w_e, h_e), angle = cv2.fitEllipse(local_cnt)
            if w_e > 10 and h_e > 10:
                ratio = max(w_e, h_e) / min(w_e, h_e)
                if 1.12 < ratio <= 2.8:
                    major = max(w_e, h_e)
                    sx, sy = major / w_e, major / h_e
                    rad = np.deg2rad(angle)
                    c, s = np.cos(rad), np.sin(rad)
                    R = np.array([[c, -s], [s, c]], dtype=np.float64)
                    S = np.diag([sx, sy])
                    A = R @ S @ R.T
                    dst_c = np.array([cw / 2.0, ch / 2.0], dtype=np.float64)
                    src_c = np.array([ecx, ecy], dtype=np.float64)
                    t = dst_c - A @ src_c
                    M = np.hstack([A, t.reshape(2, 1)])
                    return cv2.warpAffine(crop_raw, M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        except cv2.error:
            return crop_raw

    # Biển chữ nhật bị nghiêng -> nắn 4 góc về khung chữ nhật thẳng
    if shape_guess == "Chu nhat":
        try:
            rect = cv2.minAreaRect(local_cnt)
            pts = cv2.boxPoints(rect).astype(np.float32)
            # Sắp xếp 4 đỉnh theo thứ tự: TL, TR, BR, BL
            s = pts.sum(axis=1)
            diff = np.diff(pts, axis=1).reshape(-1)
            src_pts = np.array([
                pts[np.argmin(s)],
                pts[np.argmin(diff)],
                pts[np.argmax(s)],
                pts[np.argmax(diff)],
            ], dtype=np.float32)
            # Chỉ nắn khi độ nghiêng rõ rệt (> 5 độ) và không bị lật 90 độ
            dx, dy = src_pts[1][0] - src_pts[0][0], src_pts[1][1] - src_pts[0][1]
            tilt = abs(np.degrees(np.arctan2(dy, dx)))
            if 5.0 < tilt < 45.0:
                dst_pts = np.array([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]], dtype=np.float32)
                M = cv2.getPerspectiveTransform(src_pts, dst_pts)
                return cv2.warpPerspective(crop_raw, M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        except cv2.error:
            return crop_raw

    return crop_raw


def run_step3_roi_extractor(
    image_bgr: np.ndarray,
    step2_result: Dict[str, Any],
    output_dir: Path,
    stem: str,
) -> Dict[str, Any]:
    """Thực thi Bước 3: Cắt và chuẩn hóa các vùng quan tâm."""
    output_dir.mkdir(parents=True, exist_ok=True)
    img_h, img_w = image_bgr.shape[:2]
    proposals = step2_result.get("proposals", [])

    crops_data: List[Dict[str, Any]] = []

    if not proposals:
        # Trường hợp không phát hiện được biển báo nào
        dummy_vis = np.zeros((200, 500, 3), dtype=np.uint8)
        cv2.putText(dummy_vis, "BUOC 3: Khong co ROI nao de cat", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        out_summary = output_dir / f"{stem}_step3_all_rois.jpg"
        safe_imwrite(out_summary, dummy_vis)
        return {
            "crops": [],
            "step3_saved_path": str(out_summary),
        }

    summary_tiles = []

    for idx, prop in enumerate(proposals, 1):
        x1, y1, x2, y2 = prop["box"]
        bw = x2 - x1
        bh = y2 - y1

        # Mở rộng margin nhẹ 6% để không bị lẹm viền biển
        pad_x = int(bw * 0.06)
        pad_y = int(bh * 0.06)
        px1 = max(0, x1 - pad_x)
        py1 = max(0, y1 - pad_y)
        px2 = min(img_w, x2 + pad_x)
        py2 = min(img_h, y2 + pad_y)

        crop_raw = image_bgr[py1:py2, px1:px2]
        if crop_raw.size == 0:
            continue

        crop_rectified = _rectify_tilted_roi(
            crop_raw,
            (px1, py1),
            prop.get("contour"),
            prop.get("shape_guess", ""),
            float(prop.get("rotation_angle", 0.0)),
        )

        # Cân bằng ánh sáng cục bộ CLAHE
        crop_clahe = apply_clahe(crop_rectified)

        # Lưu riêng từng ảnh con ROI (kích thước gốc)
        single_roi_file = output_dir / f"{stem}_roi_{idx}.jpg"
        safe_imwrite(single_roi_file, crop_clahe)

        # Chuẩn hóa về 160x160 px để ghép ảnh tổng quan
        c_raw_160 = cv2.resize(crop_raw, (160, 160))
        c_clahe_160 = cv2.resize(crop_clahe, (160, 160))

        # Ghép cặp [Raw | CLAHE]
        pair = np.hstack([c_raw_160, c_clahe_160])
        cv2.rectangle(pair, (0, 0), (320, 26), (20, 20, 20), -1)
        cv2.putText(pair, f"ROI #{idx}: Goc vs CLAHE khu nhieu", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        summary_tiles.append(pair)

        crops_data.append({
            "idx": idx,
            "box": (x1, y1, x2, y2),
            "crop_raw": crop_raw,
            "crop_clahe": crop_clahe,
            "class_id": prop.get("class_id"),
            "class_name": prop.get("class_name"),
            "confidence": prop.get("confidence", 0.0),
            "shape_guess": prop.get("shape_guess", ""),
            "color_coverage": prop.get("color_coverage", 0.0),
            "single_saved_path": str(single_roi_file),
        })

    # Ghép tất cả các tile thành 1 ảnh tổng quan Bước 3
    if summary_tiles:
        all_rois_vis = np.vstack(summary_tiles)
    else:
        all_rois_vis = np.zeros((100, 320, 3), dtype=np.uint8)

    out_summary = output_dir / f"{stem}_step3_all_rois.jpg"
    safe_imwrite(out_summary, all_rois_vis)

    return {
        "crops": crops_data,
        "step3_saved_path": str(out_summary),
    }
