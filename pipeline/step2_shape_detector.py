"""Bước 2: Định vị hình học & Tìm vùng quan tâm (Shape Detection & ROI Proposals).

Nhiệm vụ:
- Lấy vùng đề xuất (x1, y1, x2, y2) từ mô hình YOLO.
- Dùng mặt nạ màu của Bước 1 bên trong từng vùng để đo tỷ lệ phủ màu biển báo.
- Dò contour lớn nhất trên mặt nạ màu, xấp xỉ đa giác (approxPolyDP) và độ tròn
  để phân loại hình học: Tam giác / Chữ nhật / Tròn.
- Lưu ảnh kết quả của bước 2 vào thư mục output/step2_shape_detection/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List, Optional
import cv2
import numpy as np

from pipeline.io_utils import safe_imwrite

SHAPE_TRIANGLE = "Tam giac"
SHAPE_RECT = "Chu nhat"
SHAPE_CIRCLE = "Tron"
SHAPE_UNKNOWN = "Khong xac dinh"


def shape_fit_scores(contour: np.ndarray) -> Dict[str, float]:
    area = cv2.contourArea(contour)
    if area <= 0:
        return {SHAPE_TRIANGLE: 0.0, SHAPE_RECT: 0.0, SHAPE_CIRCLE: 0.0}
    tri_area, _ = cv2.minEnclosingTriangle(contour.astype(np.float32))
    (rw, rh) = cv2.minAreaRect(contour)[1]
    rect_score = area / (rw * rh) if rw * rh > 0 else 0.0
    _, radius = cv2.minEnclosingCircle(contour)
    circle_score = area / (np.pi * radius * radius) if radius > 0 else 0.0

    # Biển tròn chụp xiên góc sẽ biến dạng thành elip (tỷ lệ lấp đầy HCN <= 0.85)
    if len(contour) >= 5 and rect_score <= 0.85:
        _, (ma, MA), _ = cv2.fitEllipse(contour)
        if ma > 0 and MA > 0 and min(ma, MA) / max(ma, MA) >= 0.35:
            ellipse_area = np.pi * (ma / 2.0) * (MA / 2.0)
            ellipse_fill = area / ellipse_area if ellipse_area > 0 else 0.0
            if 0.80 <= ellipse_fill <= 1.15:
                circle_score = max(circle_score, min(1.0, ellipse_fill))

    return {
        SHAPE_TRIANGLE: area / tri_area if tri_area > 0 else 0.0,
        SHAPE_RECT: rect_score,
        SHAPE_CIRCLE: circle_score,
    }


def classify_contour_shape(contour: np.ndarray) -> str:
    scores = shape_fit_scores(contour)
    best = max(scores, key=scores.get)
    return best if scores[best] >= 0.75 else SHAPE_UNKNOWN


def analyze_box_with_mask(mask: np.ndarray, box: tuple[int, int, int, int], pad_ratio: float = 0.15) -> Dict[str, Any]:
    h, w = mask.shape[:2]
    x1, y1, x2, y2 = box
    box_area = max(1, (x2 - x1) * (y2 - y1))
    coverage = float(np.count_nonzero(mask[y1:y2, x1:x2])) / box_area * 100

    px, py = int((x2 - x1) * pad_ratio), int((y2 - y1) * pad_ratio)
    ex1, ey1, ex2, ey2 = max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)
    sub = mask[ey1:ey2, ex1:ex2]
    if sub.size == 0:
        return {"color_coverage": round(coverage, 1), "shape": SHAPE_UNKNOWN, "contour": None}

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cx, cy = (x1 + x2) / 2 - ex1, (y1 + y2) / 2 - ey1
    inside = [c for c in contours if cv2.pointPolygonTest(c, (cx, cy), True) > -0.25 * min(x2 - x1, y2 - y1)]
    best: Optional[np.ndarray] = max(inside or contours, key=cv2.contourArea) if contours else None
    if best is None or cv2.contourArea(best) < 0.05 * box_area:
        return {"color_coverage": round(coverage, 1), "shape": SHAPE_UNKNOWN, "contour": None}

    hull = cv2.convexHull(best)
    return {
        "color_coverage": round(coverage, 1),
        "shape": classify_contour_shape(hull),
        "contour": hull + np.array([[ex1, ey1]]),
    }


def _rotate_image_bound(image_bgr: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Xoay ảnh quanh tâm với khung mở rộng không cắt góc và trả về ma trận xoay 2x3."""
    h, w = image_bgr.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(h * sin_a + w * cos_a)
    new_h = int(h * cos_a + w * sin_a)
    M[0, 2] += (new_w / 2.0) - cx
    M[1, 2] += (new_h / 2.0) - cy
    rotated = cv2.warpAffine(image_bgr, M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
    return rotated, M


def _extract_yolo_detections(detector: Any, img: np.ndarray, conf: float) -> List[tuple[tuple[int, int, int, int], float, int, str]]:
    res = detector.model.predict(img, conf=conf, verbose=False)[0]
    if res.boxes is None:
        return []
    ih, iw = img.shape[:2]
    out = []
    for b in res.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(iw, x2), min(ih, y2)
        if x2 > x1 and y2 > y1:
            cls_id = int(b.cls[0].item())
            out.append(((x1, y1, x2, y2), float(b.conf[0].item()), cls_id, detector.names.get(cls_id, f"Class {cls_id}")))
    return out


def run_step2_shape_detector(
    image_bgr: np.ndarray,
    step1_result: Dict[str, Any],
    detector: Any,
    output_dir: Path,
    stem: str,
    conf: float = 0.15,
) -> Dict[str, Any]:
    """Thực thi Bước 2: Dò tìm hình học và đề xuất các vùng ROI."""
    output_dir.mkdir(parents=True, exist_ok=True)
    h, w = image_bgr.shape[:2]
    vis_img = image_bgr.copy()
    combined_mask = step1_result.get("combined_mask")
    if combined_mask is None:
        combined_mask = np.zeros((h, w), dtype=np.uint8)

    proposals: List[Dict[str, Any]] = []

    if detector is not None and hasattr(detector, "model"):
        raw_dets = _extract_yolo_detections(detector, image_bgr, conf)
        det_angle = 0.0

        # Fallback đa góc & kéo dãn phối cảnh khi ảnh gốc nghiêng mạnh khiến YOLO góc 0° bỏ sót
        if not raw_dets:
            fb_conf = min(conf, 0.05)
            candidates: List[tuple[float, float, List[tuple[tuple[int, int, int, int], float, int, str]]]] = []

            def _map_and_filter(dets: List[tuple[tuple[int, int, int, int], float, int, str]], inv_M: np.ndarray, angle_val: float) -> None:
                mapped: List[tuple[tuple[int, int, int, int], float, int, str]] = []
                for (rx1, ry1, rx2, ry2), sc, cid, cname in dets:
                    if rx2 - rx1 < 42 or ry2 - ry1 < 42:
                        continue
                    corners = np.array([[[rx1, ry1], [rx2, ry1], [rx2, ry2], [rx1, ry2]]], dtype=np.float32)
                    orig_corners = cv2.transform(corners, inv_M)[0]
                    ox1 = max(0, int(np.floor(orig_corners[:, 0].min())))
                    oy1 = max(0, int(np.floor(orig_corners[:, 1].min())))
                    ox2 = min(w, int(np.ceil(orig_corners[:, 0].max())))
                    oy2 = min(h, int(np.ceil(orig_corners[:, 1].max())))
                    if ox2 - ox1 < 40 or oy2 - oy1 < 40:
                        continue
                    geo_chk = analyze_box_with_mask(combined_mask, (ox1, oy1, ox2, oy2))
                    if geo_chk["color_coverage"] < 3.0:
                        continue
                    mapped.append(((ox1, oy1, ox2, oy2), sc, cid, cname))
                if mapped:
                    # Ưu tiên ứng viên có độ tin cậy cao và kích thước vùng biển rõ ràng
                    rank = max(d[1] * min(1.0, ((d[0][2] - d[0][0]) * (d[0][3] - d[0][1])) / max(1.0, 0.015 * w * h)) for d in mapped)
                    candidates.append((rank, angle_val, mapped))

            for angle in (-30.0, 30.0, -60.0, 60.0, -90.0, 90.0, 180.0):
                rot_img, M = _rotate_image_bound(image_bgr, angle)
                dets = _extract_yolo_detections(detector, rot_img, conf)
                if dets:
                    _map_and_filter(dets, cv2.invertAffineTransform(M), angle)

            for sx, sy in ((2.0, 1.0), (2.5, 1.0), (1.0, 2.0)):
                stretched = cv2.resize(image_bgr, (int(w * sx), int(h * sy)), interpolation=cv2.INTER_LINEAR)
                dets = _extract_yolo_detections(detector, stretched, fb_conf)
                if dets:
                    _map_and_filter(dets, np.array([[1.0 / sx, 0.0, 0.0], [0.0, 1.0 / sy, 0.0]], dtype=np.float32), 0.0)

            if candidates:
                _, det_angle, raw_dets = max(candidates, key=lambda x: x[0])

        for (x1, y1, x2, y2), score, cls_id, cls_name in raw_dets:
            geo = analyze_box_with_mask(combined_mask, (x1, y1, x2, y2))
            proposals.append({
                "box": (x1, y1, x2, y2),
                "confidence": score,
                "class_id": cls_id,
                "class_name": cls_name,
                "shape_guess": geo["shape"],
                "color_coverage": geo["color_coverage"],
                "contour": geo["contour"],
                "rotation_angle": det_angle,
            })

    banner_h = max(40, int(h * 0.04))
    cv2.rectangle(vis_img, (0, 0), (w, banner_h), (25, 25, 25), -1)
    status_txt = f"BUOC 2: DINH VI HINH HOC - Phat hien {len(proposals)} bien bao tiem nang"
    cv2.putText(vis_img, status_txt, (15, int(banner_h * 0.68)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    for idx, prop in enumerate(proposals, 1):
        x1, y1, x2, y2 = prop["box"]
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        if prop["contour"] is not None:
            cv2.drawContours(vis_img, [prop["contour"]], -1, (255, 0, 255), 2)

        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.drawMarker(vis_img, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)

        tag = f"ROI #{idx}: {prop['shape_guess']} | mau {prop['color_coverage']:.0f}%"
        cv2.putText(vis_img, tag, (x1, max(banner_h + 15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    out_file = output_dir / f"{stem}_step2_shape_detection.jpg"
    safe_imwrite(out_file, vis_img)

    for prop in proposals:
        prop.pop("contour", None)

    return {
        "proposals": proposals,
        "step2_saved_path": str(out_file),
    }
