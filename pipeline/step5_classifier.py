"""Bước 5: Phân loại & Suy diễn Động cơ Luật QCVN 41:2019/BGTVT (Deterministic Classification).

Nhiệm vụ:
- Tổng hợp toàn bộ dữ liệu từ 4 bước trước: Phổ màu (Bước 1), Hình học (Bước 2), ROI khử nhiễu (Bước 3), Nhị phân hóa (Bước 4).
- Phân loại biển báo theo 4 nhóm quy chuẩn của Bộ Giao thông Vận tải (QCVN 41:2019/BGTVT):
  + Nhóm P: Biển báo cấm (Hình tròn, viền đỏ, nền trắng)
  + Nhóm R: Biển hiệu lệnh (Hình tròn, nền xanh lam)
  + Nhóm W: Biển cảnh báo nguy hiểm (Hình tam giác đều, viền đỏ, nền vàng)
  + Nhóm I: Biển chỉ dẫn (Hình chữ nhật / vuông, nền xanh lam)
- Xuất báo cáo tường minh (Explainable Report) chi tiết từng biển báo ra file .txt và .json trong thư mục output/step5_classification/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, List
import cv2
import numpy as np

from pipeline.template_matcher import best_match_among, classes_with_prefix, group_from_code, match_sign_template
from pipeline.visualizer import format_full_display_name


def analyze_roi_colors(roi_bgr: np.ndarray) -> Dict[str, float]:
    """Phân tích tỷ lệ phần trăm màu sắc quang học trong vùng ROI."""
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    total_px = roi_bgr.shape[0] * roi_bgr.shape[1]
    if total_px == 0:
        return {"Đỏ": 0.0, "Xanh lam": 0.0, "Vàng": 0.0, "Trắng": 0.0}

    m_r1 = cv2.inRange(hsv, np.array([0, 70, 50]), np.array([10, 255, 255]))
    m_r2 = cv2.inRange(hsv, np.array([165, 70, 50]), np.array([180, 255, 255]))
    m_red = m_r1 | m_r2
    m_blue = cv2.inRange(hsv, np.array([95, 70, 50]), np.array([135, 255, 255]))
    m_yellow = cv2.inRange(hsv, np.array([15, 80, 80]), np.array([38, 255, 255]))
    m_white = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 45, 255]))

    return {
        "Đỏ": round(float(np.count_nonzero(m_red)) / total_px * 100, 1),
        "Xanh lam": round(float(np.count_nonzero(m_blue)) / total_px * 100, 1),
        "Vàng": round(float(np.count_nonzero(m_yellow)) / total_px * 100, 1),
        "Trắng": round(float(np.count_nonzero(m_white)) / total_px * 100, 1),
    }


EXPECTED_SHAPE = {
    "Nhóm P": "Tron",
    "Nhóm DP": "Tron",
    "Nhóm R": "Tron",
    "Nhóm W": "Tam giac",
    "Nhóm I": "Chu nhat",
}


def correct_class_with_rules(
    cls_name: str,
    roi_bgr: np.ndarray,
    colors: Dict[str, float],
    num_contours: int,
    conf: float,
) -> tuple[str, bool, str]:
    """Áp dụng động cơ luật sửa sai (Rule-based Error Correction) cho mô hình AI.

    Trả về (tên_biển, có_sửa_hay_không, lý_do). Độ tin cậy của mô hình không bị thay đổi.
    """
    name_lower = cls_name.lower()
    blue_ratio = colors.get("Xanh lam", 0.0)
    red_ratio = colors.get("Đỏ", 0.0)
    yellow_ratio = colors.get("Vàng", 0.0)

    if "hết" in name_lower and blue_ratio > 35.0:
        candidates = [
            n for n in classes_with_prefix("R") + classes_with_prefix("I")
            if is_blue_template(n)
        ]
        best_name, best_sim = best_match_among(roi_bgr, candidates)
        if best_name:
            reason = (
                f"Động cơ luật phủ quyết: AI đoán '{cls_name}' (biển nền trắng) nhưng đo được {blue_ratio}% màu Xanh lam "
                f"-> So khớp {len(candidates)} biển mẫu nền xanh, chọn '{best_name}' (độ khớp {best_sim:.1f}%)."
            )
            return best_name, True, reason
        return cls_name, False, f"Cảnh báo: đo được {blue_ratio}% màu Xanh lam, không khớp biển '{cls_name}' nhưng không tìm được mẫu thay thế."

    if "người đi bộ" in name_lower and conf < 0.35 and (yellow_ratio > 15.0 or red_ratio > 15.0) and num_contours >= 4:
        reason = (
            f"Động cơ luật sửa sai: Phát hiện {num_contours} nét ký tự chữ trên nền vàng viền đỏ "
            f"-> Nhận diện là Biển Đi Chậm (W.245a)."
        )
        return "Biển cảnh báo: Đi chậm (W.245a)", True, reason

    return cls_name, False, "Phù hợp với nhận định ban đầu của mô hình."


MIN_SHAPE_SIDE = 48


def is_blue_template(class_name: str) -> bool:
    tpl = match_sign_template(class_name).get("template_img")
    return tpl is not None and analyze_roi_colors(tpl)["Xanh lam"] > 20.0


def determine_qcvn_group(qcvn_code: str, colors: Dict[str, float]) -> Dict[str, str]:
    """Xác định nhóm quy chuẩn theo tiền tố mã hiệu QCVN 41:2019/BGTVT (P, DP, R, W, I)."""
    group = group_from_code(qcvn_code)
    if group["group_code"] != "Nhóm Khác":
        return group

    if colors.get("Đỏ", 0) > 12 and colors.get("Vàng", 0) > 10:
        return {
            "group_code": "Nhóm W",
            "group_name": "Biển Cảnh Báo Nguy Hiểm",
            "standard_shape": "Hình tam giác, viền đỏ, nền vàng",
            "meaning": "Không tra được mã hiệu, suy luận từ phổ màu viền đỏ và nền vàng.",
        }
    if colors.get("Xanh lam", 0) > 18:
        return {
            "group_code": "Nhóm R / I",
            "group_name": "Biển Hiệu Lệnh / Chỉ Dẫn",
            "standard_shape": "Nền xanh lam",
            "meaning": "Không tra được mã hiệu, suy luận từ phổ màu nền xanh lam.",
        }
    return group


def expected_shape(group_code: str, qcvn_code: str) -> str | None:
    if group_code == "Nhóm R":
        digits = "".join(ch for ch in qcvn_code.split(".", 1)[-1] if ch.isdigit())[:3]
        if digits and int(digits) >= 400:
            return "Chu nhat"
    return EXPECTED_SHAPE.get(group_code)


def check_shape(group_code: str, shape_guess: str, qcvn_code: str = "", min_side: int = MIN_SHAPE_SIDE) -> str:
    if min_side < MIN_SHAPE_SIDE:
        return f"Bỏ qua: biển chỉ {min_side} px (< {MIN_SHAPE_SIDE} px), quá nhỏ để đối chiếu hình học tin cậy."
    expected = expected_shape(group_code, qcvn_code)
    if not expected or not shape_guess or shape_guess == "Khong xac dinh":
        return "Không đủ dữ liệu để đối chiếu hình học."
    if shape_guess == expected:
        return f"Khớp: contour dạng '{shape_guess}' đúng chuẩn {group_code}."
    return f"Lệch: contour dạng '{shape_guess}', chuẩn {group_code} là '{expected}'."


def run_step5_classifier(
    step3_result: Dict[str, Any],
    step4_result: Dict[str, Any],
    output_dir: Path,
    stem: str,
) -> Dict[str, Any]:
    """Thực thi Bước 5: Phân loại, áp dụng động cơ luật và xuất báo cáo chi tiết."""
    output_dir.mkdir(parents=True, exist_ok=True)
    crops = step3_result.get("crops", [])
    features = step4_result.get("features", [])

    final_signs: List[Dict[str, Any]] = []
    report_lines: List[str] = [
        "================================================================================",
        f"               BÁO CÁO PHÂN TÍCH NHẬN DIỆN BIỂN BÁO GIAO THÔNG                  ",
        f"Ảnh nguồn: {stem}                                                               ",
        "Quy chuẩn đối soát: QCVN 41:2019/BGTVT (Bộ Giao thông Vận tải Việt Nam)         ",
        "================================================================================",
        "",
    ]

    for i, crop in enumerate(crops):
        idx = crop["idx"]
        cls_name = crop.get("class_name", "Biển báo chưa xác định")
        conf = crop.get("confidence", 0.0)
        box = crop["box"]

        # 1. Phân tích màu sắc quang học
        colors = analyze_roi_colors(crop["crop_clahe"])

        # 2. Lấy đặc trưng nhị phân từ Bước 4
        feat = features[i] if i < len(features) else {}
        num_contours = feat.get("num_contours", 0)
        fg_ratio = feat.get("fg_ratio", 0.0)

        # 3. Áp dụng Động cơ Luật sửa sai cho các ảo giác của mô hình
        crop_clahe = crop.get("crop_clahe")
        model_cls_name = cls_name
        cls_name, corrected, reason = correct_class_with_rules(cls_name, crop_clahe, colors, num_contours, conf)

        # 4. So khớp với kho biển mẫu đồ họa chuẩn QCVN 41
        tpl_match = match_sign_template(cls_name, crop_clahe)
        qcvn_sign_id = tpl_match.get("qcvn_code", "QCVN 41")
        tpl_path = tpl_match.get("template_path")
        tpl_sim = tpl_match.get("similarity", 0.0)

        # 5. Đối soát nhóm quy chuẩn theo mã hiệu và hình học từ Bước 2
        qcvn = determine_qcvn_group(qcvn_sign_id, colors)
        display_name = format_full_display_name(cls_name, qcvn_sign_id, qcvn["group_code"])
        shape_guess = crop.get("shape_guess", "")
        shape_check = check_shape(qcvn["group_code"], shape_guess, qcvn_sign_id, min(box[2] - box[0], box[3] - box[1]))

        sign_info = {
            "sign_id": idx,
            "class_name": cls_name,
            "display_name": display_name,
            "model_class_name": model_cls_name,
            "confidence": conf,
            "rule_corrected": corrected,
            "correction_reason": reason,
            "box": box,
            "qcvn_group": qcvn["group_name"],
            "qcvn_code": qcvn["group_code"],
            "qcvn_sign_id": qcvn_sign_id,
            "template_path": tpl_path,
            "template_similarity": tpl_sim,
            "template_img": tpl_match.get("template_img"),
            "standard_shape": qcvn["standard_shape"],
            "legal_meaning": qcvn["meaning"],
            "color_breakdown": colors,
            "shape_guess": shape_guess,
            "shape_check": shape_check,
            "color_coverage": crop.get("color_coverage", 0.0),
            "feature_details": {
                "num_contours": num_contours,
                "foreground_ratio": round(fg_ratio, 1),
            },
        }
        final_signs.append(sign_info)

        # Ghi vào báo cáo văn bản
        tpl_info_str = f"Mã hiệu: {qcvn_sign_id}"
        if tpl_sim > 0:
            tpl_info_str += f" | Độ khớp mẫu: {tpl_sim:.1f}%"
        if tpl_path:
            tpl_info_str += f" | File mẫu: {Path(tpl_path).name}"

        report_lines.extend([
            f"--- [BIỂN BÁO #{idx}]: {display_name.upper()} ({qcvn_sign_id}) ---",
            f"  • Mô hình YOLO dự đoán: '{model_cls_name}' | Độ tin cậy: {conf * 100:.1f}%",
            f"  • Động cơ luật: {reason}",
            f"  • Đối chiếu mẫu chuẩn: {tpl_info_str}",
            f"  • Tọa độ Bounding Box: (x1={box[0]}, y1={box[1]}, x2={box[2]}, y2={box[3]}) | Kích thước: {box[2]-box[0]}x{box[3]-box[1]} px",
            f"  • Nhóm quy chuẩn: {qcvn['group_name']} ({qcvn['group_code']})",
            f"  • Hình thái tiêu chuẩn: {qcvn['standard_shape']}",
            f"  • Hình học đo được (Bước 2): {shape_check}",
            f"  • Ý nghĩa pháp lý: {qcvn['meaning']}",
            f"  • Phổ màu vật lý đo được: Đỏ={colors['Đỏ']}%, Xanh lam={colors['Xanh lam']}%, Vàng={colors['Vàng']}%, Trắng={colors['Trắng']}%",
            f"  • Đặc trưng nhị phân lõi: {num_contours} đường nét ký tự/hình học | Chiếm {fg_ratio:.1f}% diện tích lõi",
            "",
        ])

    if not final_signs:
        report_lines.append("⚠️ Không phát hiện biển báo đạt chuẩn trên bức ảnh này.")

    report_lines.append("================================================================================")

    # Lưu file báo cáo dạng văn bản (.txt)
    report_txt_file = output_dir / f"{stem}_report.txt"
    with open(report_txt_file, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    # Chuẩn bị dữ liệu JSON sạch (loại bỏ numpy array template_img)
    clean_json_signs = []
    for s in final_signs:
        item = dict(s)
        item.pop("template_img", None)
        clean_json_signs.append(item)

    # Lưu file dữ liệu dạng JSON (.json)
    report_json_file = output_dir / f"{stem}_classification.json"
    with open(report_json_file, "w", encoding="utf-8") as f:
        json.dump(clean_json_signs, f, ensure_ascii=False, indent=2)

    return {
        "final_signs": final_signs,
        "report_txt_path": str(report_txt_file),
        "report_json_path": str(report_json_file),
    }
