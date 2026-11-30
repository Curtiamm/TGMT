"""Bộ điều phối quy trình 5 bước Thị giác máy tính (Pipeline Coordinator).

Nhiệm vụ:
- Tiếp nhận 1 ảnh đầu vào.
- Điều phối chạy tuần tự qua 5 bước độc lập:
  + Bước 1: Lọc màu quang học -> Lưu vào output/step1_color_filter/
  + Bước 2: Dò tìm hình học -> Lưu vào output/step2_shape_detection/
  + Bước 3: Cắt & chuẩn hóa ROI -> Lưu vào output/step3_roi_crops/
  + Bước 4: Nhị phân hóa đặc trưng -> Lưu vào output/step4_feature_extraction/
  + Bước 5: Phân loại theo luật QCVN 41 -> Lưu vào output/step5_classification/
- Xuất ảnh kết quả sau cùng duy nhất vào output/final_results/
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List, Optional
import cv2
import numpy as np
from ultralytics import YOLO

from pipeline.step1_color_filter import run_step1_color_filter
from pipeline.step2_shape_detector import run_step2_shape_detector
from pipeline.step3_roi_extractor import run_step3_roi_extractor
from pipeline.step4_feature_extractor import run_step4_feature_extractor
from pipeline.step5_classifier import run_step5_classifier
from pipeline.visualizer import render_and_save_final_image
from pipeline.io_utils import safe_read_image


class TrafficSignPipeline:
    """Hệ thống đường ống (Pipeline) 5 bước nhận diện biển báo giao thông."""

    def __init__(self, model_path: Path):
        self.model_path = model_path
        print(f"--> Nạp mô hình nhận diện: {model_path.name}")
        self.model = YOLO(str(model_path))
        self.names = self.model.names

    def process_image(
        self,
        image_path: Path,
        output_root: Path,
        conf: float = 0.15,
    ) -> Dict[str, Any]:
        """Xử lý 1 ảnh qua trọn vẹn 5 bước và lưu kết quả tương ứng của từng bước."""
        image_path = Path(image_path)
        stem = image_path.stem
        filename = image_path.name

        # Đọc ảnh an toàn
        image_bgr = safe_read_image(image_path)
        if image_bgr is None:
            raise ValueError(f"Không thể mở file ảnh: {image_path}")

        # Định nghĩa các thư mục lưu trữ theo từng bước
        dir_step1 = output_root / "step1_color_filter"
        dir_step2 = output_root / "step2_shape_detection"
        dir_step3 = output_root / "step3_roi_crops"
        dir_step4 = output_root / "step4_feature_extraction"
        dir_step5 = output_root / "step5_classification"
        dir_final = output_root / "final_results"

        # ---------------------------------------------------------------------
        # BƯỚC 1: LỌC MÀU SẮC QUANG HỌC
        # ---------------------------------------------------------------------
        res_step1 = run_step1_color_filter(image_bgr, dir_step1, stem)

        # ---------------------------------------------------------------------
        # BƯỚC 2: ĐỊNH VỊ HÌNH HỌC & ĐỀ XUẤT VÙNG ROI
        # ---------------------------------------------------------------------
        res_step2 = run_step2_shape_detector(image_bgr, res_step1, self, dir_step2, stem, conf=conf)

        # ---------------------------------------------------------------------
        # BƯỚC 3: CẮT ROI & CÂN CHUẨN ÁNH SÁNG CLAHE
        # ---------------------------------------------------------------------
        res_step3 = run_step3_roi_extractor(image_bgr, res_step2, dir_step3, stem)

        # ---------------------------------------------------------------------
        # BƯỚC 4: NHỊ PHÂN HÓA & TRÍCH XUẤT ĐẶC TRƯNG LÕI
        # ---------------------------------------------------------------------
        res_step4 = run_step4_feature_extractor(res_step3, dir_step4, stem)

        # ---------------------------------------------------------------------
        # BƯỚC 5: PHÂN LOẠI & SUY DIỄN THEO LUẬT QCVN 41:2019/BGTVT
        # ---------------------------------------------------------------------
        res_step5 = run_step5_classifier(res_step3, res_step4, dir_step5, stem)

        # ---------------------------------------------------------------------
        # XUẤT ẢNH KẾT QUẢ SAU CÙNG Ở 1 NƠI DUY NHẤT (final_results/)
        # ---------------------------------------------------------------------
        final_image_path = render_and_save_final_image(
            image_bgr=image_bgr,
            signs=res_step5["final_signs"],
            output_dir=dir_final,
            filename=filename,
        )

        return {
            "image_name": filename,
            "detected_signs": res_step5["final_signs"],
            "step1_saved": res_step1["step1_saved_path"],
            "step2_saved": res_step2["step2_saved_path"],
            "step3_saved": res_step3["step3_saved_path"],
            "step4_saved": res_step4["step4_saved_path"],
            "step5_report": res_step5["report_txt_path"],
            "final_image_path": str(final_image_path),
        }
