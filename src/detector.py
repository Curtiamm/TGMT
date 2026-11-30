"""Module nhận diện biển báo giao thông sử dụng YOLO và Pillow font tiếng Việt."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

from pipeline.io_utils import get_vietnamese_font, safe_read_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best.onnx" if (PROJECT_ROOT / "models" / "best.onnx").is_file() else PROJECT_ROOT / "models" / "best.pt"


# Bảng màu sắc đẹp mắt cho các bounding box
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


class TrafficSignDetector:
    """Lớp xử lý nhận diện biển báo giao thông Việt Nam."""

    def __init__(self, model_path: Union[str, Path] = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path).resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file trọng số mô hình: {self.model_path}")

        self.model = YOLO(str(self.model_path))
        self.names = self.model.names  # Dict ánh xạ {class_id: class_name}

    def predict_frame(
        self,
        frame: np.ndarray,
        conf: float = 0.25,
        draw: bool = True,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Nhận diện biển báo trên một khung hình BGR (OpenCV format).

        Args:
            frame: Ảnh mảng numpy định dạng BGR.
            conf: Ngưỡng tin cậy (0.0 đến 1.0).
            draw: Vẽ bounding box và nhãn tiếng Việt lên ảnh.

        Returns:
            Tuple (ảnh_đã_vẽ_BGR, danh_sách_kết_quả)
        """
        results = self.model.predict(source=frame, conf=conf, verbose=False)[0]
        detections: List[Dict[str, Any]] = []

        boxes = results.boxes
        if boxes is None or len(boxes) == 0:
            return frame.copy(), detections

        # Chuẩn bị ảnh PIL để vẽ Unicode
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        draw_tool = ImageDraw.Draw(pil_img)

        img_w, img_h = pil_img.size

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            box_w = max(10, x2 - x1)
            box_h = max(10, y2 - y1)
            # Tự động điều chỉnh cỡ chữ cân đối theo kích cỡ biển báo để không bị che khuất biển bên cạnh
            box_font_size = max(13, min(22, int(box_w * 0.16)))
            font = get_vietnamese_font(size=box_font_size)

            cls_id = int(box.cls[0].item())
            score = float(box.conf[0].item())
            cls_name = self.names.get(cls_id, f"Class {cls_id}")

            detections.append({
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": score,
                "box": (x1, y1, x2, y2),
            })

            if not draw:
                continue

            color = PALETTE[cls_id % len(PALETTE)]
            # 1. Vẽ bounding box
            draw_tool.rectangle([(x1, y1), (x2, y2)], outline=color, width=3)

            # 2. Chuẩn bị nhãn
            label = f"{cls_name} ({score * 100:.1f}%)"

            # 3. Tính toán kích thước nền nhãn
            try:
                bbox_text = draw_tool.textbbox((x1, y1), label, font=font)
                text_w = bbox_text[2] - bbox_text[0]
                text_h = bbox_text[3] - bbox_text[1]
            except Exception:
                text_w, text_h = 100, box_font_size + 4

            pad = 4
            tag_y1 = max(0, y1 - text_h - pad * 2)
            tag_y2 = y1 if tag_y1 < y1 else y1 + text_h + pad * 2
            tag_x2 = min(img_w, x1 + text_w + pad * 2)

            # Vẽ nền chữ
            draw_tool.rectangle([(x1, tag_y1), (tag_x2, tag_y2)], fill=color)
            # Vẽ chữ tiếng Việt màu trắng
            draw_tool.text((x1 + pad, tag_y1 + pad), label, font=font, fill=(255, 255, 255))

        annotated_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return annotated_bgr, detections

    def predict_image(
        self,
        image_input: Union[str, Path, Image.Image, np.ndarray],
        conf: float = 0.25,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Nhận diện trên 1 file ảnh hoặc đối tượng ảnh."""
        if isinstance(image_input, (str, Path)):
            frame = safe_read_image(Path(image_input))
            if frame is None:
                raise ValueError(f"Không thể đọc file ảnh: {image_input}")
        elif isinstance(image_input, Image.Image):
            frame = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
        elif isinstance(image_input, np.ndarray):
            frame = image_input
        else:
            raise TypeError("Loại dữ liệu ảnh đầu vào không hợp lệ.")

        return self.predict_frame(frame, conf=conf)

    def predict_video(
        self,
        video_path: Union[str, Path],
        output_path: Union[str, Path],
        conf: float = 0.25,
        progress_callback: Callable[[float], None] | None = None,
    ) -> Path:
        """Nhận diện biển báo trên video và xuất ra file mp4 mới."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Không thể mở file video: {video_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        frame_idx = 0
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                annotated_frame, _ = self.predict_frame(frame, conf=conf)
                writer.write(annotated_frame)

                frame_idx += 1
                if progress_callback:
                    progress_callback(min(1.0, frame_idx / total_frames))
        finally:
            cap.release()
            writer.release()

        return output_path
