"""Script dòng lệnh (CLI) nhận diện biển báo giao thông nhanh chóng."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detector import TrafficSignDetector
from src.explainer import explain_detection

DEFAULT_MODEL = PROJECT_ROOT / "models" / "best.onnx" if (PROJECT_ROOT / "models" / "best.onnx").is_file() else PROJECT_ROOT / "models" / "best.pt"
INPUT_DIR = PROJECT_ROOT / "input"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nhận diện biển báo giao thông Việt Nam")
    parser.add_argument(
        "--source",
        default=str(INPUT_DIR),
        help="Đường dẫn file ảnh, thư mục ảnh, video hoặc URL DroidCam (mặc định: thư mục input/)",
    )
    parser.add_argument(
        "--weights",
        default=str(DEFAULT_MODEL),
        help="Đường dẫn file trọng số mô hình (.pt)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.15,
        help="Ngưỡng tin cậy (mặc định tự động: 0.15)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "output"),
        help="Thư mục lưu ảnh kết quả",
    )
    parser.add_argument(
        "--explain",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="In chi tiết giải thích (tắt bằng --no-explain)",
    )
    return parser.parse_args()


def safe_imread(path: Path) -> np.ndarray | None:
    """Đọc ảnh an toàn trên Windows hỗ trợ đường dẫn tiếng Việt và Unicode."""
    try:
        with open(path, "rb") as f:
            bytes_data = bytearray(f.read())
            arr = np.asarray(bytes_data, dtype=np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def safe_imwrite(path: Path, img: np.ndarray) -> bool:
    """Lưu ảnh an toàn trên Windows hỗ trợ đường dẫn tiếng Việt và Unicode."""
    try:
        ext = path.suffix if path.suffix else ".jpg"
        success, encoded = cv2.imencode(ext, img)
        if success:
            with open(path, "wb") as f:
                f.write(encoded)
            return True
        return False
    except Exception:
        return False


def main() -> None:
    args = parse_args()
    source_path = Path(args.source)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"--> Nạp mô hình: {args.weights}")
    detector = TrafficSignDetector(model_path=args.weights)

    if source_path.is_file():
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        if source_path.suffix.lower() in valid_exts:
            print(f"--> Đang xử lý 1 file ảnh: {source_path.name}")
            frame_bgr = safe_imread(source_path)
            if frame_bgr is None:
                print(f"Lỗi: Không thể đọc file ảnh: {source_path}")
                return

            annotated, detections = detector.predict_image(frame_bgr, conf=args.conf)
            out_file = output_dir / f"result_{source_path.name}"
            safe_imwrite(out_file, annotated)

            print(f"\n=======================================================")
            print(f"  KẾT QUẢ: Phát hiện {len(detections)} biển báo trong {source_path.name}")
            print(f"=======================================================")
            for i, det in enumerate(detections, 1):
                print(f"[{i}] {det['class_name']} | Độ tin cậy: {det['confidence']*100:.1f}%")
                print(f"    - Tọa độ: {det['box']}")

                if args.explain:
                    exp = explain_detection(frame_bgr, det, detector.names)
                    print(f"    - Nhóm: {exp['category']} ({exp['shape_standard']})")
                    print(f"    - Phổ màu: {exp['colors_breakdown']}")

            print(f"\n==> Đã lưu ảnh kết quả tại: {out_file}")
        elif source_path.suffix.lower() in [".mp4", ".avi", ".mov"]:
            out_file = output_dir / f"result_{source_path.name}"
            print(f"--> Đang xử lý video: {source_path.name}")
            detector.predict_video(source_path, out_file, conf=args.conf)
            print(f"==> Video kết quả đã lưu tại: {out_file}")
    elif source_path.is_dir():
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        imgs = sorted([p for p in source_path.iterdir() if p.is_file() and p.suffix.lower() in valid_exts])
        print(f"--> Quét thư mục: {source_path} (Tìm thấy {len(imgs)} ảnh hợp lệ)\n")
        print("==========================================================================")
        total_detections = 0
        for idx, img in enumerate(imgs, 1):
            frame_bgr = safe_imread(img)
            if frame_bgr is None:
                print(f"  [{idx}/{len(imgs)}] {img.name:<30} -> ❌ Lỗi đọc ảnh")
                continue

            annotated, dets = detector.predict_image(frame_bgr, conf=args.conf)
            out_file = output_dir / f"result_{img.name}"
            safe_imwrite(out_file, annotated)
            total_detections += len(dets)

            if dets:
                det_names = ", ".join([f"'{d['class_name']}' ({d['confidence']*100:.1f}%)" for d in dets])
                print(f"  [{idx}/{len(imgs)}] {img.name:<30} ->  {det_names}")
                if args.explain:
                    for d in dets:
                        exp = explain_detection(frame_bgr, d, detector.names)
                        print(f"         └─ Nhóm: {exp['category']} | Phổ màu: {exp['colors_breakdown']}")
            else:
                print(f"  [{idx}/{len(imgs)}] {img.name:<30} -> ⚠️ Không phát hiện (hoặc góc quá nghiêng)")
        print("==========================================================================")
        print(f"\n==> HOÀN TẤT! Đã quét {len(imgs)} ảnh, phát hiện tổng cộng {total_detections} biển báo.")
        print(f"==> Toàn bộ ảnh kết quả đã lưu tại thư mục: {output_dir}")
    else:
        print(f"Lỗi: Không tìm thấy file hoặc nguồn: {args.source}")


if __name__ == "__main__":
    main()
