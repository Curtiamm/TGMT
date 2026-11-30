"""Script chạy nhận diện toàn bộ ảnh trong thư mục input/ qua quy trình 5 bước độc lập."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_MODEL = PROJECT_ROOT / "models" / "best.onnx" if (PROJECT_ROOT / "models" / "best.onnx").is_file() else PROJECT_ROOT / "models" / "best.pt"
INPUT_DIR = PROJECT_ROOT / "input"
OUTPUT_DIR = PROJECT_ROOT / "output"

from pipeline.pipeline_runner import TrafficSignPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy nhận diện toàn bộ ảnh trong thư mục input/")
    parser.add_argument(
        "--input-dir",
        "-i",
        default=str(INPUT_DIR),
        help="Thư mục chứa ảnh gốc cần nhận diện (mặc định: input/)",
    )
    parser.add_argument(
        "--conf",
        "-c",
        type=float,
        default=0.15,
        help="Ngưỡng tin cậy (mặc định: 0.15)",
    )
    args = parser.parse_args()

    input_path = Path(args.input_dir)
    if not input_path.is_dir():
        print(f"Lỗi: Không tìm thấy thư mục ảnh đầu vào: {input_path}")
        sys.exit(1)

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = sorted([p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in valid_exts])

    if not images:
        print(f"Lỗi: Thư mục {input_path} không có file ảnh hợp lệ nào!")
        sys.exit(1)

    print("================================================================================")
    print("      HỆ THỐNG THỊ GIÁC MÁY TÍNH NHẬN DIỆN BIỂN BÁO GIAO THÔNG VIỆT NAM         ")
    print(f"  Quét thư mục: {input_path.resolve()} (Tìm thấy {len(images)} ảnh)")
    print("================================================================================")

    pipeline = TrafficSignPipeline(model_path=DEFAULT_MODEL)

    total_signs = 0
    results_summary = []

    for idx, img_p in enumerate(images, 1):
        print(f"\n[{idx}/{len(images)}] Đang xử lý: {img_p.name} ...")
        try:
            res = pipeline.process_image(
                image_path=img_p,
                output_root=OUTPUT_DIR,
                conf=args.conf,
            )
            detected = res["detected_signs"]
            total_signs += len(detected)

            if detected:
                det_str = ", ".join([
                    f"'{s['class_name']}' [{s.get('qcvn_sign_id', '')}] ({s['confidence']*100:.1f}%)"
                    for s in detected
                ])
                print(f"       -> Phát hiện {len(detected)} biển: {det_str}")
            else:
                print("       -> ⚠️ Không phát hiện biển báo đạt chuẩn (hoặc góc quá nghiêng)")

            results_summary.append((img_p.name, len(detected), True))
        except Exception as e:
            print(f"       -> ❌ Lỗi xử lý: {e}")
            results_summary.append((img_p.name, 0, False))

    print("\n================================================================================")
    print("                              TỔNG KẾT QUÁ TRÌNH QUÉT                           ")
    print("================================================================================")
    print(f"• Tổng số ảnh đã xử lý: {len(images)}")
    print(f"• Tổng số biển báo phát hiện: {total_signs}")
    print("\n• CẤU TRÚC LƯU TRỮ KẾT QUẢ TỪNG BƯỚC:")
    print(f"  + Bước 1: {OUTPUT_DIR / 'step1_color_filter'}")
    print(f"  + Bước 2: {OUTPUT_DIR / 'step2_shape_detection'}")
    print(f"  + Bước 3: {OUTPUT_DIR / 'step3_roi_crops'}")
    print(f"  + Bước 4: {OUTPUT_DIR / 'step4_feature_extraction'}")
    print(f"  + Bước 5: {OUTPUT_DIR / 'step5_classification'}")
    print("--------------------------------------------------------------------------------")
    print(f"  ==> TOÀN BỘ ẢNH KẾT QUẢ SAU CÙNG Ở: {OUTPUT_DIR / 'final_results'}")
    print("================================================================================")

    # Tự động mở thư mục ảnh kết quả sau cùng
    final_dir = OUTPUT_DIR / "final_results"
    if sys.platform == "win32" and final_dir.is_dir():
        print("\nĐang mở thư mục ảnh kết quả sau cùng...")
        os.startfile(str(final_dir.resolve()))


if __name__ == "__main__":
    main()
