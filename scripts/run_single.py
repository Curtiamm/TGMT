"""Script chạy nhận diện riêng từng ảnh với đầy đủ 5 bước và hiển thị kết quả từng bước."""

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


def select_image_interactively() -> Path:
    """Cho phép người dùng chọn ảnh bằng số thứ tự nếu không truyền tham số."""
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = sorted([p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in valid_exts])

    if not images:
        print(f"Lỗi: Thư mục input/ hiện chưa có ảnh nào! Vui lòng đặt ảnh vào {INPUT_DIR}")
        sys.exit(1)

    print("\nDanh sách ảnh có sẵn trong thư mục input/:")
    print("-------------------------------------------------------")
    for i, img in enumerate(images, 1):
        print(f"  [{i}] {img.name}")
    print("-------------------------------------------------------")

    while True:
        choice = input(f"Chọn số thứ tự ảnh muốn chạy (1-{len(images)}) hoặc kéo thả file ảnh vào đây: ").strip().strip('"').strip("'")
        if not choice:
            continue
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(images):
                return images[idx - 1]
            else:
                print(f"Vui lòng nhập số từ 1 đến {len(images)}!")
        else:
            p = Path(choice)
            if p.is_file():
                return p
            p_in = INPUT_DIR / choice
            if p_in.is_file():
                return p_in
            print(f"Không tìm thấy file ảnh: {choice}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy nhận diện biển báo giao thông riêng cho 1 ảnh")
    parser.add_argument(
        "--image",
        "-i",
        default=None,
        help="Đường dẫn đến file ảnh cần nhận diện (nếu để trống sẽ hiển thị danh sách để chọn)",
    )
    parser.add_argument(
        "--conf",
        "-c",
        type=float,
        default=0.15,
        help="Ngưỡng tin cậy (mặc định: 0.15)",
    )
    args = parser.parse_args()

    if args.image:
        image_path = Path(args.image)
        if not image_path.is_file():
            # Thử tìm trong input/
            image_path = INPUT_DIR / args.image
            if not image_path.is_file():
                print(f"Lỗi: Không tìm thấy file ảnh: {args.image}")
                sys.exit(1)
    else:
        image_path = select_image_interactively()

    print("\n================================================================================")
    print(f"  KHỞI ĐỘNG PIPELINE 5 BƯỚC CHO ẢNH: {image_path.name}")
    print("================================================================================")

    pipeline = TrafficSignPipeline(model_path=DEFAULT_MODEL)

    print("\n[Đang chạy tuần tự 5 bước độc lập...]")
    res = pipeline.process_image(
        image_path=image_path,
        output_root=OUTPUT_DIR,
        conf=args.conf,
    )

    print("\n================================================================================")
    print("  KẾT QUẢ TỪNG BƯỚC ĐÃ ĐƯỢC LƯU TRỮ:")
    print("================================================================================")
    print(f"  • Bước 1 (Lọc màu HSV)         -> {res['step1_saved']}")
    print(f"  • Bước 2 (Dò hình học ROI)     -> {res['step2_saved']}")
    print(f"  • Bước 3 (Cắt ROI & CLAHE)     -> {res['step3_saved']}")
    print(f"  • Bước 4 (Nhị phân hóa số/hình)-> {res['step4_saved']}")
    print(f"  • Bước 5 (Báo cáo luật QCVN 41)-> {res['step5_report']}")
    print("--------------------------------------------------------------------------------")
    print(f"  ==> ẢNH KẾT QUẢ SAU CÙNG:       -> {res['final_image_path']}")
    print("================================================================================")

    signs = res["detected_signs"]
    print(f"\nPhát hiện thành công {len(signs)} biển báo:")
    for s in signs:
        qcvn_id = s.get("qcvn_sign_id", "")
        sim = s.get("template_similarity", 0.0)
        tpl_name = Path(s["template_path"]).name if s.get("template_path") else "Không có"
        print(f"  * [{s['sign_id']}] {s['class_name']} [{qcvn_id}] ({s['confidence']*100:.1f}%)")
        print(f"      - Mã QCVN 41: {qcvn_id} | Độ khớp mẫu chuẩn: {sim:.1f}% | File mẫu: {tpl_name}")
        if s.get("rule_corrected"):
            print(f"      - YOLO dự đoán: {s['model_class_name']} -> {s['correction_reason']}")
        print(f"      - Nhóm: {s['qcvn_group']} ({s['qcvn_code']}) - {s['standard_shape']}")
        print(f"      - Hình học: {s.get('shape_check', '')}")
        print(f"      - Phổ màu: {s['color_breakdown']}")

    # Tự động mở ảnh kết quả sau cùng
    final_p = Path(res["final_image_path"])
    if sys.platform == "win32" and final_p.is_file():
        os.startfile(str(final_p))


if __name__ == "__main__":
    main()
