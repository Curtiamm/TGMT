"""Huấn luyện mô hình YOLO nhận diện biển báo giao thông Việt Nam."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình nhận diện biển báo")
    parser.add_argument("--data", default="configs/via.yaml", help="File cấu hình dataset YAML")
    parser.add_argument("--model", default="yolo11n.pt", help="Base model checkpoint (yolo11n.pt, yolo11s.pt, v.v.)")
    parser.add_argument("--epochs", type=int, default=50, help="Số epochs huấn luyện")
    parser.add_argument("--imgsz", type=int, default=640, help="Kích thước ảnh đầu vào")
    parser.add_argument("--batch", type=int, default=16, help="Kích thước batch size")
    parser.add_argument("--device", default=None, help="Thiết bị chạy: 0 (GPU), cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = (PROJECT_ROOT / args.data).resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy cấu hình dataset: {data_path}")

    print(f"--> Bắt đầu huấn luyện mô hình với base: {args.model}")
    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        seed=args.seed,
        degrees=45.0,
        shear=15.0,
        perspective=0.0008,
        project=str(PROJECT_ROOT / "models" / "runs"),
        name="train_yolo11",
        exist_ok=True,
    )
    print("--> Hoàn thành huấn luyện!")


if __name__ == "__main__":
    main()
