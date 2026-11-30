"""Script đo lường tốc độ (Benchmark) mô hình nhận diện biển báo trên Google Colab / GPU máy chủ.

Hướng dẫn chạy trên Google Colab:
    !python benchmark_colab.py --weights best.pt
"""

import time
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch

try:
    from ultralytics import YOLO
except ImportError:
    print("Vui lòng cài đặt ultralytics: pip install ultralytics")
    exit(1)


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark tốc độ YOLO trên Colab / GPU")
    parser.add_argument("--weights", default="models/best.pt", help="Đường dẫn file mô hình .pt")
    parser.add_argument("--image", default="input/sample.jpg", help="Đường dẫn ảnh test (nếu không có sẽ tự tạo ảnh 640x640)")
    parser.add_argument("--imgsz", type=int, default=640, help="Kích thước ảnh đầu vào (mặc định: 640)")
    parser.add_argument("--rounds", type=int, default=30, help="Số lượt chạy để tính trung bình")
    return parser.parse_args()


def benchmark_device(model_path: str, img: np.ndarray, device: str, rounds: int = 30):
    print(f"\n=======================================================")
    print(f"  ĐO TỐC ĐỘ TRÊN THIẾT BỊ: {device.upper()}")
    print(f"=======================================================")

    is_cuda = "cuda" in device and torch.cuda.is_available()
    if is_cuda:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"  • Tên GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")
    else:
        print("  • Thiết bị: CPU")

    # Nạp mô hình
    model = YOLO(model_path)

    # 1. Khởi động (Warm-up)
    print("  • Đang khởi động (Warm-up 5 lượt)...")
    for _ in range(5):
        _ = model.predict(img, device=device, verbose=False)
        if is_cuda:
            torch.cuda.synchronize()

    # 2. Đo đạc chính thức
    print(f"  • Đang đo đạc {rounds} lượt lặp...")
    times = []
    pre_times = []
    inf_times = []
    post_times = []

    for _ in range(rounds):
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        
        results = model.predict(img, device=device, verbose=False)
        
        if is_cuda:
            torch.cuda.synchronize()
        total_time = (time.perf_counter() - t0) * 1000
        
        times.append(total_time)
        speed = results[0].speed
        pre_times.append(speed.get("preprocess", 0))
        inf_times.append(speed.get("inference", 0))
        post_times.append(speed.get("postprocess", 0))

    avg_total = sum(times) / len(times)
    avg_pre = sum(pre_times) / len(pre_times)
    avg_inf = sum(inf_times) / len(inf_times)
    avg_post = sum(post_times) / len(post_times)
    fps = 1000.0 / avg_total

    print("\n  --> KẾT QUẢ ĐO ĐẠC:")
    print(f"      + Tiền xử lý (Preprocess):     {avg_pre:.2f} ms")
    print(f"      + Suy luận mạng (Inference):    {avg_inf:.2f} ms")
    print(f"      + Hậu xử lý (Postprocess NMS):  {avg_post:.2f} ms")
    print(f"      ------------------------------------------")
    print(f"      ==> TỔNG THỜI GIAN 1 ẢNH:       {avg_total:.2f} ms")
    print(f"      ==> TỐC ĐỘ KHUNG HÌNH (FPS):    ~{fps:.1f} FPS")

    return {
        "device": device,
        "total_ms": avg_total,
        "inference_ms": avg_inf,
        "fps": fps,
        "boxes": len(results[0].boxes) if results[0].boxes is not None else 0
    }


def main():
    args = parse_args()
    weights_path = Path(args.weights)
    if not weights_path.exists():
        # Thử tìm best.pt trong các thư mục con
        candidates = list(Path(".").glob("**/best.pt"))
        if candidates:
            weights_path = candidates[0]
            print(f"Tự động chọn file weights: {weights_path}")
        else:
            print(f"Lỗi: Không tìm thấy file {args.weights}!")
            return

    # Chuẩn bị ảnh test
    img_path = Path(args.image)
    if img_path.is_file():
        img = cv2.imread(str(img_path))
        print(f"Sử dụng ảnh test: {img_path.name} ({img.shape[1]}x{img.shape[0]})")
    else:
        print(f"Tạo ảnh giả lập chuẩn ({args.imgsz}x{args.imgsz}x3)...")
        img = np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8)

    # Đo trên GPU (nếu có)
    gpu_res = None
    if torch.cuda.is_available():
        gpu_res = benchmark_device(str(weights_path), img, device="0", rounds=args.rounds)
    else:
        print("\n[Lưu ý]: Không tìm thấy GPU CUDA. Vui lòng vào Runtime -> Change runtime type -> Chọn T4 GPU trên Colab!")

    # Đo trên CPU để đối chiếu
    cpu_res = benchmark_device(str(weights_path), img, device="cpu", rounds=max(10, args.rounds // 2))

    # Bảng tổng kết so sánh
    print("\n" + "=" * 65)
    print("                      BẢNG TỔNG KẾT TỐC ĐỘ                       ")
    print("=" * 65)
    print(f"{'Thiết bị':<20} | {'Inference':<12} | {'Tổng 1 ảnh':<12} | {'Tốc độ (FPS)':<12}")
    print("-" * 65)
    if gpu_res:
        gpu_label = f"GPU ({torch.cuda.get_device_name(0).split()[0]})"
        print(f"{gpu_label:<20} | {gpu_res['inference_ms']:>6.2f} ms    | {gpu_res['total_ms']:>6.2f} ms    | ~{gpu_res['fps']:>5.1f} FPS")
    print(f"{'CPU':<20} | {cpu_res['inference_ms']:>6.2f} ms    | {cpu_res['total_ms']:>6.2f} ms    | ~{cpu_res['fps']:>5.1f} FPS")
    print("=" * 65)

    if gpu_res and cpu_res:
        speedup = cpu_res['total_ms'] / gpu_res['total_ms']
        print(f"\n=> GPU chạy NHANH GẤP {speedup:.1f} LẦN so với CPU!")


if __name__ == "__main__":
    main()
