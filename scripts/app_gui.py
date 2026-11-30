"""Ứng dụng Windows Desktop (Tkinter) nhận diện biển báo giao thông Việt Nam."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional

from PIL import Image, ImageTk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.pipeline_runner import TrafficSignPipeline

INPUT_DIR = PROJECT_ROOT / "input"
OUTPUT_DIR = PROJECT_ROOT / "output"
DEFAULT_MODEL = (
    PROJECT_ROOT / "models" / "best.onnx"
    if (PROJECT_ROOT / "models" / "best.onnx").is_file()
    else PROJECT_ROOT / "models" / "best.pt"
)
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

BG = "#12161f"
PANEL = "#1b2230"
CARD = "#232c3d"
ACCENT = "#3b82f6"
TEXT = "#f1f5f9"
MUTED = "#94a3b8"


class TrafficSignApp(tk.Tk):
    """Giao diện Windows App cho hệ thống nhận diện biển báo 5 bước."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Nhận Diện Biển Báo Giao Thông Việt Nam (QCVN 41:2019)")
        self.geometry("1260x780")
        self.minsize(980, 640)
        self.configure(bg=BG)

        self.pipeline: Optional[TrafficSignPipeline] = None
        self.current_result: Optional[Dict[str, Any]] = None
        self.current_view_key = tk.StringVar(value="final_image_path")
        self.conf_var = tk.DoubleVar(value=0.15)
        self.status_var = tk.StringVar(value="Đang khởi tạo mô hình...")
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._busy = False

        self._build_ui()
        self.after(100, self._load_model_async)

    def _build_ui(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("Title.TLabel", background=PANEL, foreground=TEXT, font=("Segoe UI", 13, "bold"))
        style.configure("Muted.TLabel", background=PANEL, foreground=MUTED, font=("Segoe UI", 9))
        style.configure("TRadiobutton", background=PANEL, foreground=TEXT, font=("Segoe UI", 9, "bold"))
        style.map("TRadiobutton", background=[("active", CARD)])

        # Thanh công cụ trên cùng
        top = tk.Frame(self, bg=PANEL, padx=14, pady=10)
        top.pack(fill=tk.X)

        tk.Label(
            top,
            text="NHẬN DIỆN BIỂN BÁO GIAO THÔNG (QCVN 41:2019)",
            bg=PANEL,
            fg=TEXT,
            font=("Segoe UI", 12, "bold"),
        ).pack(side=tk.LEFT)

        btn_cfg = {
            "font": ("Segoe UI", 9, "bold"),
            "fg": TEXT,
            "relief": tk.FLAT,
            "padx": 12,
            "pady": 6,
            "cursor": "hand2",
        }
        self.btn_open = tk.Button(top, text="Chọn ảnh...", bg=ACCENT, activebackground="#2563eb", command=self._on_pick_image, **btn_cfg)
        self.btn_open.pack(side=tk.RIGHT, padx=(6, 0))

        self.btn_all = tk.Button(top, text="Chạy tất cả (input/)", bg="#0f766e", activebackground="#0d9488", command=self._on_run_all, **btn_cfg)
        self.btn_all.pack(side=tk.RIGHT, padx=6)

        self.btn_out = tk.Button(top, text="Mở output/", bg=CARD, activebackground="#334155", command=self._on_open_output, **btn_cfg)
        self.btn_out.pack(side=tk.RIGHT, padx=6)

        # Ngưỡng tin cậy
        conf_box = tk.Frame(top, bg=PANEL)
        conf_box.pack(side=tk.RIGHT, padx=14)
        self.conf_label = tk.Label(conf_box, text="Conf: 0.15", bg=PANEL, fg="#38bdf8", font=("Segoe UI", 9, "bold"))
        self.conf_label.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Scale(
            conf_box,
            from_=0.05,
            to=0.80,
            variable=self.conf_var,
            command=lambda v: self.conf_label.config(text=f"Conf: {float(v):.2f}"),
            length=120,
        ).pack(side=tk.LEFT)

        # Vùng nội dung chính
        body = tk.Frame(self, bg=BG, padx=12, pady=10)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        # Cột trái: Xem ảnh từng bước
        left = tk.Frame(body, bg=PANEL, padx=10, pady=10)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)

        tabs = tk.Frame(left, bg=PANEL)
        tabs.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        views = [
            ("Kết quả cuối", "final_image_path"),
            ("B1: Lọc màu", "step1_saved"),
            ("B2: Hình học", "step2_saved"),
            ("B3: ROI & Nắn", "step3_saved"),
            ("B4: Nhị phân", "step4_saved"),
        ]
        for label, key in views:
            ttk.Radiobutton(
                tabs,
                text=label,
                value=key,
                variable=self.current_view_key,
                command=self._refresh_image,
            ).pack(side=tk.LEFT, padx=(0, 10))

        self.canvas = tk.Canvas(left, bg="#0b0f17", highlightthickness=1, highlightbackground="#293548")
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _e: self._refresh_image())
        self.canvas.create_text(
            300,
            240,
            text="Chọn ảnh hoặc bấm 'Chạy tất cả (input/)' để bắt đầu",
            fill=MUTED,
            font=("Segoe UI", 11),
            tags="placeholder",
        )

        # Cột phải: Chi tiết biển báo phát hiện được
        right = tk.Frame(body, bg=PANEL, padx=12, pady=10)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)

        self.summary_label = tk.Label(
            right,
            text="CHI TIẾT NHẬN DIỆN (0 biển báo)",
            bg=PANEL,
            fg=TEXT,
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        )
        self.summary_label.grid(row=0, column=0, sticky="ew", pady=(0, 8))

        text_wrap = tk.Frame(right, bg=CARD)
        text_wrap.grid(row=1, column=0, sticky="nsew")
        text_wrap.rowconfigure(0, weight=1)
        text_wrap.columnconfigure(0, weight=1)

        self.detail_text = tk.Text(
            text_wrap,
            bg="#0f141e",
            fg=TEXT,
            font=("Consolas", 9),
            wrap=tk.WORD,
            relief=tk.FLAT,
            padx=10,
            pady=10,
            state=tk.DISABLED,
        )
        self.detail_text.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(text_wrap, command=self.detail_text.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.detail_text.configure(yscrollcommand=scroll.set)

        # Thanh trạng thái dưới cùng
        status_bar = tk.Label(
            self,
            textvariable=self.status_var,
            bg="#0b0f17",
            fg=MUTED,
            font=("Segoe UI", 9),
            anchor="w",
            padx=14,
            pady=6,
        )
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self.btn_open.config(state=state)
        self.btn_all.config(state=state)

    def _load_model_async(self) -> None:
        self._set_busy(True)

        def worker() -> None:
            try:
                pipe = TrafficSignPipeline(model_path=DEFAULT_MODEL)
                self.after(0, lambda: self._on_model_ready(pipe))
            except Exception as exc:
                self.after(0, lambda: self._on_error(f"Không nạp được mô hình: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    def _on_model_ready(self, pipe: TrafficSignPipeline) -> None:
        self.pipeline = pipe
        self._set_busy(False)
        self.status_var.set(f"Sẵn sàng | Mô hình: {DEFAULT_MODEL.name}")

    def _on_error(self, msg: str) -> None:
        self._set_busy(False)
        self.status_var.set(f"Lỗi: {msg}")
        messagebox.showerror("Lỗi hệ thống", msg)

    def _on_pick_image(self) -> None:
        if self._busy or self.pipeline is None:
            return
        init_dir = str(INPUT_DIR) if INPUT_DIR.is_dir() else str(PROJECT_ROOT)
        path_str = filedialog.askopenfilename(
            title="Chọn ảnh biển báo cần nhận diện",
            initialdir=init_dir,
            filetypes=[("Ảnh", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tất cả tệp", "*.*")],
        )
        if not path_str:
            return
        self._run_images_async([Path(path_str)])

    def _on_run_all(self) -> None:
        if self._busy or self.pipeline is None:
            return
        if not INPUT_DIR.is_dir():
            messagebox.showwarning("Thiếu thư mục", f"Không tìm thấy thư mục: {INPUT_DIR}")
            return
        images = sorted(p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS)
        if not images:
            messagebox.showinfo("Trống", "Thư mục input/ hiện chưa có ảnh nào.")
            return
        self._run_images_async(images)

    def _run_images_async(self, images: List[Path]) -> None:
        self._set_busy(True)
        conf = round(float(self.conf_var.get()), 2)
        total = len(images)

        def worker() -> None:
            last_res: Optional[Dict[str, Any]] = None
            total_signs = 0
            try:
                assert self.pipeline is not None
                for idx, img_path in enumerate(images, 1):
                    self.after(0, lambda i=idx, n=img_path.name: self.status_var.set(f"Đang xử lý [{i}/{total}]: {n} ..."))
                    res = self.pipeline.process_image(image_path=img_path, output_root=OUTPUT_DIR, conf=conf)
                    last_res = res
                    total_signs += len(res.get("detected_signs", []))
                self.after(0, lambda: self._on_batch_done(last_res, total, total_signs))
            except Exception as exc:
                self.after(0, lambda: self._on_error(f"Lỗi khi xử lý ảnh: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    def _on_batch_done(self, last_res: Optional[Dict[str, Any]], total_imgs: int, total_signs: int) -> None:
        self._set_busy(False)
        if last_res is not None:
            self.current_result = last_res
            self._refresh_image()
            self._refresh_details(last_res)
        self.status_var.set(f"Hoàn tất {total_imgs} ảnh | Tổng biển báo phát hiện: {total_signs} | Lưu tại: {OUTPUT_DIR}")

    def _refresh_image(self) -> None:
        if not self.current_result:
            return
        img_path_str = self.current_result.get(self.current_view_key.get())
        if not img_path_str or not Path(img_path_str).is_file():
            return
        cw = max(200, self.canvas.winfo_width())
        ch = max(200, self.canvas.winfo_height())
        try:
            with Image.open(img_path_str) as pil_img:
                img = pil_img.convert("RGB")
                img.thumbnail((cw - 16, ch - 16), Image.Resampling.LANCZOS)
                self._photo = ImageTk.PhotoImage(img)
            self.canvas.delete("all")
            self.canvas.create_image(cw // 2, ch // 2, image=self._photo, anchor=tk.CENTER)
        except Exception as exc:
            self.status_var.set(f"Không hiển thị được ảnh: {exc}")

    def _refresh_details(self, res: Dict[str, Any]) -> None:
        signs = res.get("detected_signs", [])
        self.summary_label.config(text=f"CHI TIẾT NHẬN DIỆN ({len(signs)} biển báo) — {res.get('image_name', '')}")

        lines: List[str] = []
        if not signs:
            lines.append("Không phát hiện biển báo nào đạt ngưỡng tin cậy hiện tại.")
        for s in signs:
            tag = " [LUẬT SỬA]" if s.get("rule_corrected") else ""
            shown_name = s.get("display_name") or s.get("class_name", "")
            lines.append(f"#{s.get('sign_id')} {shown_name} ({s.get('qcvn_sign_id', '')}){tag}")
            lines.append(f"  • Độ tin cậy YOLO : {s.get('confidence', 0.0) * 100:.1f}%")
            lines.append(f"  • Độ khớp mẫu     : {s.get('template_similarity', 0.0):.1f}%")
            lines.append(f"  • Nhóm quy chuẩn  : {s.get('qcvn_group', '')} ({s.get('qcvn_code', '')})")
            lines.append(f"  • Hình học        : {s.get('shape_check', '')}")
            lines.append(f"  • Động cơ luật    : {s.get('correction_reason', '')}")
            lines.append(f"  • Ý nghĩa         : {s.get('legal_meaning', '')}")
            lines.append("")

        self.detail_text.config(state=tk.NORMAL)
        self.detail_text.delete("1.0", tk.END)
        self.detail_text.insert(tk.END, "\n".join(lines))
        self.detail_text.config(state=tk.DISABLED)

    def _on_open_output(self) -> None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(OUTPUT_DIR))
        else:
            subprocess.Popen(["xdg-open", str(OUTPUT_DIR)])


def main() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    app = TrafficSignApp()
    app.mainloop()


if __name__ == "__main__":
    main()
