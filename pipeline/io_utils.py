from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import ImageFont


def safe_read_image(path: Path, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, flags)
    except Exception:
        return None


def safe_imwrite(path: Path, img: np.ndarray) -> bool:
    path = Path(path)
    ext = path.suffix or ".jpg"
    try:
        ok, encoded = cv2.imencode(ext, img)
        if not ok:
            return False
        encoded.tofile(str(path))
        return True
    except Exception:
        return False


_FONT_DIRS = [
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
    Path("/usr/share/fonts/truetype/dejavu"),
    Path("/System/Library/Fonts/Supplemental"),
]
_FONT_FILES = ["arialbd.ttf", "arial.ttf", "tahoma.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "Arial.ttf"]


@lru_cache(maxsize=32)
def get_vietnamese_font(size: int = 14):
    for d in _FONT_DIRS:
        for name in _FONT_FILES:
            p = d / name
            if p.is_file():
                try:
                    return ImageFont.truetype(str(p), size=size)
                except Exception:
                    continue
    return ImageFont.load_default()
