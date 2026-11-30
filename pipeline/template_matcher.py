"""Module So khớp và Đối chiếu Biển Mẫu Chuẩn QCVN 41:2019/BGTVT (Template Matching).

Nhiệm vụ:
- Quản lý kho 295 ảnh đồ họa chuẩn của Bộ GTVT tại datasets/bien_mau/.
- Ánh xạ trực tiếp từ 82 nhãn YOLO sang mã hiệu quy chuẩn tương ứng (P.xxx, W.xxx, R.xxx, I.xxx, DP.xxx).
- So khớp tương đồng hình ảnh (Template Similarity) giữa ảnh ROI thực tế và biển mẫu.
- Hỗ trợ dò tìm biển mẫu tốt nhất nếu AI nhận nhầm hoặc phân vân.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BIEN_MAU_DIR = PROJECT_ROOT / "datasets" / "bien_mau"

# Bảng tra cứu chuẩn xác 100% từ 82 class sang file ảnh trong datasets/bien_mau/
CLASS_TO_QCVN: Dict[str, str] = {
    "Cấm đi ngược chiều": "P.102",
    "Đi về bên phải": "R.301b",
    "Giới hạn tốc độ 40km/h": "P.127_40",
    "Cấm xe tải và buýt": "P.107",
    "Cấm xe tải": "P.106a",
    "Cảnh báo giới hạn chiều cao": "W.239a",
    "Cấm ô tô": "P.103a",
    "Cảnh báo nguy hiểm": "W.233",
    "Giảm tốc độ": "W.245a",
    "Nhiều chỗ ngoặc liên tiếp": "W.202a",
    "Cảnh báo chướng ngại vật phía trước": "W.246a",
    "Đường có camera giám sát": "I.413c",
    "Giới hạn tốc độ 60km/h": "P.127_60",
    "Cấm mô tô xe máy": "P.111a",
    "Biển phân làn": "R.411",
    "Biển Cấm Hạn chế chiều cao": "P.115",
    "Cấm còi": "P.128",
    "Cấm rẽ trái": "P.123a",
    "Cấm rẽ phải": "P.123b",
    "Cấm quay đầu": "P.124a",
    "Cấm quay đầu và rẽ trái": "P.124c",
    "Cấm quay đầu và rẽ phải": "P.124d",
    "Giao nhau với đèn giao thông": "W.209",
    "Cấm dừng, đỗ xe": "P.130",
    "Cấm đỗ xe": "P.131a",
    "Cấm đi thẳng và rẽ phải": "P.137",
    "Cấm rẽ trái và phải": "P.124e",
    "Cua gấp trái": "W.201a",
    "Cua gấp phải": "W.201b",
    "Giao nhau với đường không ưu tiên": "W.207a",
    "Giao nhau cùng cấp": "W.205a",
    "Cấm xe máy rẻ phải": "P.111b",
    "Giao nhau với đường ưu tiên": "W.208",
    "Đường dành cho người đi bộ": "R.305",
    "Đường hẹp bên trái": "W.203b",
    "Đường hẹp bên phải": "W.203c",
    "Đường hẹp hai bên": "W.203a",
    "Cấm xe hai và ba bánh": "P.111c",
    "Đoạn đường có gờ giảm tốc": "W.221b",
    "Giới hạn tốc độ 50km/h": "P.127_50",
    "Giới hạn tốc độ 70km/h": "P.127_70",
    "Giới hạn tốc độ 80km/h": "P.127_80",
    "Giao nhau với đường sắt có rào chắn": "W.210",
    "Cấm ô tô quay đầu": "P.124b",
    "Cấm xe buýt": "P.107b",
    "Cấm vượt": "P.125",
    "Cảnh báo Khu vực có trẻ em": "W.225",
    "Cảnh báo Người đi bộ cắt ngang": "W.224",
    "Hết tất cả các lệnh cấm": "DP.135",
    "Đi về bên trái": "R.302b",
    "Công trường đang thi công": "W.227",
    "Đường một chiều": "I.407a",
    "Rẽ trái": "R.301c",
    "Rẽ phải": "R.301d",
    "Đèn xanh": "W.209",
    "Đèn đỏ": "W.209",
    "Đi theo vòng xuyến": "R.303",
    "Giới hạn tốc độ 10km/h": "P.127_10",
    "Giới hạn tốc độ 100km/h": "P.127_100",
    "Giới hạn tốc độ 110km/h": "P.127_110",
    "Giới hạn tốc độ 120km/h": "P.127_120",
    "Giới hạn tốc độ 20km/h": "P.127_20",
    "Giới hạn tốc độ 30km/h": "P.127_30",
    "Giới hạn tốc độ 90km/h": "P.127_90",
    "Dừng lại": "R.122",
    "Nơi quay đầu xe": "I.409",
    "Cấm đỗ xe vào ngày lẽ": "P.131b",
    "Cấm đỗ xe vào ngày chẵn": "P.131c",
    "Chỗ đỗ xe": "I.408",
    "Bến xe buýt": "I.424a",
    "Bệnh Viện": "I.425",
    "Cấm ô tô quay đầu và rẽ trái": "P.124f",
    "Đoạn đường hay xảy ra tai nạn": "W.244",
    "Đường đôi": "W.234",
    "Cấm ô tô rẻ trái": "P.103b",
    "lên dốc nguy hiểm": "W.219",
    "Cầu hẹp": "W.217",
    "đường không bằng phẳng": "W.221a",
    "hết giới hạn tốc độ 50km/h": "DP.134",
    "Khu dân cư": "R.420",
    "Khu ít dân cư": "R.421",
    "Đường trơn": "W.222a",
    "Biển cảnh báo: Đi chậm (W.245a)": "W.245a",
}


QCVN_GROUPS: Dict[str, Dict[str, str]] = {
    "P": {
        "group_code": "Nhóm P",
        "group_name": "Biển Báo Cấm",
        "standard_shape": "Hình tròn, viền đỏ, nền trắng",
        "meaning": "Báo điều cấm hoặc hạn chế mà người tham gia giao thông không được vi phạm.",
    },
    "DP": {
        "group_code": "Nhóm DP",
        "group_name": "Biển Hết Lệnh Cấm",
        "standard_shape": "Hình tròn, nền trắng, vạch chéo đen",
        "meaning": "Báo hết đoạn đường áp dụng lệnh cấm hoặc hạn chế trước đó.",
    },
    "R": {
        "group_code": "Nhóm R",
        "group_name": "Biển Hiệu Lệnh",
        "standard_shape": "Hình tròn, nền xanh lam, hình vẽ trắng",
        "meaning": "Báo hiệu lệnh bắt buộc người tham gia giao thông phải chấp hành nghiêm chỉnh.",
    },
    "W": {
        "group_code": "Nhóm W",
        "group_name": "Biển Cảnh Báo Nguy Hiểm",
        "standard_shape": "Hình tam giác đều đỉnh hướng lên, viền đỏ, nền vàng",
        "meaning": "Báo trước tình huống nguy hiểm trên đoạn đường phía trước để chủ động phòng ngừa.",
    },
    "I": {
        "group_code": "Nhóm I",
        "group_name": "Biển Chỉ Dẫn",
        "standard_shape": "Hình chữ nhật hoặc hình vuông, nền xanh lam",
        "meaning": "Chỉ dẫn hướng đi hoặc các thông tin hữu ích trong quá trình tham gia giao thông.",
    },
}

UNKNOWN_GROUP: Dict[str, str] = {
    "group_code": "Nhóm Khác",
    "group_name": "Biển Báo Giao Thông",
    "standard_shape": "Tiêu chuẩn đường bộ",
    "meaning": "Không tra được mã hiệu QCVN 41 cho nhãn này.",
}


def group_from_code(qcvn_code: Optional[str]) -> Dict[str, str]:
    if not qcvn_code or "." not in qcvn_code:
        return dict(UNKNOWN_GROUP)
    prefix = qcvn_code.split(".", 1)[0].upper()
    return dict(QCVN_GROUPS.get(prefix, UNKNOWN_GROUP))


def classes_with_prefix(prefix: str) -> List[str]:
    p = prefix.upper() + "."
    return [name for name, code in CLASS_TO_QCVN.items() if code.upper().startswith(p)]

# Cache lưu trữ các ảnh biển mẫu đã nạp
_TEMPLATE_CACHE: Dict[str, np.ndarray] = {}


def get_template_path(qcvn_code: str) -> Optional[Path]:
    """Tìm đường dẫn file ảnh mẫu theo mã hiệu (ví dụ: 'P.102' -> 'P.102.png')."""
    clean_code = qcvn_code.strip()
    if clean_code.endswith(".png"):
        clean_code = clean_code[:-4]

    direct_file = BIEN_MAU_DIR / f"{clean_code}.png"
    if direct_file.is_file():
        return direct_file

    # Tìm case-insensitive
    for f in BIEN_MAU_DIR.glob("*.png"):
        if f.stem.lower() == clean_code.lower():
            return f

    return None


def load_template_image(qcvn_code: str, target_size: Tuple[int, int] = (128, 128)) -> Optional[np.ndarray]:
    """Nạp ảnh mẫu, chuyển nền trong suốt sang nền trắng và resize chuẩn."""
    cache_key = f"{qcvn_code}_{target_size[0]}x{target_size[1]}"
    if cache_key in _TEMPLATE_CACHE:
        return _TEMPLATE_CACHE[cache_key]

    path = get_template_path(qcvn_code)
    if path is None:
        return None

    try:
        # Đọc ảnh với kênh Alpha (RGBA)
        with open(path, "rb") as f:
            bytes_data = bytearray(f.read())
            arr = np.asarray(bytes_data, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)

        if img is None:
            return None

        # Nếu có kênh Alpha, hòa trộn vào nền trắng
        if len(img.shape) == 3 and img.shape[2] == 4:
            alpha = img[:, :, 3] / 255.0
            bgr = img[:, :, :3]
            white_bg = np.ones_like(bgr, dtype=np.uint8) * 255
            blended = (bgr * alpha[:, :, None] + white_bg * (1.0 - alpha[:, :, None])).astype(np.uint8)
        else:
            blended = img

        resized = cv2.resize(blended, target_size, interpolation=cv2.INTER_AREA)
        _TEMPLATE_CACHE[cache_key] = resized
        return resized
    except Exception:
        return None


def compute_similarity(roi_bgr: np.ndarray, template_bgr: np.ndarray) -> float:
    """Tính độ tương đồng thị giác giữa ảnh ROI thực tế và biển mẫu (0.0 đến 1.0)."""
    if roi_bgr is None or template_bgr is None:
        return 0.0

    try:
        h, w = template_bgr.shape[:2]
        roi_resized = cv2.resize(roi_bgr, (w, h), interpolation=cv2.INTER_AREA)

        # Chuyển sang ảnh xám
        gray_roi = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2GRAY)
        gray_tpl = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)

        # Chuẩn hóa histogram để cân bằng ánh sáng
        gray_roi = cv2.equalizeHist(gray_roi)
        gray_tpl = cv2.equalizeHist(gray_tpl)

        # So khớp đa góc (-45° đến +45°) để chống lệch khi biển bị nghiêng
        best_score = -1.0
        center = (w / 2.0, h / 2.0)
        for angle in (0, -15, 15, -30, 30, -45, 45):
            if angle == 0:
                tpl_rot = gray_tpl
            else:
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                tpl_rot = cv2.warpAffine(gray_tpl, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
            res = cv2.matchTemplate(gray_roi, tpl_rot, cv2.TM_CCOEFF_NORMED)
            score = float(res[0][0])
            if score > best_score:
                best_score = score

        # Đưa về khoảng 0.0 -> 1.0
        normalized_score = max(0.0, min(1.0, (best_score + 1.0) / 2.0))
        return normalized_score
    except Exception:
        return 0.0


def match_sign_template(
    class_name: str,
    roi_bgr: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Tìm biển mẫu chuẩn QCVN và tính độ tương đồng cho một biển báo được nhận diện.

    Returns:
        Dict chứa:
            - qcvn_code: Mã hiệu chuẩn (ví dụ: 'P.102')
            - template_path: Đường dẫn file mẫu (nếu có)
            - similarity: Độ tương đồng % (ví dụ: 88.5%)
            - template_img: Ảnh BGR của biển mẫu đã chuẩn hóa
    """
    class_name = class_name.strip()
    matched_code = CLASS_TO_QCVN.get(class_name)

    # Nếu không tìm thấy chính xác theo bảng, thử tìm theo từ khóa mã hiệu (ví dụ: 'W.245a' trong tên)
    if not matched_code:
        for word in class_name.replace("(", " ").replace(")", " ").split():
            if get_template_path(word) is not None:
                matched_code = word
                break

    if not matched_code:
        return {
            "qcvn_code": "QCVN 41",
            "template_path": None,
            "similarity": 0.0,
            "template_img": None,
        }

    template_file = get_template_path(matched_code)
    template_img = load_template_image(matched_code, target_size=(120, 120)) if template_file else None

    similarity = 0.0
    if roi_bgr is not None and template_img is not None:
        sim_val = compute_similarity(roi_bgr, template_img)
        similarity = round(sim_val * 100, 1)

    return {
        "qcvn_code": matched_code,
        "template_path": str(template_file) if template_file else None,
        "similarity": similarity,
        "template_img": template_img,
    }


def best_match_among(roi_bgr: np.ndarray, class_names: List[str]) -> Tuple[Optional[str], float]:
    best_name: Optional[str] = None
    best_sim = 0.0
    for name in class_names:
        res = match_sign_template(name, roi_bgr)
        if res["similarity"] > best_sim:
            best_name, best_sim = name, res["similarity"]
    return best_name, best_sim
