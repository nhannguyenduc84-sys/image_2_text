"""
Stage 2 V2: Recognize & Merge + Formula Preservation + Table Structure

Sự khác biệt từ Stage 2 bản gốc:
- Các formula sẽ GIỮ NGUYÊN từ Paddle, không chạy VietOCR
- Table cells SẼ được VietOCR recognize và merge result
- Table structure (rows, cols, cells mapping) sẽ được lưu vào JSON cuối
"""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
from PIL import Image

try:
    sys.path.insert(0, str(Path(__file__).parent / "vietocr"))
    from vietocr.tool.config import Cfg
    from vietocr.tool.predictor import Predictor
except ImportError as e:
    print(f"ERROR: Could not import VietOCR: {e}")
    print("Make sure vietocr is in the workspace or installed properly")
    sys.exit(1)


# =========================
# Config
# =========================
CROP_BASE_DIR = Path("D:/Project/Image_to_text/test_output")
DEVICE = "cuda:0"


def init_vietocr(device: str) -> Predictor:
    config = Cfg.load_config_from_name("vgg_transformer")
    config["device"] = device
    return Predictor(config)


def is_formula(text: str) -> bool:
    """Kiểm tra xem text có phải formula không"""
    if not text:
        return False
    return ("$" in text) or ("formula" in text.lower()) or ("equation" in text.lower())


def extract_formulas(text: str) -> List[str]:
    """Trích xuất tất cả formulas từ text"""
    pattern = r"(\$\$.*?\$\$|\$[^$]+\$)"
    return [m.strip() for m in re.findall(pattern, text or "", flags=re.DOTALL) if m.strip()]


def _is_number_token(token: str) -> bool:
    t = token.strip().replace(",", ".")
    if not t:
        return False
    try:
        float(t)
        return True
    except ValueError:
        return False


def _parse_value_token(token: str) -> Any:
    t = token.strip()
    if not _is_number_token(t):
        return t

    n = float(t.replace(",", "."))
    if n.is_integer():
        return int(n)
    return n


def parse_table_block_content_to_list(content: str) -> Optional[List[Dict[str, Any]]]:
    """
    Parse table block_content dạng phẳng, ví dụ:
    "t(giờ) 0 4 8 12 16 20 T(C) 24 25 27 30 28 27"

    Thành:
    [
      {"t(giờ)": 0, "T(C)": 24},
      ...
    ]
    """
    if not content or not isinstance(content, str):
        return None

    tokens = content.split()
    if len(tokens) < 4:
        return None

    # Label token: có ký tự chữ (hoặc chứa ngoặc), không phải số thuần.
    label_indices: List[int] = []
    for i, tok in enumerate(tokens):
        has_alpha_or_bracket = any(ch.isalpha() for ch in tok) or ("(" in tok or ")" in tok)
        if has_alpha_or_bracket and not _is_number_token(tok):
            label_indices.append(i)

    # Cần tối thiểu 2 nhãn để ghép dạng list[dict] theo cột.
    if len(label_indices) < 2:
        return None

    row_labels: List[str] = []
    row_values: List[List[Any]] = []

    for idx, start in enumerate(label_indices):
        end = label_indices[idx + 1] if idx + 1 < len(label_indices) else len(tokens)
        label = tokens[start]
        values = [_parse_value_token(x) for x in tokens[start + 1 : end]]
        if not values:
            continue
        row_labels.append(label)
        row_values.append(values)

    if len(row_labels) < 2:
        return None

    col_count = min(len(v) for v in row_values)
    if col_count <= 0:
        return None

    result: List[Dict[str, Any]] = []
    for c in range(col_count):
        row_obj: Dict[str, Any] = {}
        for r, label in enumerate(row_labels):
            row_obj[label] = row_values[r][c]
        result.append(row_obj)

    return result


def parse_html_table_block_content_to_list(content: str) -> Optional[List[Dict[str, Any]]]:
    """
    Parse block_content dạng HTML table, ví dụ:
    <table>
      <tr><td>t(giờ)</td><td>0</td>...</tr>
      <tr><td>T(C)</td><td>24</td>...</tr>
    </table>

    =>
    [
      {"t(giờ)": 0, "T(C)": 24},
      ...
    ]
    """
    if not content or not isinstance(content, str):
        return None

    if "<table" not in content.lower():
        return None

    rows_html = re.findall(r"<tr[^>]*>(.*?)</tr>", content, flags=re.IGNORECASE | re.DOTALL)
    if not rows_html:
        return None

    row_labels: List[str] = []
    row_values: List[List[Any]] = []

    for row_html in rows_html:
        cell_texts = re.findall(
            r"<(?:td|th)[^>]*>(.*?)</(?:td|th)>",
            row_html,
            flags=re.IGNORECASE | re.DOTALL,
        )
        # Remove HTML tags and normalize whitespace in each cell
        cleaned_cells = [
            re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip() for c in cell_texts
        ]
        cleaned_cells = [c for c in cleaned_cells if c != ""]

        if len(cleaned_cells) < 2:
            continue

        row_labels.append(cleaned_cells[0])
        row_values.append([_parse_value_token(x) for x in cleaned_cells[1:]])

    if len(row_labels) < 2:
        return None

    col_count = min(len(v) for v in row_values)
    if col_count <= 0:
        return None

    result: List[Dict[str, Any]] = []
    for c in range(col_count):
        obj: Dict[str, Any] = {}
        for r, label in enumerate(row_labels):
            obj[label] = row_values[r][c]
        result.append(obj)

    return result


def parse_html_table_shape(content: str) -> Optional[Tuple[int, int]]:
    """Lấy (rows, cols) từ HTML table để dùng làm layout khi ghép text VietOCR."""
    if not content or not isinstance(content, str):
        return None
    if "<table" not in content.lower():
        return None

    rows_html = re.findall(r"<tr[^>]*>(.*?)</tr>", content, flags=re.IGNORECASE | re.DOTALL)
    if not rows_html:
        return None

    row_count = 0
    col_count = 0
    for row_html in rows_html:
        cells = re.findall(
            r"<(?:td|th)[^>]*>.*?</(?:td|th)>",
            row_html,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if cells:
            row_count += 1
            col_count = max(col_count, len(cells))

    if row_count <= 0 or col_count <= 0:
        return None
    return row_count, col_count


def parse_html_table_to_matrix(content: str) -> Optional[List[List[str]]]:
    """Parse HTML table thành ma trận string theo row-major."""
    if not content or not isinstance(content, str):
        return None
    if "<table" not in content.lower():
        return None

    rows_html = re.findall(r"<tr[^>]*>(.*?)</tr>", content, flags=re.IGNORECASE | re.DOTALL)
    if not rows_html:
        return None

    matrix: List[List[str]] = []
    for row_html in rows_html:
        cell_texts = re.findall(
            r"<(?:td|th)[^>]*>(.*?)</(?:td|th)>",
            row_html,
            flags=re.IGNORECASE | re.DOTALL,
        )
        cleaned_cells = [
            re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip() for c in cell_texts
        ]
        if cleaned_cells and any(cell.strip() for cell in cleaned_cells):
            matrix.append(cleaned_cells)

    return matrix or None


def normalize_ocr_text(text: Any) -> str:
    """Chuẩn hóa text OCR: gộp multi-line thành một dòng."""
    if text is None:
        return ""
    s = str(text).replace("\r", " ").replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _bbox_center(bbox: List[float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox[:4]
    return ((float(x1) + float(x2)) / 2.0, (float(y1) + float(y2)) / 2.0)


def _bbox_contains_point(bbox: List[float], point: Tuple[float, float]) -> bool:
    x1, y1, x2, y2 = bbox[:4]
    px, py = point
    return float(x1) <= px <= float(x2) and float(y1) <= py <= float(y2)


def _bbox_area(bbox: List[float]) -> float:
    x1, y1, x2, y2 = bbox[:4]
    return max(0.0, float(x2) - float(x1)) * max(0.0, float(y2) - float(y1))


def _bbox_iou(a: List[float], b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in b[:4]]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = _bbox_area(a) + _bbox_area(b) - inter
    return inter / union if union > 0 else 0.0


def assign_table_texts_to_cell_boxes(
    cell_boxes: List[List[float]],
    line_boxes: List[List[float]],
    line_texts: List[str],
) -> List[str]:
    """
    Map các line OCR vào từng cell box bằng tọa độ.

    - Mỗi line được gán vào cell chứa tâm của nó.
    - Nếu một cell có nhiều line, ghép theo thứ tự từ trên xuống dưới.
    - Nếu line không nằm hẳn trong cell nào, chọn cell có IoU lớn nhất.
    """
    if not cell_boxes:
        return []

    normalized_lines: List[Tuple[List[float], str]] = []
    for idx, bbox in enumerate(line_boxes or []):
        text = normalize_ocr_text(line_texts[idx] if idx < len(line_texts) else "")
        if not text:
            continue
        normalized_lines.append((bbox, text))

    cell_lines: List[List[Tuple[float, float, str]]] = [[] for _ in cell_boxes]

    for line_bbox, text in normalized_lines:
        center = _bbox_center(line_bbox)
        target_idx = -1
        for idx, cell_bbox in enumerate(cell_boxes):
            if _bbox_contains_point(cell_bbox, center):
                target_idx = idx
                break

        if target_idx < 0:
            best_iou = 0.0
            best_idx = -1
            for idx, cell_bbox in enumerate(cell_boxes):
                iou = _bbox_iou(cell_bbox, line_bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            target_idx = best_idx

        if target_idx >= 0:
            cell_lines[target_idx].append((float(line_bbox[1]), float(line_bbox[0]), text))

    merged_cells: List[str] = []
    for idx, items in enumerate(cell_lines):
        if not items:
            merged_cells.append("")
            continue
        items.sort(key=lambda x: (x[0], x[1]))
        merged_text = normalize_ocr_text(" ".join(t for _, _, t in items))
        merged_cells.append(merged_text)

    return merged_cells


def crop_rect_from_image(img_bgr: Any, bbox: List[float], pad: int = 1) -> Any:
    """Crop ảnh theo bbox [x1, y1, x2, y2]."""
    if img_bgr is None or bbox is None or len(bbox) < 4:
        return None
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = bbox[:4]
    x1 = max(int(round(x1)) - pad, 0)
    y1 = max(int(round(y1)) - pad, 0)
    x2 = min(int(round(x2)) + pad, w)
    y2 = min(int(round(y2)) + pad, h)
    if x2 <= x1 or y2 <= y1:
        return None
    return img_bgr[y1:y2, x1:x2]


def flatten_matrix(matrix: List[List[Any]]) -> List[Any]:
    return [cell for row in matrix for cell in row]


def table_matrix_to_listdict(matrix: List[List[Any]]) -> Optional[List[Dict[str, Any]]]:
    """
    Transpose table matrix thành list[dict]:
    - cột đầu mỗi hàng -> key
    - hàng đầu có ô trống -> key "null"
    - ô trống -> null
    """
    if not matrix or len(matrix) < 2:
        return None

    max_cols = max(len(row) for row in matrix)
    if max_cols < 2:
        return None

    norm_rows: List[List[Any]] = [row + [None] * (max_cols - len(row)) for row in matrix]
    row_labels: List[str] = []
    for row in norm_rows:
        label = normalize_ocr_text(row[0]) if len(row) > 0 else ""
        row_labels.append(label if label else "null")

    result: List[Dict[str, Any]] = []
    for col_idx in range(1, max_cols):
        obj: Dict[str, Any] = {}
        for row_idx, row in enumerate(norm_rows):
            key = row_labels[row_idx]
            raw_val = row[col_idx] if col_idx < len(row) else None
            val_text = normalize_ocr_text(raw_val)
            obj[key] = _parse_value_token(val_text) if val_text else None

        if obj:
            result.append(obj)

    return result if result else None


def recognize_table_matrix_from_table_res(
    img_bgr: Any,
    table_res: Dict[str, Any],
    predictor: Predictor,
    table_line_texts: Optional[List[str]] = None,
) -> Optional[List[List[str]]]:
    """
    Nhận dạng table từ table_res_list bằng cách ghép line OCR vào cell_box_list.

    Ưu tiên text VietOCR đã OCR ở stage trước (table_line_texts). Nếu không có,
    mới fallback sang crop cell + VietOCR. Formula-like cells vẫn ưu tiên Paddle.
    """
    if not table_res:
        return None

    cell_boxes = table_res.get("cell_box_list", []) or []
    if not cell_boxes:
        return None

    paddle_matrix = parse_html_table_to_matrix(table_res.get("pred_html", "") or "")
    paddle_flat = flatten_matrix(paddle_matrix) if paddle_matrix else []

    final_texts: List[str] = []

    # 1) Preferred path: use OCR lines + line boxes to reconstruct cells.
    line_boxes = (table_res.get("table_ocr_pred", {}) or {}).get("rec_boxes", []) or []
    if table_line_texts and line_boxes:
        final_texts = assign_table_texts_to_cell_boxes(cell_boxes, line_boxes, table_line_texts)

    # 2) Fallback: crop each cell and run VietOCR directly.
    if not final_texts:
        for idx, bbox in enumerate(cell_boxes):
            crop = crop_rect_from_image(img_bgr, bbox, pad=2)
            viet_text = ""
            if crop is not None:
                try:
                    pil_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    viet_text = normalize_ocr_text(predictor.predict(pil_img) or "")
                except Exception:
                    viet_text = ""

            paddle_text = normalize_ocr_text(paddle_flat[idx]) if idx < len(paddle_flat) else ""
            if is_formula_like_cell(paddle_text):
                final_texts.append(paddle_text)
            else:
                final_texts.append(viet_text or paddle_text)

    # Formula cells: still keep Paddle when the Paddle cell itself looks like formula.
    for idx, paddle_text in enumerate(paddle_flat[: len(final_texts)]):
        if is_formula_like_cell(paddle_text):
            final_texts[idx] = paddle_text

    # Nếu HTML/Paddle cho biết số cột, ưu tiên reshape theo row-major.
    if paddle_matrix:
        rows = len(paddle_matrix)
        cols = max(len(r) for r in paddle_matrix) if paddle_matrix else 0
        if rows > 0 and cols > 0:
            values = final_texts[:]
            total = rows * cols
            if len(values) < total:
                values += [""] * (total - len(values))
            elif len(values) > total:
                values = values[:total]

            matrix: List[List[str]] = []
            for r in range(rows):
                row_vals = values[r * cols : (r + 1) * cols]
                if len(row_vals) < cols:
                    row_vals += [""] * (cols - len(row_vals))
                matrix.append(row_vals)
            return matrix

    # Fallback: 1 row
    return [final_texts]


def is_formula_like_cell(text: str) -> bool:
    """Heuristic để nhận diện ô formula theo text Paddle."""
    if not text:
        return False
    t = text.strip()
    if not t:
        return False
    if "$" in t or "formula" in t.lower() or "equation" in t.lower():
        return True
    formula_markers = ["=", "^", "∫", "Σ", "π", "√", "×", "/", "_", "^{", "_{"]
    if any(m in t for m in formula_markers):
        return True
    # Chuỗi ngắn có ký hiệu toán học, không phải câu văn
    if len(t.split()) <= 4 and any(ch in t for ch in "+-*/=^()[]{}"):
        return True
    return False


def table_rows_from_mixed_sources(
    html_content: str,
    viet_lines: List[str],
) -> Optional[List[Dict[str, Any]]]:
    """
    Ghép table cell-by-cell:
    - Formula cells: giữ Paddle (HTML nguyên gốc)
    - Text cells: dùng VietOCR

    Output ưu tiên dạng rows dict:
    - Nếu có header row + row labels: [{label: ..., col1: ..., col2: ...}, ...]
    - Nếu không: fallback về list[dict] theo header row.
    """
    matrix = parse_html_table_to_matrix(html_content)
    if not matrix:
        return None

    # Tạo ma trận mixed với cùng shape, theo thứ tự row-major.
    flat_viet = [x.strip() for x in viet_lines if isinstance(x, str) and x.strip()]
    viet_idx = 0
    mixed: List[List[str]] = []

    for r, row in enumerate(matrix):
        mixed_row: List[str] = []
        for c, original_cell in enumerate(row):
            viet_cell = flat_viet[viet_idx] if viet_idx < len(flat_viet) else ""
            viet_idx += 1

            chosen = original_cell if is_formula_like_cell(original_cell) else (viet_cell or original_cell)
            mixed_row.append(chosen)
        mixed.append(mixed_row)

    if len(mixed) < 2 or len(mixed[0]) < 2:
        return None

    # General case: transpose by columns.
    # - First column of each row becomes the label/key.
    # - Each remaining column becomes one dict in the output list.
    # Example:
    #   [ ["x", -2, -1, 0], ["$y=f(x)=3x$", -6, -3, 3] ]
    # becomes:
    #   [ {"x": -2, "$y=f(x)=3x$": -6}, {"x": -1, "$y=f(x)=3x$": -3}, ... ]
    max_cols = max(len(row) for row in mixed)
    if max_cols < 2:
        return None

    normalized_rows: List[List[str]] = [row + [""] * (max_cols - len(row)) for row in mixed]
    row_labels: List[str] = []
    for row in normalized_rows:
        label = (row[0] or "").strip()
        row_labels.append(label if label else "null")

    result: List[Dict[str, Any]] = []
    for col_idx in range(1, max_cols):
        obj: Dict[str, Any] = {}
        for row_idx, row in enumerate(normalized_rows):
            label = row_labels[row_idx]
            value = (row[col_idx] or "").strip()
            obj[label] = _parse_value_token(value) if value else None

        if obj:
            result.append(obj)

    return result if result else None


def table_listdict_from_vietocr_lines(
    viet_lines: List[str],
    html_content: Optional[str] = None,
) -> Optional[List[Dict[str, Any]]]:
    """
    Dựng list[dict] cho block table từ text VietOCR (ưu tiên),
    theo nguyên tắc: cột đầu là nhãn, các cột sau là giá trị.
    """
    if not viet_lines:
        return None

    cleaned = [x.strip() for x in viet_lines]
    if not any(cleaned):
        return None

    shape = parse_html_table_shape(html_content or "") if html_content else None

    # Nếu có shape từ HTML thì dùng để reshape line text theo row-major.
    grid: List[List[str]] = []
    if shape is not None:
        rows, cols = shape
        total = rows * cols
        values = cleaned[:]

        # Trường hợp thường gặp: ô đầu (0,0) rỗng => OCR không trả về => thiếu 1 phần tử.
        if len(values) == total - 1 and cols > 0:
            values = [""] + values
        elif len(values) < total:
            values = values + [""] * (total - len(values))
        elif len(values) > total:
            values = values[:total]

        for r in range(rows):
            grid.append(values[r * cols : (r + 1) * cols])
    else:
        # Fallback không có shape: thử parser phẳng.
        flat = parse_table_block_content_to_list(" ".join([x for x in cleaned if x]))
        return flat

    if not grid or len(grid) < 2 or len(grid[0]) < 2:
        return None

    row_labels = [row[0].strip() for row in grid]
    col_count = len(grid[0])

    result: List[Dict[str, Any]] = []
    for c in range(1, col_count):
        obj: Dict[str, Any] = {}
        for r, label in enumerate(row_labels):
            if not label:
                continue
            obj[label] = _parse_value_token(grid[r][c])
        if obj:
            result.append(obj)

    return result if result else None


def merge_recognition_with_formula_preservation(
    viet_text: str, 
    original_content: str,
    is_formula_block: bool,
) -> str:
    """
    Merge VietOCR recognition kết hợp giữ nguyên formula
    
    - Nếu là formula block: trả về original content không thay đổi
    - Nếu không: merge VietOCR text với formulas từ original content
      (bao gồm table cells - tables sẽ được VietOCR và merge formulas)
    """
    if is_formula_block:
        # Giữ nguyên formula
        return original_content
    
    # Nếu không phải formula, extract và merge
    formulas = extract_formulas(original_content)
    clean_viet = (viet_text or "").strip()
    
    if not formulas:
        return clean_viet if clean_viet else (original_content or "")
    
    if not clean_viet:
        # Nếu không có text nhưng có formula, giữ lại formula
        return original_content
    
    # Merge text với formulas
    return f"{clean_viet} {' '.join(formulas)}".strip()


def resolve_pp_json_path(crop_dir: Path, manifest: Dict[str, Any]) -> Path:
    """Resolve đường dẫn đến file JSON gốc từ PP-Structure"""
    pp_from_manifest = manifest.get("pp_json")
    if pp_from_manifest:
        p = Path(pp_from_manifest)
        if p.exists():
            return p

    image_stem = crop_dir.name.replace("_crop", "")
    candidates = [
        crop_dir / f"{image_stem}_res.json",
        crop_dir.parent / f"{image_stem}_res.json",
    ]
    for cand in candidates:
        if cand.exists():
            return cand

    raise FileNotFoundError(f"Không tìm thấy JSON gốc cho {crop_dir.name}")


def load_table_metadata(crop_dir: Path) -> Dict[int, Dict[str, Any]]:
    """Load table metadata từ stage1_v2"""
    tables_metadata_path = crop_dir / "tables_metadata.json"
    if not tables_metadata_path.exists():
        return {}
    
    with open(tables_metadata_path, "r", encoding="utf-8") as f:
        tables_list = json.load(f)
    
    # Convert list to dict indexed by table_id
    return {t.get("table_id"): t for t in tables_list if t.get("table_id") is not None}


def recognize_crop_folder(crop_dir: Path, predictor: Predictor) -> Dict[str, Any]:
    """
    Recognize crops trong folder:
    - Giữ nguyên formulas từ Paddle
    - VietOCR recognize: text blocks + table cells
    - Lưu table structure info vào output JSON
    """
    image_stem = crop_dir.name.replace("_crop", "")
    manifest_path = crop_dir / "manifest.json"
    text_results_path = crop_dir / "text_results.json"
    output_json_path = crop_dir.parent / f"{image_stem}_vietocr_res_v2.json"

    if not manifest_path.exists():
        return {"status": "error", "image_name": image_stem, "error": "Missing manifest.json"}

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    pp_json_path = resolve_pp_json_path(crop_dir, manifest)
    with open(pp_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    # Load table metadata
    table_metadata_by_id = load_table_metadata(crop_dir)
    source_image_path = Path(manifest.get("source_image") or "")
    img_bgr = cv2.imread(str(source_image_path)) if source_image_path else None

    text_results: Dict[str, str] = {}

    # ===== Recognize all lines (text, table cells; skip only formulas) =====
    for region_obj in manifest.get("regions", []):
        block_label = region_obj.get("block_label", "")
        is_formula = region_obj.get("is_formula", False)
        
        # Skip only formula blocks (formulas will be preserved)
        # Table cells WILL be recognized by VietOCR
        if is_formula:
            continue
        
        for line_obj in region_obj.get("lines", []):
            line_id = line_obj.get("line_id") or ""
            crop_path = line_obj.get("crop_path")
            if not line_id or not crop_path:
                continue

            crop_file = Path(crop_path)
            if not crop_file.exists():
                fallback = crop_dir / "cropped_lines" / f"{line_id}_{block_label}.jpg"
                crop_file = fallback
            
            if not crop_file.exists():
                text_results[line_id] = ""
                continue

            image = cv2.imread(str(crop_file))
            if image is None:
                text_results[line_id] = ""
                continue

            pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            try:
                text_results[line_id] = (predictor.predict(pil_img) or "").strip()
            except Exception:
                text_results[line_id] = ""

    with open(text_results_path, "w", encoding="utf-8") as f:
        json.dump(text_results, f, ensure_ascii=False, indent=2)

    # ===== Merge recognition vào JSON gốc =====
    block_text_by_id: Dict[int, str] = {}
    block_line_texts_by_id: Dict[int, List[str]] = {}
    block_line_ids_by_id: Dict[int, List[str]] = {}
    table_results = data.get("table_res_list", []) or []
    table_counter = 0
    
    for region_obj in manifest.get("regions", []):
        block_id = region_obj.get("block_id")
        block_label = region_obj.get("block_label", "")
        is_formula = region_obj.get("is_formula", False)
        
        if block_id is None:
            continue
        
        # Skip only formulas (will be preserved)
        # Tables WILL be merged with VietOCR recognition
        if is_formula:
            continue

        texts_in_block: List[str] = []
        raw_line_texts: List[str] = []
        raw_line_ids: List[str] = []
        for line_obj in region_obj.get("lines", []):
            line_id = line_obj.get("line_id")
            if not line_id:
                continue
            t = (text_results.get(line_id) or "").strip()
            raw_line_ids.append(line_id)
            raw_line_texts.append(t)
            if t:
                texts_in_block.append(t)

        block_line_texts_by_id[int(block_id)] = raw_line_texts
        block_line_ids_by_id[int(block_id)] = raw_line_ids
        block_text_by_id[int(block_id)] = " ".join(texts_in_block).strip()

    vietocr_data = json.loads(json.dumps(data, ensure_ascii=False))
    changed_blocks = 0
    
    for block in vietocr_data.get("parsing_res_list", []):
        block_id = block.get("block_id")
        block_label = block.get("block_label", "")
        
        if block_id is None:
            continue
        
        is_formula = "formula" in block_label.lower() or "equation" in block_label.lower()
        is_table = block_label.lower() == "table"
        
        original_content = block.get("block_content", "")
        
        if is_formula:
            # Giữ nguyên chỉ formula
            new_content = original_content
        elif is_table:
            table_res = table_results[table_counter] if table_counter < len(table_results) else None
            table_counter += 1

            table_line_texts: List[str] = []
            for line_id in block_line_ids_by_id.get(int(block_id), []):
                table_line_texts.append((text_results.get(line_id) or "").strip())

            matrix_from_cells = (
                recognize_table_matrix_from_table_res(img_bgr, table_res, predictor, table_line_texts)
                if table_res
                else None
            )
            if matrix_from_cells is not None:
                parsed_table = table_matrix_to_listdict(matrix_from_cells)
            else:
                viet_lines = block_line_texts_by_id.get(int(block_id), [])
                parsed_table = table_rows_from_mixed_sources(original_content, viet_lines)
                if parsed_table is None:
                    parsed_table = table_listdict_from_vietocr_lines(viet_lines, original_content)
                if parsed_table is None:
                    parsed_table = parse_html_table_block_content_to_list(original_content)
                if parsed_table is None:
                    parsed_table = parse_table_block_content_to_list(original_content)

            new_content = parsed_table if parsed_table is not None else original_content
        else:
            # Merge VietOCR recognition cho text, table cells, v.v.
            viet_text = block_text_by_id.get(int(block_id), "")
            new_content = merge_recognition_with_formula_preservation(
                viet_text, 
                original_content, 
                is_formula
            )
        
        if new_content != original_content:
            changed_blocks += 1
        
        block["block_content"] = new_content
    
    # ===== Add table structure info vào JSON =====
    if table_metadata_by_id:
        vietocr_data["tables"] = table_metadata_by_id

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(vietocr_data, f, ensure_ascii=False, indent=2)

    return {
        "status": "success",
        "image_name": image_stem,
        "crop_dir": str(crop_dir),
        "pp_json": str(pp_json_path),
        "text_results": str(text_results_path),
        "enhanced_json": str(output_json_path),
        "lines_recognized": len(text_results),
        "changed_blocks": changed_blocks,
        "tables_with_structure_info": len(table_metadata_by_id),
    }


def main() -> None:
    print("=" * 70)
    print("STAGE 2 V2: Recognize & Merge + Formula Preservation + Table Info")
    print("=" * 70)

    if not CROP_BASE_DIR.exists():
        raise FileNotFoundError(f"Crop base dir not found: {CROP_BASE_DIR}")

    crop_folders = sorted([p for p in CROP_BASE_DIR.iterdir() if p.is_dir() and p.name.endswith("_crop")])
    if not crop_folders:
        raise FileNotFoundError(f"No *_crop folders found in: {CROP_BASE_DIR}")

    print(f"Found {len(crop_folders)} crop folder(s)")
    print(f"Device: {DEVICE}")
    print("Note: Formulas will be PRESERVED from Paddle OCR")
    print("      Text & table cells will be recognized by VietOCR")
    print("      Table structure (rows/cols) will be saved in output JSON\n")

    print("[1/2] Initializing VietOCR...")
    predictor = init_vietocr(DEVICE)
    print("      ✓ VietOCR loaded")

    print(f"[2/2] Processing {len(crop_folders)} folder(s)...")
    results: List[Dict[str, Any]] = []
    for crop_dir in crop_folders:
        print(f"\n- {crop_dir.name}")
        try:
            result = recognize_crop_folder(crop_dir, predictor)
            results.append(result)
            if result.get("status") == "success":
                print(f"  ✓ text_results: {result['text_results']}")
                print(f"  ✓ vietocr json: {result['enhanced_json']}")
                print(f"  ✓ lines_recognized: {result['lines_recognized']}")
                print(f"  ✓ changed_blocks: {result['changed_blocks']}")
                print(f"  ✓ tables_with_structure: {result['tables_with_structure_info']}")
            else:
                print(f"  ✗ {result.get('error', 'unknown error')}")
        except Exception as exc:
            print(f"  ✗ ERROR: {exc}")
            results.append({"status": "error", "image_name": crop_dir.name.replace("_crop", ""), "error": str(exc)})

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    success_count = sum(1 for r in results if r.get("status") == "success")
    print(f"Success: {success_count}/{len(results)}")

    total_lines = 0
    total_changed_blocks = 0
    total_tables_with_structure = 0
    
    for r in results:
        if r.get("status") == "success":
            total_lines += int(r.get("lines_recognized", 0))
            total_changed_blocks += int(r.get("changed_blocks", 0))
            total_tables_with_structure += int(r.get("tables_with_structure_info", 0))
            print(f"  • {r['image_name']}: lines={r['lines_recognized']}, "
                  f"changed_blocks={r['changed_blocks']}, tables_info={r['tables_with_structure_info']}")

    print(f"\nTotal lines recognized: {total_lines}")
    print(f"Total changed blocks: {total_changed_blocks}")
    print(f"Total tables with structure info: {total_tables_with_structure}")
    print("\n✓ Stage 2 V2 complete")
    print("  - Formulas: PRESERVED from Paddle")
    print("  - Tables: Cells recognized by VietOCR + structure info saved")
    print("  - Text: Recognized by VietOCR")


if __name__ == "__main__":
    main()
