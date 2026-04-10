import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import cv2
import numpy as np
from PaddleOCR.paddleocr import PPStructureV3

# =========================
# Stage 1 V2: Crop & Detect + Table Analysis
# =========================
# Tương tự stage1 nhưng thêm xử lý table:
# - Detect table cells từ PP-StructureV3
# - Tính số hàng & số cột từ định vị cells
# - Lưu table metadata vào manifest
# =========================

INPUT_DIR = Path("D:/Project/Image_to_text/table_input")
WORK_DIR = Path("D:/Project/Image_to_text/test_output")

LANG = "vi"
SAVE_PADDLE_RAW_MD = True
INCLUDE_UNASSIGNED = False
CROP_EXPAND_PX = 4


def crop_and_warp(img: np.ndarray, points: List[List[float]]) -> np.ndarray:
    pts = np.array(points, dtype=np.float32)
    h_img, w_img = img.shape[:2]

    cx = float(np.mean(pts[:, 0]))
    cy = float(np.mean(pts[:, 1]))
    for i in range(len(pts)):
        pts[i, 0] += CROP_EXPAND_PX if pts[i, 0] >= cx else -CROP_EXPAND_PX
        pts[i, 1] += CROP_EXPAND_PX if pts[i, 1] >= cy else -CROP_EXPAND_PX

    pts[:, 0] = np.clip(pts[:, 0], 0, max(w_img - 1, 0))
    pts[:, 1] = np.clip(pts[:, 1], 0, max(h_img - 1, 0))

    width = int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3])))
    height = int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2])))
    width = max(width, 1)
    height = max(height, 1)
    dst_pts = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    matrix = cv2.getPerspectiveTransform(pts, dst_pts)
    return cv2.warpPerspective(img, matrix, (width, height))


def get_bbox_center_and_size(bbox: List[float]) -> Tuple[float, float, float, float]:
    """Lấy tâm (cx, cy) và kích thước (w, h) từ bbox [x_min, y_min, x_max, y_max]"""
    if len(bbox) >= 4:
        x_min, y_min, x_max, y_max = bbox[0], bbox[1], bbox[2], bbox[3]
        cx = (x_min + x_max) / 2.0
        cy = (y_min + y_max) / 2.0
        w = x_max - x_min
        h = y_max - y_min
        return cx, cy, w, h
    return 0, 0, 0, 0


def analyze_table_structure(
    table_region: Dict[str, Any], all_regions: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Phân tích cấu trúc bảng:
    - Tìm tất cả cells thuộc table này
    - Group cells thành hàng dựa trên y-coordinate
    - Tính số cột từ số cell trên mỗi hàng
    """
    table_id = table_region.get("block_id")
    table_bbox = table_region.get("block_bbox")
    
    if not table_bbox or len(table_bbox) < 4:
        return {
            "table_id": table_id,
            "rows": 0,
            "cols": 0,
            "cells": [],
            "error": "Invalid table_bbox",
        }

    # Collect all cells in this table
    cells_info: List[Dict[str, Any]] = []
    for region in all_regions:
        if region.get("block_id") == table_id:
            continue  # Skip the table region itself
        
        region_bbox = region.get("block_bbox")
        if not region_bbox or len(region_bbox) < 4:
            continue
        
        block_label = region.get("block_label", "")
        
        # Check if this region is inside the table
        cell_x_min, cell_y_min, cell_x_max, cell_y_max = region_bbox[0], region_bbox[1], region_bbox[2], region_bbox[3]
        table_x_min, table_y_min, table_x_max, table_y_max = table_bbox[0], table_bbox[1], table_bbox[2], table_bbox[3]
        
        # Check if cell overlaps with table
        if (cell_x_max > table_x_min and cell_x_min < table_x_max and
            cell_y_max > table_y_min and cell_y_min < table_y_max):
            
            cx, cy, w, h = get_bbox_center_and_size(region_bbox)
            cells_info.append({
                "block_id": region.get("block_id"),
                "block_label": block_label,
                "bbox": region_bbox,
                "center_x": cx,
                "center_y": cy,
                "width": w,
                "height": h,
            })
    
    if not cells_info:
        return {
            "table_id": table_id,
            "rows": 0,
            "cols": 0,
            "cells": [],
            "error": "No cells found",
        }
    
    # Sort cells by y-coordinate (row), then x-coordinate (column)
    cells_info.sort(key=lambda c: (c["center_y"], c["center_x"]))
    
    # Group cells into rows based on y-coordinate clustering
    rows: List[List[Dict[str, Any]]] = []
    row_y_threshold = max(10, np.mean([c["height"] for c in cells_info]) * 0.5)
    
    for cell in cells_info:
        if not rows:
            rows.append([cell])
        else:
            last_row = rows[-1]
            last_row_cy = np.mean([c["center_y"] for c in last_row])
            
            if abs(cell["center_y"] - last_row_cy) <= row_y_threshold:
                last_row.append(cell)
            else:
                rows.append([cell])
    
    # Sort each row by x-coordinate
    for row in rows:
        row.sort(key=lambda c: c["center_x"])
    
    num_rows = len(rows)
    num_cols = max(len(row) for row in rows) if rows else 0
    
    # Flatten cells back with row/col indices
    cells_with_indices: List[Dict[str, Any]] = []
    for row_idx, row in enumerate(rows):
        for col_idx, cell in enumerate(row):
            cells_with_indices.append({
                "block_id": cell["block_id"],
                "row": row_idx,
                "col": col_idx,
                "label": cell["block_label"],
            })
    
    return {
        "table_id": table_id,
        "rows": num_rows,
        "cols": num_cols,
        "cells": cells_with_indices,
    }


def sort_polys_reading_order(polys: List[List[List[float]]]) -> List[List[List[float]]]:
    if not polys:
        return []

    entries: List[Dict[str, Any]] = []
    for poly in polys:
        arr = np.array(poly, dtype=np.float32)
        cx = float(np.mean(arr[:, 0]))
        cy = float(np.mean(arr[:, 1]))
        h = float(max(np.linalg.norm(arr[0] - arr[3]), np.linalg.norm(arr[1] - arr[2])))
        entries.append({"poly": poly, "cx": cx, "cy": cy, "h": max(h, 1.0)})

    entries.sort(key=lambda e: e["cy"])

    rows: List[List[Dict[str, Any]]] = []
    for e in entries:
        if not rows:
            rows.append([e])
            continue

        last_row = rows[-1]
        row_cy = float(np.mean([x["cy"] for x in last_row]))
        row_h = float(np.mean([x["h"] for x in last_row]))
        same_row_thresh = max(8.0, 0.6 * row_h)

        if abs(e["cy"] - row_cy) <= same_row_thresh:
            last_row.append(e)
        else:
            rows.append([e])

    sorted_polys: List[List[List[float]]] = []
    for row in rows:
        row.sort(key=lambda e: e["cx"])
        sorted_polys.extend([e["poly"] for e in row])

    return sorted_polys


def build_region_line_map(
    regions: List[Dict[str, Any]], dt_polys: List[List[List[float]]]
) -> Tuple[Dict[int, List[List[List[float]]]], List[List[List[float]]]]:
    region_lines: Dict[int, List[List[List[float]]]] = {r["block_id"]: [] for r in regions}
    unassigned_lines: List[List[List[float]]] = []

    for poly in dt_polys:
        pts = np.array(poly, dtype=np.float32)
        cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))

        assigned = False
        for region in regions:
            xmin, ymin, xmax, ymax = region["block_bbox"]
            if xmin <= cx <= xmax and ymin <= cy <= ymax:
                region_lines[region["block_id"]].append(poly)
                assigned = True
                break

        if not assigned:
            unassigned_lines.append(poly)

    for block_id in region_lines:
        region_lines[block_id] = sort_polys_reading_order(region_lines[block_id])

    unassigned_lines = sort_polys_reading_order(unassigned_lines)
    return region_lines, unassigned_lines


def should_process_image(image_path: Path) -> bool:
    return image_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def process_image(image_path: Path, pipeline: PPStructureV3) -> Dict[str, Any]:
    print(f"\nProcessing: {image_path.name}")

    image_stem = image_path.stem
    image_work_dir = WORK_DIR / f"{image_stem}_crop"
    cropped_lines_dir = image_work_dir / "cropped_lines"
    image_work_dir.mkdir(parents=True, exist_ok=True)
    cropped_lines_dir.mkdir(parents=True, exist_ok=True)

    print("  [1/6] Chạy PP-StructureV3...")
    output = pipeline.predict(input=str(image_path))
    for res in output:
        res.save_to_json(save_path=str(image_work_dir))
        if SAVE_PADDLE_RAW_MD:
            res.save_to_markdown(save_path=str(image_work_dir))

    pp_json_path = image_work_dir / f"{image_stem}_res.json"
    if not pp_json_path.exists():
        raise FileNotFoundError(f"Không tìm thấy JSON từ PP-Structure: {pp_json_path}")

    print("  [2/6] Đọc JSON và phân tích table...")
    with open(pp_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    regions = data.get("parsing_res_list", [])
    dt_polys = data.get("overall_ocr_res", {}).get("dt_polys", [])
    
    # Analyze tables
    table_analyses: List[Dict[str, Any]] = []
    for region in regions:
        block_label = region.get("block_label", "").lower()
        if "table" in block_label:
            table_analysis = analyze_table_structure(region, regions)
            table_analyses.append(table_analysis)
            print(f"    → Table {region.get('block_id')}: {table_analysis['rows']}x{table_analysis['cols']}")
    
    region_lines, unassigned_lines = build_region_line_map(regions, dt_polys)

    print("  [3/6] Cắt line thành ảnh và tạo manifest...")
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise ValueError(f"Không thể đọc ảnh: {image_path}")

    sorted_regions = sorted(regions, key=lambda x: x.get("block_order") or 9999)
    manifest: Dict[str, Any] = {
        "source_image": str(image_path),
        "pp_json": str(pp_json_path),
        "regions": [],
        "tables": table_analyses,
        "unassigned": [],
    }

    total_lines = 0

    for region in sorted_regions:
        block_id = region["block_id"]
        block_order = region.get("block_order")
        block_label = region.get("block_label", "unknown")
        block_content = region.get("block_content", "")

        region_obj: Dict[str, Any] = {
            "block_id": block_id,
            "block_order": block_order,
            "block_label": block_label,
            "block_content": block_content,
            "is_formula": "formula" in block_label.lower() or "equation" in block_label.lower(),
            "is_table": "table" in block_label.lower(),
            "lines": [],
        }

        for idx, poly in enumerate(region_lines.get(block_id, [])):
            line_id = f"r{block_id}_l{idx:03d}"
            crop_name = f"{line_id}_{block_label}.jpg"
            crop_path = cropped_lines_dir / crop_name

            cropped = crop_and_warp(img_bgr, poly)
            cv2.imwrite(str(crop_path), cropped)

            region_obj["lines"].append(
                {
                    "line_id": line_id,
                    "crop_path": str(crop_path),
                }
            )
            total_lines += 1

        manifest["regions"].append(region_obj)

    if INCLUDE_UNASSIGNED and unassigned_lines:
        for idx, poly in enumerate(unassigned_lines):
            line_id = f"u_l{idx:03d}"
            crop_name = f"{line_id}_unassigned.jpg"
            crop_path = cropped_lines_dir / crop_name

            cropped = crop_and_warp(img_bgr, poly)
            cv2.imwrite(str(crop_path), cropped)

            manifest["unassigned"].append(
                {
                    "line_id": line_id,
                    "crop_path": str(crop_path),
                }
            )
            total_lines += 1

    print("  [4/6] Lưu manifest...")
    manifest_path = image_work_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("  [5/6] Lưu table analysis metadata...")
    tables_metadata_path = image_work_dir / "tables_metadata.json"
    with open(tables_metadata_path, "w", encoding="utf-8") as f:
        json.dump(table_analyses, f, ensure_ascii=False, indent=2)

    print("  [6/6] Hoàn tất")
    print(f"    Manifest: {manifest_path}")
    print(f"    PP JSON: {pp_json_path}")
    print(f"    Tables: {tables_metadata_path}")
    print(f"    Cropped lines: {cropped_lines_dir}")

    return {
        "status": "success",
        "image_name": image_stem,
        "output_dir": str(image_work_dir),
        "regions_count": len(regions),
        "tables_count": len(table_analyses),
        "lines_count": total_lines,
        "pp_json": str(pp_json_path),
        "manifest": str(manifest_path),
        "tables_metadata": str(tables_metadata_path),
    }


def main() -> None:
    print("=" * 72)
    print("STAGE 1 V2: Crop & Detect + Table Analysis")
    print("=" * 72)

    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục input: {INPUT_DIR}")

    image_files = sorted([p for p in INPUT_DIR.iterdir() if p.is_file() and should_process_image(p)])
    if not image_files:
        raise FileNotFoundError(f"Không có ảnh hợp lệ trong: {INPUT_DIR}")

    WORK_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Tìm thấy {len(image_files)} ảnh")
    print(f"Output base: {WORK_DIR}")
    print("[1/2] Khởi tạo PP-StructureV3...")
    pipeline = PPStructureV3(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        lang=LANG,
    )
    print("      ✓ PP-StructureV3 loaded")

    print(f"[2/2] Xử lý {len(image_files)} ảnh...")
    results: List[Dict[str, Any]] = []
    for image_path in image_files:
        try:
            results.append(process_image(image_path, pipeline))
        except Exception as exc:
            print(f"  ERROR: {image_path.name}: {exc}")
            results.append({"status": "error", "image_name": image_path.stem, "error": str(exc)})

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    ok_count = sum(1 for r in results if r.get("status") == "success")
    print(f"Successfully processed: {ok_count}/{len(results)} images")
    for result in results:
        if result.get("status") == "success":
            print(f"  • {result['image_name']}: {result['regions_count']} regions, {result['tables_count']} tables, {result['lines_count']} crops")
            print(f"    → {result['output_dir']}")

    print("\n✓ Hoàn tất detect/crop + table analysis. File này làm stage 1v2; stage 2v2 sẽ recognize bằng VietOCR.")


if __name__ == "__main__":
    main()
