import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PaddleOCR.paddleocr import PPStructureV3

# =========================
# Stage 1: Crop & Detect for many images
# =========================
INPUT_DIR = Path("D:/Project/Image_to_text/table_input")
WORK_DIR = Path("D:/Project/Image_to_text/test_output_sgk/stage_data")
# INPUT_DIR = Path("D:/Project/Image_to_text/table_input")
# WORK_DIR = Path("D:/Project/Image_to_text/test_output")
LANG = "vi"
SAVE_PADDLE_RAW_MD = True
INCLUDE_UNASSIGNED = False
CROP_EXPAND_PX = 4


def crop_and_warp(img: np.ndarray, points: List[List[float]]) -> np.ndarray:
    pts = np.array(points, dtype=np.float32)
    h_img, w_img = img.shape[:2]

    # Nới biên crop theo 4 hướng (trên/dưới/trái/phải) thêm CROP_EXPAND_PX
    cx = float(np.mean(pts[:, 0]))
    cy = float(np.mean(pts[:, 1]))
    for i in range(len(pts)):
        pts[i, 0] += CROP_EXPAND_PX if pts[i, 0] >= cx else -CROP_EXPAND_PX
        pts[i, 1] += CROP_EXPAND_PX if pts[i, 1] >= cy else -CROP_EXPAND_PX

    # Clamp trong biên ảnh để tránh out-of-bound
    pts[:, 0] = np.clip(pts[:, 0], 0, max(w_img - 1, 0))
    pts[:, 1] = np.clip(pts[:, 1], 0, max(h_img - 1, 0))

    width = int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3])))
    height = int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2])))
    width = max(width, 1)
    height = max(height, 1)
    dst_pts = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    matrix = cv2.getPerspectiveTransform(pts, dst_pts)
    return cv2.warpPerspective(img, matrix, (width, height))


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

    print("  [1/5] Chạy PP-StructureV3...")
    output = pipeline.predict(input=str(image_path))
    for res in output:
        res.save_to_json(save_path=str(image_work_dir))
        if SAVE_PADDLE_RAW_MD:
            res.save_to_markdown(save_path=str(image_work_dir))

    pp_json_path = image_work_dir / f"{image_stem}_res.json"
    if not pp_json_path.exists():
        raise FileNotFoundError(f"Không tìm thấy JSON từ PP-Structure: {pp_json_path}")

    print("  [2/5] Đọc JSON và map line -> region...")
    with open(pp_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    regions = data.get("parsing_res_list", [])
    dt_polys = data.get("overall_ocr_res", {}).get("dt_polys", [])
    region_lines, unassigned_lines = build_region_line_map(regions, dt_polys)

    print("  [3/5] Cắt line thành ảnh và tạo manifest...")
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise ValueError(f"Không thể đọc ảnh: {image_path}")

    sorted_regions = sorted(regions, key=lambda x: x.get("block_order") or 9999)
    manifest: Dict[str, Any] = {
        "source_image": str(image_path),
        "pp_json": str(pp_json_path),
        "regions": [],
        "unassigned": [],
    }

    total_lines = 0

    for region in sorted_regions:
        block_id = region["block_id"]
        block_order = region.get("block_order")
        block_label = region.get("block_label", "unknown")

        region_obj: Dict[str, Any] = {
            "block_id": block_id,
            "block_order": block_order,
            "block_label": block_label,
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
                    "is_formula": "formula" in (block_label or "").lower() or "equation" in (block_label or "").lower(),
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
                    "is_formula": False,
                }
            )
            total_lines += 1

    print("  [4/5] Lưu manifest...")
    manifest_path = image_work_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("  [5/5] Hoàn tất")
    print(f"    Manifest: {manifest_path}")
    print(f"    PP JSON: {pp_json_path}")
    print(f"    Cropped lines: {cropped_lines_dir}")

    return {
        "status": "success",
        "image_name": image_stem,
        "output_dir": str(image_work_dir),
        "regions_count": len(regions),
        "lines_count": total_lines,
        "pp_json": str(pp_json_path),
        "manifest": str(manifest_path),
    }


def main() -> None:
    print("=" * 72)
    print("STAGE 1: Crop & Detect (batch multi-image)")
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
        lang=LANG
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
            print(f"  • {result['image_name']}: {result['regions_count']} regions, {result['lines_count']} crops")
            print(f"    → {result['output_dir']}")

    print("\n✓ Hoàn tất detect/crop batch. File này chỉ làm stage 1; stage 2 sẽ recognize bằng VietOCR.")


if __name__ == "__main__":
    main()
