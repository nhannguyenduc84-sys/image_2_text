"""
Stage 2: Recognize & Merge (batch)

Mô phỏng đúng logic trong pipeline_stage1_vietocr:
- Đọc manifest per-image từ stage1
- Chạy VietOCR cho từng line crop không phải công thức
- Lưu text_results.json cho từng folder *_crop
- Merge vào parsing_res_list[*].block_content của JSON gốc
"""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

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
CROP_BASE_DIR = Path("D:/Project/Image_to_text/output_sgk/stage_data")
DEVICE = "cuda:0"


def init_vietocr(device: str) -> Predictor:
    config = Cfg.load_config_from_name("vgg_transformer")
    config["device"] = device
    return Predictor(config)


def should_replace_block_content(block_label: str) -> bool:
    _ = block_label
    return True


def merge_text_with_original_formulas(viet_text: str, original_content: str) -> str:
    pattern = r"(\$\$.*?\$\$|\$[^$]+\$)"
    formulas = [m.strip() for m in re.findall(pattern, original_content or "", flags=re.DOTALL) if m.strip()]

    clean_viet = (viet_text or "").strip()
    if not formulas:
        return clean_viet if clean_viet else (original_content or "")

    if not clean_viet:
        clean_viet = re.sub(pattern, " ", original_content or "", flags=re.DOTALL)
        clean_viet = " ".join(clean_viet.split())

    return f"{clean_viet} {' '.join(formulas)}".strip()


def parse_line_id_from_crop_name(crop_path: Path) -> str:
    stem = crop_path.stem
    parts = stem.split("_")
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return stem


def resolve_pp_json_path(crop_dir: Path, manifest: Dict[str, Any]) -> Path:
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


def recognize_crop_folder(crop_dir: Path, predictor: Predictor) -> Dict[str, Any]:
    image_stem = crop_dir.name.replace("_crop", "")
    manifest_path = crop_dir / "manifest.json"
    text_results_path = crop_dir / "text_results.json"
    output_json_path = crop_dir.parent / f"{image_stem}_vietocr_res.json"

    if not manifest_path.exists():
        return {"status": "error", "image_name": image_stem, "error": "Missing manifest.json"}

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    pp_json_path = resolve_pp_json_path(crop_dir, manifest)
    with open(pp_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    text_results: Dict[str, str] = {}

    for region_obj in manifest.get("regions", []):
        block_label = region_obj.get("block_label", "")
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

    block_text_by_id: Dict[int, str] = {}
    for region_obj in manifest.get("regions", []):
        block_id = region_obj.get("block_id")
        block_label = region_obj.get("block_label", "")
        if block_id is None or not should_replace_block_content(block_label):
            continue

        texts_in_block: List[str] = []
        for line_obj in region_obj.get("lines", []):
            line_id = line_obj.get("line_id")
            if not line_id:
                continue
            t = (text_results.get(line_id) or "").strip()
            if t:
                texts_in_block.append(t)

        block_text_by_id[int(block_id)] = " ".join(texts_in_block).strip()

    vietocr_data = json.loads(json.dumps(data, ensure_ascii=False))
    changed_blocks = 0
    for block in vietocr_data.get("parsing_res_list", []):
        if not should_replace_block_content(block.get("block_label", "")):
            continue

        block_id = block.get("block_id")
        if block_id is None:
            continue

        original_content = block.get("block_content", "")
        viet_text = block_text_by_id.get(int(block_id), "")
        new_content = merge_text_with_original_formulas(viet_text, original_content)
        if new_content != original_content:
            changed_blocks += 1
        block["block_content"] = new_content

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
    }


def main() -> None:
    print("=" * 70)
    print("STAGE 2: Recognize & Merge (batch)")
    print("=" * 70)

    if not CROP_BASE_DIR.exists():
        raise FileNotFoundError(f"Crop base dir not found: {CROP_BASE_DIR}")

    crop_folders = sorted([p for p in CROP_BASE_DIR.iterdir() if p.is_dir() and p.name.endswith("_crop")])
    if not crop_folders:
        raise FileNotFoundError(f"No *_crop folders found in: {CROP_BASE_DIR}")

    print(f"Found {len(crop_folders)} crop folder(s)")
    print(f"Device: {DEVICE}")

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
                print(f"  ✓ changed blocks: {result['changed_blocks']}")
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
    for r in results:
        if r.get("status") == "success":
            total_lines += int(r.get("lines_recognized", 0))
            total_changed_blocks += int(r.get("changed_blocks", 0))
            print(f"  • {r['image_name']}: lines={r['lines_recognized']}, changed_blocks={r['changed_blocks']}")

    print(f"Total lines recognized: {total_lines}")
    print(f"Total changed blocks: {total_changed_blocks}")
    print("\n✓ Stage 2 complete")


if __name__ == "__main__":
    main()
