import json
from pathlib import Path

import stage2

crop_dir = Path(r"D:\Project\Image_to_text\test_output\page_0042_crop")
with open(crop_dir / "page_0042_res.json", "r", encoding="utf-8") as f:
    data = json.load(f)
with open(crop_dir / "manifest.json", "r", encoding="utf-8") as f:
    manifest = json.load(f)
with open(crop_dir / "text_results.json", "r", encoding="utf-8") as f:
    text_results = json.load(f)

pp_block_bbox_by_id = {
    int(b["block_id"]): b.get("block_bbox", [])
    for b in data.get("parsing_res_list", [])
    if b.get("block_id") is not None and len(b.get("block_bbox", []) or []) >= 4
}

predictor = stage2.init_vietocr("cuda:0")
used = set()

for block_id in [7, 9]:
    block = next(r for r in manifest["regions"] if r["block_id"] == block_id)
    line_ids = [line["line_id"] for line in block["lines"]]
    line_texts = [text_results.get(line_id, "") for line_id in line_ids]
    selected_idx, table_res = stage2._select_table_res_for_block(
        pp_block_bbox_by_id.get(block_id, []),
        data["table_res_list"],
        used,
    )
    used.add(selected_idx)
    print("BLOCK", block_id, "selected_idx=", selected_idx)
    print("line_texts:", line_texts)
    print("table_bbox:", stage2._table_res_bbox(table_res))
    matrix = stage2.recognize_table_matrix_from_table_res(None, table_res, predictor, line_texts)
    print("matrix:", matrix)
    print("listdict:", stage2.table_matrix_to_listdict(matrix) if matrix else None)
    print()
