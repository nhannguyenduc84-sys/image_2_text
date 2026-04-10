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

predictor = stage2.init_vietocr("cuda:0")

for block_id in [7, 9]:
    block = next(r for r in manifest["regions"] if r["block_id"] == block_id)
    line_ids = [line["line_id"] for line in block["lines"]]
    line_texts = [text_results.get(line_id, "") for line_id in line_ids]
    print("BLOCK", block_id)
    print("line_texts:", line_texts)
    table_res = None
    for tr in data["table_res_list"]:
        if tr.get("pred_html"):
            # table order should match block order by current pipeline
            if block_id == 7 and "-2" in tr["pred_html"] and "-1" in tr["pred_html"] and "0" in tr["pred_html"] and "1" in tr["pred_html"] and "2" in tr["pred_html"] and "3x" in tr["pred_html"]:
                table_res = tr
                break
            if block_id == 9 and "a)" not in tr["pred_html"] and "-3" in tr["pred_html"] and "6" in tr["pred_html"]:
                table_res = tr
                break
    if table_res is None:
        table_res = data["table_res_list"][0 if block_id == 7 else 1]
    matrix = stage2.recognize_table_matrix_from_table_res(None, table_res, predictor, line_texts)
    print("matrix:", matrix)
    print("listdict:", stage2.table_matrix_to_listdict(matrix) if matrix else None)
    print()
