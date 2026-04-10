"""
Validation & Analysis Script for Pipeline V2 Output

Dùng để:
- Validate JSON output format
- Extract table info từ kết quả
- Compare formulas preservation
- Generate summary report
"""

import json
from pathlib import Path
from typing import Any, Dict, List


def validate_json_structure(json_path: Path) -> Dict[str, Any]:
    """Validate JSON structure từ Stage2 V2 output"""
    if not json_path.exists():
        return {"valid": False, "error": f"File not found: {json_path}"}
    
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        return {"valid": False, "error": f"JSON parse error: {e}"}
    
    # Check required fields
    required_top_level = ["parsing_res_list"]
    missing_fields = [f for f in required_top_level if f not in data]
    
    if missing_fields:
        return {"valid": False, "error": f"Missing fields: {missing_fields}"}
    
    return {"valid": True}


def extract_tables_info(json_path: Path) -> Dict[str, Any]:
    """Extract table structure info từ JSON output"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    tables = data.get("tables", [])
    
    if not tables:
        return {"tables_found": 0, "tables": []}
    
    tables_info = []
    for table in tables:
        table_id = table.get("table_id")
        rows = table.get("rows", 0)
        cols = table.get("cols", 0)
        cells = table.get("cells", [])
        
        tables_info.append({
            "table_id": table_id,
            "rows": rows,
            "cols": cols,
            "total_cells": len(cells),
            "cells_sample": cells[:5] if len(cells) > 5 else cells,
        })
    
    return {
        "tables_found": len(tables),
        "tables": tables_info,
    }


def extract_blocks_by_type(json_path: Path) -> Dict[str, Any]:
    """Extract blocks theo type: text, formula, table, etc."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    blocks = data.get("parsing_res_list", [])
    
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    
    for block in blocks:
        block_label = block.get("block_label", "unknown")
        if block_label not in by_type:
            by_type[block_label] = []
        
        by_type[block_label].append({
            "block_id": block.get("block_id"),
            "content_preview": (block.get("block_content", "")[:50] + "...")
                               if len(block.get("block_content", "")) > 50
                               else block.get("block_content", ""),
        })
    
    return by_type


def check_recognition_results(json_path: Path) -> Dict[str, Any]:
    """Check recognition results từ Stage2 V2"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    blocks = data.get("parsing_res_list", [])
    
    # Count recognized vs preserved blocks
    text_blocks = [b for b in blocks if "text" in b.get("block_label", "").lower()]
    formula_blocks = [b for b in blocks if "formula" in b.get("block_label", "").lower()]
    table_blocks = [b for b in blocks if "table" in b.get("block_label", "").lower()]
    
    # Check preservation for formulas
    formulas_preserved = sum(1 for b in formula_blocks if "$" in b.get("block_content", ""))
    
    # Check recognition for tables (if recognized, should have content from VietOCR)
    tables_recognized = sum(1 for b in table_blocks 
                           if b.get("block_content", "") and len(b.get("block_content", "")) > 0)
    
    return {
        "text_blocks": len(text_blocks),
        "formula_blocks": len(formula_blocks),
        "formulas_preserved": formulas_preserved,
        "table_blocks": len(table_blocks),
        "tables_recognized": tables_recognized,
    }


def generate_report(output_dir: Path) -> None:
    """Generate summary report từ Stage2 V2 output"""
    print("\n" + "=" * 80)
    print("PIPELINE V2 VALIDATION & ANALYSIS REPORT")
    print("=" * 80)
    
    # Find all vietocr_res_v2.json files
    json_files = sorted(output_dir.glob("**/page_*_vietocr_res_v2.json"))
    
    if not json_files:
        print("❌ No *_vietocr_res_v2.json files found!")
        print(f"   Searched in: {output_dir}")
        return
    
    print(f"\n✓ Found {len(json_files)} output file(s)\n")
    
    total_tables = 0
    total_tables_recognized = 0
    total_formulas_preserved = 0
    total_text_blocks = 0
    
    for json_path in json_files:
        image_name = json_path.parent.name.replace("_crop", "")
        print(f"\n📄 File: {json_path.name}")
        print(f"   Image: {image_name}")
        
        # Validate structure
        validation = validate_json_structure(json_path)
        if not validation["valid"]:
            print(f"   ❌ Validation failed: {validation['error']}")
            continue
        
        print("   ✓ JSON structure valid")
        
        # Extract table info
        tables_info = extract_tables_info(json_path)
        total_tables += tables_info["tables_found"]
        
        if tables_info["tables_found"] > 0:
            print(f"\n   📊 Tables: {tables_info['tables_found']} found")
            for table in tables_info["tables"]:
                print(f"      • Table ID {table['table_id']}: "
                      f"{table['rows']}×{table['cols']} "
                      f"({table['total_cells']} cells)")
        
        # Check recognition results (formula preserved + table recognized)
        recognition_info = check_recognition_results(json_path)
        total_text_blocks += recognition_info["text_blocks"]
        total_formulas_preserved += recognition_info["formulas_preserved"]
        total_tables_recognized += recognition_info["tables_recognized"]
        
        if recognition_info["formula_blocks"] > 0:
            print(f"\n   📐 Formulas: {recognition_info['formula_blocks']} detected")
            print(f"      • Preserved: {recognition_info['formulas_preserved']}/{recognition_info['formula_blocks']} "
                  f"({100*recognition_info['formulas_preserved']/recognition_info['formula_blocks']:.1f}%)")
        
        if recognition_info["table_blocks"] > 0:
            print(f"\n   📋 Table cells: {recognition_info['table_blocks']} detected")
            print(f"      • Recognized (VietOCR): {recognition_info['tables_recognized']}/{recognition_info['table_blocks']}")
        
        if recognition_info["text_blocks"] > 0:
            print(f"\n   📝 Text blocks: {recognition_info['text_blocks']} recognized")
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"✓ Files processed: {len(json_files)}")
    print(f"✓ Total tables found: {total_tables}")
    print(f"✓ Total formulas preserved: {total_formulas_preserved}")
    print(f"✓ Total table cells recognized: {total_tables_recognized}")
    print(f"✓ Total text blocks: {total_text_blocks}")
    
    print("\n✓ Validation complete!")
    print("\nNext steps:")
    print("  1. Check individual JSON files for detailed content")
    print("  2. Parse table structure using 'tables' key")
    print("  3. Verify formula preservation in formula blocks")
    print("  4. Check table cell recognition results in block_content")


def demo_table_parsing(json_path: Path) -> None:
    """Demo: How to parse table structure từ output JSON"""
    print("\n" + "=" * 80)
    print("DEMO: Parsing Table Structure from Output JSON")
    print("=" * 80)
    
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    tables = data.get("tables", [])
    
    if not tables:
        print("No tables found in this document")
        return
    
    print(f"\nFound {len(tables)} table(s)\n")
    
    for table in tables:
        table_id = table.get("table_id")
        rows = table.get("rows")
        cols = table.get("cols")
        cells = table.get("cells", [])
        
        print(f"Table #{table_id}: {rows} rows × {cols} columns")
        print(f"  Total cells: {len(cells)}")
        
        # Show cell distribution
        print(f"\n  Cell distribution:")
        cell_grid = {}
        for cell in cells:
            row_idx = cell.get("row")
            col_idx = cell.get("col")
            cell_id = cell.get("block_id")
            
            if row_idx not in cell_grid:
                cell_grid[row_idx] = {}
            cell_grid[row_idx][col_idx] = cell_id
        
        print(f"  Grid visualization (block_id):")
        for row_idx in sorted(cell_grid.keys()):
            row_cells = cell_grid[row_idx]
            row_str = " | ".join(
                f"ID{row_cells.get(col_idx, '-'):>3}" 
                for col_idx in range(cols)
            )
            print(f"    Row {row_idx}: {row_str}")
        
        print()


def demo_formula_parsing(json_path: Path) -> None:
    """Demo: How to extract preserved formulas từ output JSON"""
    print("\n" + "=" * 80)
    print("DEMO: Extracting Preserved Formulas from Output JSON")
    print("=" * 80)
    
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    blocks = data.get("parsing_res_list", [])
    
    formula_blocks = [b for b in blocks 
                     if "formula" in b.get("block_label", "").lower()
                     or "equation" in b.get("block_label", "").lower()]
    
    if not formula_blocks:
        print("\nNo formula blocks found in this document")
        return
    
    print(f"\nFound {len(formula_blocks)} formula block(s) (all PRESERVED from Paddle)\n")
    
    for i, block in enumerate(formula_blocks[:10], 1):  # Show first 10
        block_id = block.get("block_id")
        content = block.get("block_content", "")
        label = block.get("block_label", "")
        
        print(f"{i}. Block #{block_id} ({label})")
        print(f"   Content: {content}")
        print()


def demo_table_cells_recognition(json_path: Path) -> None:
    """Demo: How to extract table cells that were recognized by VietOCR"""
    print("\n" + "=" * 80)
    print("DEMO: Extracting Table Cells Recognized by VietOCR")
    print("=" * 80)
    
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    blocks = data.get("parsing_res_list", [])
    tables_structure = data.get("tables", {})
    
    table_blocks = [b for b in blocks if "table" in b.get("block_label", "").lower()]
    
    if not table_blocks:
        print("\nNo table cells found in this document")
        return
    
    print(f"\nFound {len(table_blocks)} table cell block(s) (recognized by VietOCR)\n")
    
    # If we have table structure, use it to display nicely
    if tables_structure:
        for table_id, table_info in tables_structure.items():
            rows = table_info.get("rows", 0)
            cols = table_info.get("cols", 0)
            cells = table_info.get("cells", [])
            
            print(f"Table #{table_id} ({rows}×{cols}):")
            print("  Cell content (by position):")
            
            # Map cell block_id to content
            cell_content = {}
            for block in blocks:
                block_id = block.get("block_id")
                if any(c.get("block_id") == block_id for c in cells):
                    cell_content[block_id] = block.get("block_content", "")[:50]
            
            # Display grid
            grid = {}
            for cell in cells:
                row, col = cell.get("row"), cell.get("col")
                block_id = cell.get("block_id")
                if row not in grid:
                    grid[row] = {}
                grid[row][col] = (block_id, cell_content.get(block_id, ""))
            
            for row_idx in sorted(grid.keys()):
                print(f"    Row {row_idx}:")
                for col_idx in range(cols):
                    if col_idx in grid.get(row_idx, {}):
                        block_id, content = grid[row_idx][col_idx]
                        print(f"      Col {col_idx}: \"{content}\"")
            print()
    else:
        # Just show samples
        print("  Cell content samples:")
        for i, block in enumerate(table_blocks[:10], 1):
            block_id = block.get("block_id")
            content = block.get("block_content", "")[:50]
            print(f"    Cell {i} (ID {block_id}): \"{content}\"")


if __name__ == "__main__":
    import sys
    
    # Paths
    STAGE_DATA_V2 = Path("D:/Project/Image_to_text/output_sgk/stage_data_v2")
    
    # Generate full report
    generate_report(STAGE_DATA_V2)
    
    # Find a sample JSON for demo
    sample_json = sorted(STAGE_DATA_V2.glob("**/page_*_vietocr_res_v2.json"))
    
    if sample_json:
        print("\n" + "=" * 80)
        print("RUNNING DEMOS")
        print("=" * 80)
        
        sample = sample_json[0]
        print(f"\nUsing sample: {sample.name}")
        
        # Demo table parsing
        demo_table_parsing(sample)
        
        # Demo table cells recognition
        demo_table_cells_recognition(sample)
        
        # Demo formula parsing
        demo_formula_parsing(sample)
        
        print("=" * 80)
        print("✓ Demos complete")
        print("\nHow to use these in your code:")
        print("""
  import json
  
  with open('page_*_vietocr_res_v2.json', 'r', encoding='utf-8') as f:
      data = json.load(f)
  
  # Access table structure and recognized content
  for table in data.get('tables', []):
      print(f"Table {table['table_id']}: {table['rows']}×{table['cols']}")
      for cell in table['cells']:
          # Find the recognized content for this cell
          block_id = cell['block_id']
          for block in data['parsing_res_list']:
              if block['block_id'] == block_id:
                  content = block['block_content']
                  print(f"  [{cell['row']},{cell['col']}]: {content}")
                  break
  
  # Access all blocks
  for block in data.get('parsing_res_list', []):
      if 'formula' in block.get('block_label', ''):
          print(f"Formula (PRESERVED): {block['block_content']}")
      elif 'table_cell' in block.get('block_label', ''):
          print(f"Table cell (VietOCR): {block['block_content']}")
      elif 'text' in block.get('block_label', ''):
          print(f"Text: {block['block_content']}")
        """)
    else:
        print("\n❌ No output files found. Please run Stage1 V2 and Stage2 V2 first.")
