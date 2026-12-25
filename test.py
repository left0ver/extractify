import glob
import json
import os
from pathlib import Path

from convert_docx2html import convert_docx_to_html
from utils.extract_GB_index import extract_GB_from_html

docx_dir = "data/规范word_clean"
desc_dir = (
    "data/规范word_clean/reg_llm_parser_outputs_new_version/merged_json/table_desc"
)
docx_files = glob.glob(os.path.join(docx_dir, "*.docx"))
desc_json_files = glob.glob(os.path.join(desc_dir, "*.json"))

for docx_file in docx_files:
    docx_path = Path(docx_file)
    html_content, _ = convert_docx_to_html(
        str(docx_path), "temp.html", is_insert_style=False, is_save_html=False
    )
    GB_number = extract_GB_from_html(html_content)
    if GB_number == "":
        raise ValueError(f"Cannot extract GB number from {docx_file}")
    print(f"Document: {docx_file}, Extracted GB Number: {GB_number}")
    json_file = Path(desc_dir, f"{docx_path.stem}_desc.json")
    if not json_file.exists():
        continue
    with open(json_file, "r", encoding="utf-8") as f:
        table_obj_list = json.load(f)
    for table_obj in table_obj_list:
        if "GB_number" not in table_obj:
            table_obj["GB_number"] = GB_number
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(table_obj_list, f, ensure_ascii=False, indent=4)
