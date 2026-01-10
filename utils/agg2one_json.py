import glob
import json
import os


def aggregation(json_dir: str, output_json: str):
    if os.path.exists(output_json):
        raise Exception(f"{output_json} have already exist.")

    json_files = glob.glob(os.path.join(json_dir, "**/*.json"), recursive=True)
    aggregated_data = []

    for json_file in json_files:
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            aggregated_data.extend(data)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(aggregated_data, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    aggregation(
        "data/规范pdf_clean/extract_outputs",
        "data/规范pdf_clean/agg_fig_desc.json",
    )
    # aggregation(
    #     "data/规范word_clean/reg_llm_parser_outputs_new_version/merged_json/table_desc",
    #     "data/规范word_clean/agg_table_desc.json",
    # )
