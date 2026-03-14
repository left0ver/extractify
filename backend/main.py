import json
import os

from flask import Flask, jsonify, request

app = Flask(__name__)

def get_table_data_by_GB_number_and_table_index(
    agg_json: str, req_GB_number: str, req_table_index: str
):
    with open(agg_json, "r", encoding="utf-8") as f:
        all_table_data_list = json.load(f)
    cur_GB_table_list = [
        table_data
        for table_data in all_table_data_list
        if table_data["GB_number"] == req_GB_number
    ]
    expect_table_data = None
    for table_data in cur_GB_table_list:
        if table_data["table_index"] == req_table_index:
            expect_table_data = table_data
            break
    cur_GB_table_indexes = [
        table_data["table_index"]
        for table_data in cur_GB_table_list
        if table_data["table_index"].strip() != ""
    ]
    return expect_table_data, cur_GB_table_indexes


@app.route("/api/table/get_table_data", methods=["POST"])
def get_table_data():
    agg_json = "data/规范word_clean/agg_table_desc.json"
    if not os.path.exists(agg_json):
        return (
            jsonify(
                {
                    "status": "error",
                    "message": f"聚合表格描述文件{agg_json}不存在，请先运行聚合脚本生成该文件。",
                }
            ),
            200,
        )
    data = request.get_json()
    req_GB_number = data["GB_number"]
    req_table_index = data["table_index"]
    table_data, cur_GB_table_indexes = get_table_data_by_GB_number_and_table_index(
        agg_json, req_GB_number, req_table_index
    )
    remove_key = ["notes", "post_content", "pre_content", "table_position"]
    if table_data is not None:
        res_table_data = {
            key: table_data[key] for key in table_data.keys() if key not in remove_key
        }
    if table_data is None:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": f"未找到国标编号为{req_GB_number}下的{req_table_index}对应的数据。",
                    "available_table_indexes": f"当前国标{req_GB_number}下可用的表格索引有: [{'、'.join(cur_GB_table_indexes)}]",
                }
            ),
            200,
        )
    return jsonify({"status": "success", "data": res_table_data}), 200
    # table_data = GB_number(agg_json, req_GB_number, req_table_index)


@app.route("/api/fig/get_fig_data", methods=["POST"])
def get_fig_data():
    agg_json = "data/规范pdf_clean/agg_fig_desc.json"
    if not os.path.exists(agg_json):
        return (
            jsonify(
                {
                    "status": "error",
                    "message": f"聚合图表描述文件{agg_json}不存在，请先运行聚合脚本生成该文件。",
                }
            ),
            200,
        )
    data = request.get_json()
    req_GB_number = data["GB_number"]
    req_fig_number = data["fig_number"]
    with open(agg_json, "r", encoding="utf-8") as f:
        all_fig_data_list = json.load(f)

    cur_GB_fig_list = [
        fig_data
        for fig_data in all_fig_data_list
        if fig_data["GB_number"] == req_GB_number
    ]
    expect_fig_data = None
    for fig_data in cur_GB_fig_list:
        if fig_data["fig_number"] == req_fig_number:
            expect_fig_data = fig_data
            break

    cur_GB_fig_indexes = [
        fig_data["fig_number"]
        for fig_data in cur_GB_fig_list
        if fig_data["fig_number"].strip() != ""
    ]
    remove_key = ["image_path", "context_text"]
    if expect_fig_data is not None:
        res_fig_data = {
            key: expect_fig_data[key]
            for key in expect_fig_data.keys()
            if key not in remove_key
        }
        return jsonify({"status": "success", "data": res_fig_data}), 200
    else:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": f"未找到国标编号为{req_GB_number}下的{req_fig_number}对应的数据。",
                    "available_fig_indexes": f"当前国标{req_GB_number}下可用的图表索引有: [{'、'.join(cur_GB_fig_indexes)}]",
                }
            ),
            200,
        )

if __name__ == "__main__":
    # debug=True 允许代码修改后自动重启，并显示详细错误信息
    # port=5000 指定运行端口
    app.run(host="0.0.0.0", port=5000, debug=True)
