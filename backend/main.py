import json
import math
import os
from typing import Any

from flask import Flask, jsonify, request

app = Flask(__name__)

# Configurable paths to aggregated multimodal knowledge files
TABLE_AGG_JSON = os.environ.get("TABLE_AGG_JSON", "data/规范word_clean/agg_table_desc.json")
FIG_AGG_JSON = os.environ.get("FIG_AGG_JSON", "data/规范pdf_clean/agg_fig_desc.json")
FORMULA_AGG_JSON = os.environ.get("FORMULA_AGG_JSON", "data/规范pdf_clean/agg_formula_funcs.json")

ALLOWED_FORMULA_MODULES = {"math", "cmath", "decimal", "fractions"}


def _safe_formula_import(name, globals=None, locals=None, fromlist=(), level=0):
    root_mod = (name or "").split(".")[0]
    if root_mod not in ALLOWED_FORMULA_MODULES:
        raise ImportError(f"受限公式沙箱禁止导入模块: {name}")
    return __import__(name, globals, locals, fromlist, level)


SAFE_FORMULA_BUILTINS = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "sum": sum,
    "len": len,
    "float": float,
    "int": int,
    "bool": bool,
    "str": str,
    "list": list,
    "tuple": tuple,
    "dict": dict,
    "range": range,
    "zip": zip,
    "enumerate": enumerate,
    "isinstance": isinstance,
    "all": all,
    "any": any,
    "pow": pow,
    "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError,
    "TypeError": TypeError,
    "__import__": _safe_formula_import,
}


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


def _find_formula_entry(agg_json: str, req_GB_number: str, func_name: str = "", keyword: str = ""):
    with open(agg_json, "r", encoding="utf-8") as f:
        all_formula_list = json.load(f)
    cur_GB_formulas = [
        item for item in all_formula_list if item.get("GB_number") == req_GB_number
    ]
    matched = None
    if func_name:
        for item in cur_GB_formulas:
            sig = item.get("final_py_func_params", {}).get("signature", {})
            if item.get("func_name") == func_name or sig.get("func_name") == func_name:
                matched = item
                break
    elif keyword:
        for item in cur_GB_formulas:
            searchable = " ".join(
                [
                    str(item.get("func_name", "")),
                    str(item.get("formula_tag", "")),
                    str(item.get("latex_section", "")),
                    str(item.get("final_py_func_params", {}).get("docstring", {}).get("short_description", "")),
                ]
            )
            if keyword in searchable:
                matched = item
                break

    available_formulas = [
        item.get("func_name") or item.get("final_py_func_params", {}).get("signature", {}).get("func_name", "")
        for item in cur_GB_formulas
        if (item.get("func_name") or item.get("final_py_func_params", {}).get("signature", {}).get("func_name", "")).strip() != ""
    ]
    return matched, available_formulas


def _execute_formula_sandbox(func_code: str, func_name: str, params: dict) -> dict[str, Any]:
    namespace: dict[str, Any] = {"__builtins__": SAFE_FORMULA_BUILTINS, "math": math}
    try:
        exec(func_code, namespace)
        if func_name not in namespace or not callable(namespace[func_name]):
            return {"ok": False, "result": None, "error": f"未找到可调用函数 {func_name}"}
        result = namespace[func_name](**params)
        return {"ok": True, "result": result, "error": None}
    except Exception as exc:
        return {"ok": False, "result": None, "error": f"{type(exc).__name__}: {exc}"}


@app.route("/api/table/get_table_data", methods=["POST"])
def get_table_data():
    agg_json = app.config.get("TABLE_AGG_JSON", TABLE_AGG_JSON)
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
    data = request.get_json(silent=True) or {}
    req_GB_number = data.get("GB_number", "")
    req_table_index = data.get("table_index", "")
    table_data, cur_GB_table_indexes = get_table_data_by_GB_number_and_table_index(
        agg_json, req_GB_number, req_table_index
    )
    remove_key = ["notes", "post_content", "pre_content", "table_position"]
    if table_data is not None:
        res_table_data = {
            key: table_data[key] for key in table_data.keys() if key not in remove_key
        }
        return jsonify({"status": "success", "data": res_table_data}), 200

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


@app.route("/api/fig/get_fig_data", methods=["POST"])
def get_fig_data():
    agg_json = app.config.get("FIG_AGG_JSON", FIG_AGG_JSON)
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
    data = request.get_json(silent=True) or {}
    req_GB_number = data.get("GB_number", "")
    req_fig_number = data.get("fig_number", "")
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


@app.route("/api/formula/get_formula_data", methods=["POST"])
def get_formula_data():
    """按国标编号与函数名/关键词查询经交叉验证的可执行公式函数及 AST 元数据。"""
    agg_json = app.config.get("FORMULA_AGG_JSON", FORMULA_AGG_JSON)
    if not os.path.exists(agg_json):
        return (
            jsonify(
                {
                    "status": "error",
                    "message": f"聚合公式函数文件{agg_json}不存在，请先运行公式解析聚合脚本生成该文件。",
                }
            ),
            200,
        )
    data = request.get_json(silent=True) or {}
    req_GB_number = data.get("GB_number", "")
    req_func_name = data.get("func_name", "").strip()
    req_keyword = data.get("keyword", "").strip()

    matched, available_formulas = _find_formula_entry(
        agg_json, req_GB_number, func_name=req_func_name, keyword=req_keyword
    )
    if matched is not None:
        return jsonify({"status": "success", "data": matched}), 200

    query_desc = req_func_name or req_keyword
    return (
        jsonify(
            {
                "status": "error",
                "message": f"未找到国标编号为{req_GB_number}下匹配'{query_desc}'的公式函数。",
                "available_formula_indexes": f"当前国标{req_GB_number}下可用的公式函数有: [{'、'.join(available_formulas)}]",
            }
        ),
        200,
    )


@app.route("/api/formula/execute", methods=["POST"])
def execute_formula():
    """在隔离沙箱中确定性执行已验证的规范公式函数并返回计算结果。"""
    agg_json = app.config.get("FORMULA_AGG_JSON", FORMULA_AGG_JSON)
    if not os.path.exists(agg_json):
        return (
            jsonify(
                {
                    "status": "error",
                    "message": f"聚合公式函数文件{agg_json}不存在，无法执行公式计算。",
                }
            ),
            200,
        )
    data = request.get_json(silent=True) or {}
    req_GB_number = data.get("GB_number", "")
    req_func_name = data.get("func_name", "").strip()
    params = data.get("params", {})

    if not isinstance(params, dict):
        return jsonify({"status": "error", "message": "参数 params 必须为 JSON 对象。"}), 400

    matched, available_formulas = _find_formula_entry(
        agg_json, req_GB_number, func_name=req_func_name
    )
    if matched is None:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": f"未找到国标编号为{req_GB_number}下的公式函数 {req_func_name}。",
                    "available_formula_indexes": f"当前国标{req_GB_number}下可用的公式函数有: [{'、'.join(available_formulas)}]",
                }
            ),
            200,
        )

    func_code = matched.get("final_python_func", "")
    resolved_name = (
        matched.get("func_name")
        or matched.get("final_py_func_params", {}).get("signature", {}).get("func_name", req_func_name)
    )
    exec_res = _execute_formula_sandbox(func_code, resolved_name, params)
    if exec_res["ok"]:
        return (
            jsonify(
                {
                    "status": "success",
                    "data": {
                        "GB_number": req_GB_number,
                        "func_name": resolved_name,
                        "input_params": params,
                        "result": exec_res["result"],
                        "verification_status": matched.get("verification_status", "unanimous"),
                    },
                }
            ),
            200,
        )
    return (
        jsonify(
            {
                "status": "error",
                "message": f"公式函数 {resolved_name} 执行异常: {exec_res['error']}",
            }
        ),
        200,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
