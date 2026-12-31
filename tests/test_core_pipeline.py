"""Comprehensive offline unit & integration tests for hardened extractify core modules, Flask APIs, and eval harnesses."""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "公式解析"))
sys.path.insert(0, str(ROOT / "eval"))

from backend.main import app as flask_app
from eval_downstream_rag import evaluate_downstream_rag
from eval_formula import evaluate_formula_benchmark, evaluate_single_formula_code
from eval_image import bbox_iou, evaluate_figure_predictions
from eval_table import compute_teds, evaluate_table_predictions, lcs_similarity, sweep_lcs_thresholds
from extract_image import predict_header_level
from extract_sections_with_math import extract_sections_with_math
from extract_table_by_reg_and_llm import lcs_simariry, merge_table
from main import (
    assert_same_function_signature,
    execute_python_func_safely,
    majority_vote_select,
    outputs_close,
    verify_test_results,
)
from parse_py_func import parse_py_code
from utils.extract_GB_index import extract_GB_from_html

ORIFICE_FUNC_GOOD_A = '''
def calculate_resistance_coefficient(d_j: float, d_k: float) -> float:
    """计算 GB 50084-2017 条文说明 9.3.3 减压孔板局部阻力系数。

    Args:
        d_j (float): 管道计算内径(m)。
        d_k (float): 减压孔板孔口直径(m)。

    Returns:
        float: 局部阻力系数。
    """
    if d_j <= 0 or d_k <= 0 or d_k >= d_j:
        raise ValueError("直径必须满足 0 < d_k < d_j")
    ratio = d_k / d_j
    mu = 0.62 + 0.38 * (ratio ** 3)
    inner = (1.0 / mu) * ((d_j ** 2) / (d_k ** 2)) - 1.0
    return float(inner ** 2)
'''

ORIFICE_FUNC_GOOD_B = '''
def calculate_resistance_coefficient(d_j: float, d_k: float) -> float:
    """计算 GB 50084-2017 条文说明 9.3.3 减压孔板局部阻力系数。

    Args:
        d_j (float): 管道计算内径(m)。
        d_k (float): 减压孔板孔口直径(m)。

    Returns:
        float: 局部阻力系数。
    """
    r = d_k / d_j
    return ((1.0 / (0.62 + 0.38 * r * r * r)) / (r * r) - 1.0) ** 2
'''

ORIFICE_FUNC_BUGGY = '''
def calculate_resistance_coefficient(d_j: float, d_k: float) -> float:
    """故意漏掉外层平方的错误实现。

    Args:
        d_j (float): 管道计算内径(m)。
        d_k (float): 减压孔板孔口直径(m)。

    Returns:
        float: 局部阻力系数。
    """
    r = d_k / d_j
    return (1.0 / (0.62 + 0.38 * (r ** 3))) * ((d_j ** 2) / (d_k ** 2)) - 1.0
'''


class TestTableModule(unittest.TestCase):
    def test_lcs_typo_tolerance(self):
        # Real GB 50016 typo from extracted_tables_and_notes.json: "诸存" vs "储存"
        sim = lcs_simariry("储存物品的火灾危险性类别储存物品的火灾危险性特征", "储存物品的火灾危险性类别诸存物品的火灾危险性特征")
        self.assertGreater(sim, 0.90)

    def test_merge_table_strips_duplicate_header(self):
        t1 = "<table><tbody><tr><td>构件名称</td><td>耐火等级</td></tr><tr><td>防火墙</td><td>3.00</td></tr></tbody></table>"
        t2 = "<table><tbody><tr><td>构件名称</td><td>耐火等级</td></tr><tr><td>承重墙</td><td>2.50</td></tr></tbody></table>"
        merged = merge_table(t1, t2)
        self.assertEqual(merged.count("<tr>"), 3)
        self.assertIn("承重墙", merged)

    def test_extract_gb_number(self):
        self.assertEqual(extract_GB_from_html("<p>GB 51309-2018</p>"), "GB 51309-2018")
        self.assertEqual(extract_GB_from_html("<p>GB/T 51410-2020</p>"), "GB/T 51410-2020")


class TestImageModule(unittest.TestCase):
    def test_predict_header_level_and_toc_filtering(self):
        self.assertEqual(predict_header_level("3.1.2 消防水泵房设计")[0], 3)
        self.assertEqual(predict_header_level("3.1 一般规定")[0], 2)
        self.assertEqual(predict_header_level("3 防烟系统设计")[0], 1)
        self.assertEqual(predict_header_level("3.1 一般规定 (12)")[0], -3)  # TOC filtered
        self.assertEqual(predict_header_level("3.1 消防水泵房(1)设置")[0], 2)  # Mid-text (1) NOT TOC
        self.assertEqual(predict_header_level("附录A 术语")[0], -1)


class TestFormulaAgentModule(unittest.TestCase):
    def test_outputs_close_tolerance(self):
        self.assertTrue(outputs_close(1.0000001, 1.0000002))
        self.assertFalse(outputs_close(1.0, 1.01))
        self.assertFalse(outputs_close(float("nan"), float("nan")))

    def test_sandbox_safe_execution_and_error_capture(self):
        ok_res = execute_python_func_safely(ORIFICE_FUNC_GOOD_A, "calculate_resistance_coefficient", {"d_j": 0.1, "d_k": 0.05})
        self.assertTrue(ok_res["ok"])
        self.assertAlmostEqual(ok_res["output"], 24.925150, places=5)

        # Sandbox must block dangerous module imports like os
        malicious = 'def evil(x: float) -> float:\n    import os\n    return float(len(os.listdir(".")))\n'
        blocked_res = execute_python_func_safely(malicious, "evil", {"x": 1.0})
        self.assertFalse(blocked_res["ok"])
        self.assertIn("ImportError", blocked_res["error"])

        # AST parser must handle missing Returns docstring gracefully
        no_ret_doc = 'def f(x: float) -> float:\n    """Only summary."""\n    return x * 2\n'
        parsed_no_ret = parse_py_code(no_ret_doc)
        self.assertEqual(parsed_no_ret["signature"]["func_name"], "f")
        self.assertEqual(parsed_no_ret["docstring"]["returns"]["description"], "")

        err_res = execute_python_func_safely(ORIFICE_FUNC_GOOD_A, "calculate_resistance_coefficient", {"d_j": 0.0, "d_k": 0.05})
        self.assertFalse(err_res["ok"])
        self.assertIn("ValueError", err_res["error"])

    def test_majority_vote_and_retry_circuit_breaker(self):
        cases = [{"d_j": 0.1, "d_k": 0.05}, {"d_j": 0.15, "d_k": 0.08}]
        meta_a = parse_py_code(ORIFICE_FUNC_GOOD_A)
        # 2 good models + 1 buggy model => majority_vote should select model 0 when max_retries hit
        test_results = []
        for c in cases:
            r0 = execute_python_func_safely(ORIFICE_FUNC_GOOD_A, "calculate_resistance_coefficient", c)
            r1 = execute_python_func_safely(ORIFICE_FUNC_GOOD_B, "calculate_resistance_coefficient", c)
            r2 = execute_python_func_safely(ORIFICE_FUNC_BUGGY, "calculate_resistance_coefficient", c)
            test_results.append([
                {"model_name": "m0", "func_name": "calculate_resistance_coefficient", "input": c, **r0},
                {"model_name": "m1", "func_name": "calculate_resistance_coefficient", "input": c, **r1},
                {"model_name": "m2", "func_name": "calculate_resistance_coefficient", "input": c, **r2},
            ])
        idx, status = majority_vote_select(test_results, 3)
        self.assertEqual(status, "majority_vote")
        self.assertEqual(idx, 0)

        # Before max_retries: verify_test_results returns flat list[int] [0, 1, 2], NOT [range(0, 3)]
        state_retry = {
            "llm_list": [{}, {}, {}],
            "parsed_results": [{"python_func": ORIFICE_FUNC_GOOD_A}, {"python_func": ORIFICE_FUNC_GOOD_B}, {"python_func": ORIFICE_FUNC_BUGGY}],
            "py_func_params_results": [meta_a, meta_a, meta_a],
            "test_results": test_results,
            "retry_count": 0,
            "max_retries": 3,
        }
        cmd = verify_test_results(state_retry)
        self.assertEqual(cmd.goto, "parse_section_to_python_for_all_models")
        self.assertEqual(cmd.update["need_retry_indices"], [0, 1, 2])

        # At max_retries: triggers majority_vote circuit breaker to END
        state_done = {**state_retry, "retry_count": 3}
        cmd_done = verify_test_results(state_done)
        self.assertEqual(cmd_done.update["verification_status"], "majority_vote")
        self.assertTrue(cmd_done.update["needs_human_review"])

    def test_extract_sections_with_real_gb50015_md(self):
        md_path = ROOT / "公式解析/extracted_result/GB 50015-2019 建筑给水排水设计标准.md"
        if md_path.exists():
            res = extract_sections_with_math(md_path.read_text(encoding="utf-8"))
            self.assertGreater(len(res["math_blocks"]), 10)


class TestBackendAPIs(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        tmp = Path(self.tmpdir.name)
        table_path = tmp / "tables.json"
        fig_path = tmp / "figs.json"
        formula_path = tmp / "formulas.json"

        table_path.write_text(
            json.dumps([
                {
                    "GB_number": "GB 50016-2014",
                    "table_index": "表3.2.1",
                    "table_name": "不同耐火等级厂房和仓库建筑构件的燃烧性能和耐火极限",
                    "html_optimized": "<table></table>",
                    "summary": "规定各类耐火等级建筑构件耐火极限",
                    "table_desc": ["一级耐火等级防火墙为不燃性3.00h"],
                    "notes": "", "pre_content": "", "post_content": "", "table_position": [0, 10],
                }
            ], ensure_ascii=False),
            encoding="utf-8",
        )
        fig_path.write_text(
            json.dumps([
                {
                    "GB_number": "GB 51251-2017",
                    "fig_number": "图3.1.2",
                    "fig_name": "自然排烟窗布置示意图",
                    "image_summary": "展示自然排烟窗开启位置要求",
                    "image_desc": "排烟窗应设置在储烟仓以内",
                    "image_path": "x.png", "context_text": "3.1.2 ...",
                }
            ], ensure_ascii=False),
            encoding="utf-8",
        )
        formula_path.write_text(
            json.dumps([
                {
                    "GB_number": "GB 50015-2019",
                    "func_name": "calculate_resistance_coefficient",
                    "formula_tag": "减压孔板局部阻力系数",
                    "latex_section": "减压孔板局部阻力系数计算公式",
                    "final_python_func": ORIFICE_FUNC_GOOD_A,
                    "final_py_func_params": parse_py_code(ORIFICE_FUNC_GOOD_A),
                    "verification_status": "unanimous",
                }
            ], ensure_ascii=False),
            encoding="utf-8",
        )
        flask_app.config["TESTING"] = True
        flask_app.config["TABLE_AGG_JSON"] = str(table_path)
        flask_app.config["FIG_AGG_JSON"] = str(fig_path)
        flask_app.config["FORMULA_AGG_JSON"] = str(formula_path)
        self.client = flask_app.test_client()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_table_fig_formula_endpoints(self):
        # Table hit + miss fallback
        r1 = self.client.post("/api/table/get_table_data", json={"GB_number": "GB 50016-2014", "table_index": "表3.2.1"}).get_json()
        self.assertEqual(r1["status"], "success")
        r1_miss = self.client.post("/api/table/get_table_data", json={"GB_number": "GB 50016-2014", "table_index": "表9.9.9"}).get_json()
        self.assertEqual(r1_miss["status"], "error")
        self.assertIn("表3.2.1", r1_miss["available_table_indexes"])

        # Fig hit
        r2 = self.client.post("/api/fig/get_fig_data", json={"GB_number": "GB 51251-2017", "fig_number": "图3.1.2"}).get_json()
        self.assertEqual(r2["status"], "success")

        # Formula query by func_name, by keyword, and miss fallback
        r3 = self.client.post("/api/formula/get_formula_data", json={"GB_number": "GB 50015-2019", "func_name": "calculate_resistance_coefficient"}).get_json()
        self.assertEqual(r3["status"], "success")
        r3_kw = self.client.post("/api/formula/get_formula_data", json={"GB_number": "GB 50015-2019", "keyword": "减压孔板"}).get_json()
        self.assertEqual(r3_kw["status"], "success")
        r3_miss = self.client.post("/api/formula/get_formula_data", json={"GB_number": "GB 50015-2019", "func_name": "unknown_fn"}).get_json()
        self.assertIn("calculate_resistance_coefficient", r3_miss["available_formula_indexes"])

        # Formula sandbox execute (normal + domain error)
        r4 = self.client.post(
            "/api/formula/execute",
            json={"GB_number": "GB 50015-2019", "func_name": "calculate_resistance_coefficient", "params": {"d_j": 0.1, "d_k": 0.05}},
        ).get_json()
        self.assertEqual(r4["status"], "success")
        expected = execute_python_func_safely(ORIFICE_FUNC_GOOD_A, "calculate_resistance_coefficient", {"d_j": 0.1, "d_k": 0.05})["output"]
        self.assertAlmostEqual(r4["data"]["result"], expected, places=6)

        r4_err = self.client.post(
            "/api/formula/execute",
            json={"GB_number": "GB 50015-2019", "func_name": "calculate_resistance_coefficient", "params": {"d_j": 0.0, "d_k": 0.05}},
        ).get_json()
        self.assertEqual(r4_err["status"], "error")
        self.assertIn("ValueError", r4_err["message"])


class TestEvalHarnesses(unittest.TestCase):
    def test_all_four_evaluators(self):
        # 1. Table eval
        t_res = evaluate_table_predictions(
            [{"id": "t1", "merge_pairs": [[0, 1]], "table_index": "表3.2.1", "table_name": "耐火极限", "notes": "注：不限", "html": "<table><tr><td>A</td><td>1</td></tr></table>"}],
            [{"id": "t1", "merge_pairs": [[0, 1]], "table_index": "表3.2.1", "table_name": "耐火极限", "notes": "注：不限", "html": "<table><tr><td>A</td><td>1</td></tr></table>"}],
        )
        self.assertEqual(t_res["merge_f1"], 100.0)
        self.assertEqual(t_res["teds"], 100.0)
        sweep = sweep_lcs_thresholds([{"header1": "构件名称耐火等级", "header2": "构件名称耐火等极", "is_continuation": True}])
        self.assertEqual(len(sweep), 7)

        # 2. Image eval
        f_res = evaluate_figure_predictions(
            [
                {"id": "f1", "is_valid_engineering_fig": True, "is_multi_subfigure": True, "bbox": [0, 0, 100, 100], "fig_number": "图1", "fig_name": "示意", "required_context_keywords": ["排烟"]},
                {"id": "f2", "is_valid_engineering_fig": False},
            ],
            [
                {"id": "f1", "kept": True, "bbox": [0, 0, 98, 98], "fig_number": "图1", "fig_name": "示意", "context_text": "防烟排烟系统规定"},
                {"id": "f2", "kept": False},
            ],
        )
        self.assertEqual(f_res["noise_filter_rate"], 100.0)
        self.assertGreater(f_res["mean_iou"], 0.9)

        # 3. Formula eval
        expected = execute_python_func_safely(ORIFICE_FUNC_GOOD_A, "calculate_resistance_coefficient", {"d_j": 0.1, "d_k": 0.05})["output"]
        m_res = evaluate_formula_benchmark(
            [{"id": "eq1", "difficulty": "complex_fraction", "latex": "", "unit_tests": [{"input": {"d_j": 0.1, "d_k": 0.05}, "expected": expected}]}],
            [{"id": "eq1", "python_func": ORIFICE_FUNC_GOOD_A, "initial_python_func": ORIFICE_FUNC_BUGGY, "retry_count": 1}],
        )
        self.assertEqual(m_res["pass_at_1"], 100.0)
        self.assertEqual(m_res["hallucination_rejection_rate"], 100.0)

        # 4. Downstream RAG eval
        rag_res = evaluate_downstream_rag(
            [{"id": "q1", "category": "formula", "gold_evidence_ids": ["e1"], "gold_answer": 25.0}],
            [{"id": "q1", "retrieved_ids": ["e1", "e2"], "predicted_answer": 25.0}],
        )
        self.assertEqual(rag_res["recall_at_5"], 100.0)
        self.assertEqual(rag_res["overall_accuracy"], 100.0)


if __name__ == "__main__":
    unittest.main()
