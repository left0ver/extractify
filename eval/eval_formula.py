"""FireFormula-Bench evaluation harness: SymPy baseline, Execution Rate, Pass@1, and Hallucination Rejection Rate."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

# Allow importing Formula2Code helpers from ../公式解析
FORMULA_DIR = Path(__file__).resolve().parent.parent / "公式解析"
if str(FORMULA_DIR) not in sys.path:
    sys.path.insert(0, str(FORMULA_DIR))

from main import DEFAULT_ABS_TOL, DEFAULT_REL_TOL, execute_python_func_safely, outputs_close  # noqa: E402
from parse_py_func import get_func_signature_from_source  # noqa: E402


def evaluate_single_formula_code(
    func_code: str,
    unit_tests: list[dict[str, Any]],
    expected_func_name: str | None = None,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> dict[str, Any]:
    """Run all gold unit tests on a candidate Python formula implementation."""
    if not func_code or not func_code.strip():
        return {"executable": False, "passed_all": False, "passed_count": 0, "total_tests": len(unit_tests), "error": "Empty code"}
    try:
        sig = get_func_signature_from_source(func_code)
        func_name = expected_func_name or sig["func_name"]
    except Exception as exc:
        return {"executable": False, "passed_all": False, "passed_count": 0, "total_tests": len(unit_tests), "error": str(exc)}

    all_exec_ok = True
    passed = 0
    errors = []
    for case in unit_tests:
        res = execute_python_func_safely(func_code, func_name, case["input"])
        if not res["ok"]:
            all_exec_ok = False
            errors.append(res["error"])
            continue
        if outputs_close(res["output"], case["expected"], rel_tol=rel_tol, abs_tol=abs_tol):
            passed += 1

    return {
        "executable": all_exec_ok,
        "passed_all": all_exec_ok and passed == len(unit_tests),
        "passed_count": passed,
        "total_tests": len(unit_tests),
        "error": "; ".join(errors[:3]) if errors else None,
    }


def run_sympy_baseline(latex_expr: str, unit_tests: list[dict[str, Any]]) -> dict[str, Any]:
    """Traditional baseline: SymPy parse_latex + lambdify directly from LaTeX string."""
    try:
        from sympy import lambdify
        from sympy.parsing.latex import parse_latex
    except Exception as exc:
        return {"executable": False, "passed_all": False, "passed_count": 0, "total_tests": len(unit_tests), "error": f"SymPy unavailable: {exc}"}

    try:
        rhs = latex_expr.split("=")[-1].strip() if "=" in latex_expr else latex_expr.strip()
        expr = parse_latex(rhs)
        syms = sorted(expr.free_symbols, key=lambda s: str(s))
        fn = lambdify(syms, expr, modules=["math"])
        sym_names = [str(s) for s in syms]
        passed = 0
        for case in unit_tests:
            args = [case["input"][name] for name in sym_names]
            out = float(fn(*args))
            if outputs_close(out, case["expected"]):
                passed += 1
        return {
            "executable": True,
            "passed_all": passed == len(unit_tests),
            "passed_count": passed,
            "total_tests": len(unit_tests),
            "error": None,
        }
    except Exception as exc:
        return {"executable": False, "passed_all": False, "passed_count": 0, "total_tests": len(unit_tests), "error": f"{type(exc).__name__}: {exc}"}


def evaluate_formula_benchmark(gold_items: list[dict[str, Any]], pred_items: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Gold schema:
      id, difficulty ("basic" | "complex_fraction" | "conditional"),
      latex, unit_tests ([{"input": {...}, "expected": float}]).
    Pred schema:
      id, python_func, initial_python_func (optional, for hallucination rejection rate),
      verification_status, retry_count.
    """
    pred_map = {item["id"]: item for item in pred_items}
    by_diff: dict[str, list[bool]] = {"basic": [], "complex_fraction": [], "conditional": []}
    exec_flags, pass_flags, retry_counts = [], [], []
    init_wrong_total = init_wrong_intercepted = 0

    for g in gold_items:
        p = pred_map.get(g["id"], {})
        tests = g.get("unit_tests", [])
        res = evaluate_single_formula_code(p.get("python_func", ""), tests)
        exec_flags.append(res["executable"])
        pass_flags.append(res["passed_all"])
        diff = g.get("difficulty", "basic")
        by_diff.setdefault(diff, []).append(res["passed_all"])
        retry_counts.append(int(p.get("retry_count", 0)))

        # Compute hallucination rejection rate if initial single-model output is logged
        if "initial_python_func" in p:
            init_res = evaluate_single_formula_code(p["initial_python_func"], tests)
            if not init_res["passed_all"]:
                init_wrong_total += 1
                if res["passed_all"] or p.get("needs_human_review", False):
                    init_wrong_intercepted += 1

    n = max(1, len(gold_items))
    return {
        "num_samples": len(gold_items),
        "execution_rate": round(sum(exec_flags) / n * 100, 2),
        "pass_at_1": round(sum(pass_flags) / n * 100, 2),
        "pass_at_1_by_difficulty": {
            k: round(sum(v) / len(v) * 100, 2) if v else 0.0 for k, v in by_diff.items()
        },
        "hallucination_rejection_rate": round(
            (init_wrong_intercepted / init_wrong_total * 100) if init_wrong_total else 0.0, 2
        ),
        "avg_retries": round(sum(retry_counts) / n, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate FireFormula-Bench predictions")
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    pred = json.loads(args.pred.read_text(encoding="utf-8"))
    metrics = evaluate_formula_benchmark(gold, pred)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if args.out:
        args.out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
