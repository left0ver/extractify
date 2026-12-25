"""End-to-end downstream fire compliance RAG gain evaluator (Recall@K & category accuracy)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def check_answer_correct(pred_answer: Any, gold_answer: Any, rel_tol: float = 1e-3) -> bool:
    if isinstance(gold_answer, bool) or isinstance(pred_answer, bool):
        return bool(pred_answer) is bool(gold_answer) and type(pred_answer) is type(gold_answer)
    if isinstance(gold_answer, (int, float)) and isinstance(pred_answer, (int, float)):
        return math.isclose(float(pred_answer), float(gold_answer), rel_tol=rel_tol, abs_tol=1e-4)
    return str(pred_answer).strip().lower() == str(gold_answer).strip().lower()


def evaluate_downstream_rag(gold_qa: list[dict[str, Any]], pred_qa: list[dict[str, Any]], k: int = 5) -> dict[str, Any]:
    """
    Gold schema:
      id, category ("table" | "figure" | "formula"),
      gold_evidence_ids ([str]), gold_answer (str | float | bool).
    Pred schema:
      id, retrieved_ids ([str]), predicted_answer (str | float | bool).
    """
    pred_map = {item["id"]: item for item in pred_qa}
    recalls = []
    overall_acc = []
    by_cat: dict[str, list[bool]] = {"table": [], "figure": [], "formula": []}

    for g in gold_qa:
        p = pred_map.get(g["id"], {})
        top_k = set(p.get("retrieved_ids", [])[:k])
        gold_ev = set(g.get("gold_evidence_ids", []))
        rec = len(top_k & gold_ev) / len(gold_ev) if gold_ev else 1.0
        recalls.append(rec)

        is_ok = check_answer_correct(p.get("predicted_answer", ""), g.get("gold_answer", ""))
        overall_acc.append(is_ok)
        cat = g.get("category", "table")
        by_cat.setdefault(cat, []).append(is_ok)

    n = max(1, len(gold_qa))
    return {
        "num_questions": len(gold_qa),
        f"recall_at_{k}": round(sum(recalls) / n * 100, 2),
        "overall_accuracy": round(sum(overall_acc) / n * 100, 2),
        "accuracy_by_category": {
            c: round(sum(v) / len(v) * 100, 2) if v else 0.0 for c, v in by_cat.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate downstream fire compliance RAG gain")
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    pred = json.loads(args.pred.read_text(encoding="utf-8"))
    metrics = evaluate_downstream_rag(gold, pred, k=args.k)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if args.out:
        args.out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
