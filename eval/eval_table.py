"""FireTable-Bench evaluation harness: continuation merge P/R/F1, metadata EM/F1, TEDS, and LCS threshold sweep."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
import pylcs


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", "", (s or "").strip())


def char_f1(pred: str, gold: str) -> float:
    p = normalize_text(pred)
    g = normalize_text(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    lcs = pylcs.lcs_sequence_length(p, g)
    prec = lcs / len(p)
    rec = lcs / len(g)
    return 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)


def lcs_similarity(s1: str, s2: str) -> float:
    a, b = normalize_text(s1), normalize_text(s2)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return pylcs.lcs_sequence_length(a, b) / max(len(a), len(b))


def _table_to_token_seq(table_html: str, include_text: bool = True) -> list[str]:
    """Flatten HTML table DOM into structural + cell-content tokens for fast TEDS approximation."""
    soup = BeautifulSoup(table_html or "", "html.parser")
    tokens: list[str] = []
    for tr in soup.find_all("tr"):
        tokens.append("<tr>")
        for cell in tr.find_all(["th", "td"], recursive=False):
            tag = cell.name
            rs = cell.get("rowspan", "1")
            cs = cell.get("colspan", "1")
            tokens.append(f"<{tag}:r{rs}c{cs}>")
            if include_text:
                tokens.append(normalize_text(cell.get_text()))
            tokens.append(f"</{tag}>")
        tokens.append("</tr>")
    return tokens


def compute_teds(pred_html: str, gold_html: str, structure_only: bool = False) -> float:
    """Compute normalized tree/DOM edit similarity in [0, 1]."""
    a = _table_to_token_seq(pred_html, include_text=not structure_only)
    b = _table_to_token_seq(gold_html, include_text=not structure_only)
    n, m = len(a), len(b)
    if n == 0 and m == 0:
        return 1.0
    if n == 0 or m == 0:
        return 0.0
    # Standard Levenshtein edit distance over token sequences (fast O(nm))
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    dist = prev[m]
    return max(0.0, 1.0 - dist / max(n, m))


def compute_merge_prf(pred_pairs: set[tuple[int, int]], gold_pairs: set[tuple[int, int]]) -> dict[str, float]:
    tp = len(pred_pairs & gold_pairs)
    fp = len(pred_pairs - gold_pairs)
    fn = len(gold_pairs - pred_pairs)
    p = tp / (tp + fp) if (tp + fp) else (1.0 if not gold_pairs else 0.0)
    r = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 0.0 if (p + r) == 0 else 2 * p * r / (p + r)
    return {"precision": round(p * 100, 2), "recall": round(r * 100, 2), "f1": round(f1 * 100, 2)}


def evaluate_table_predictions(gold_items: list[dict[str, Any]], pred_items: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Evaluate predicted tables against FireTable-Bench annotations.
    Each item has: id, merge_pairs (list of [i,j]), table_index, table_name, notes, html.
    """
    pred_map = {item["id"]: item for item in pred_items}
    gold_pairs: set[tuple[int, int]] = set()
    pred_pairs: set[tuple[int, int]] = set()

    meta_f1s, note_f1s, teds_scores, struct_teds_scores = [], [], [], []
    for idx, g in enumerate(gold_items):
        gid = g["id"]
        p = pred_map.get(gid, {})
        for a, b in g.get("merge_pairs", []):
            gold_pairs.add((idx * 10000 + int(a), idx * 10000 + int(b)))
        for a, b in p.get("merge_pairs", []):
            pred_pairs.add((idx * 10000 + int(a), idx * 10000 + int(b)))

        g_meta = f"{g.get('table_index', '')}{g.get('table_name', '')}"
        p_meta = f"{p.get('table_index', '')}{p.get('table_name', '')}"
        meta_f1s.append(char_f1(p_meta, g_meta))
        note_f1s.append(char_f1(p.get("notes", ""), g.get("notes", "")))
        teds_scores.append(compute_teds(p.get("html", ""), g.get("html", ""), structure_only=False))
        struct_teds_scores.append(compute_teds(p.get("html", ""), g.get("html", ""), structure_only=True))

    merge_metrics = compute_merge_prf(pred_pairs, gold_pairs)
    n = max(1, len(gold_items))
    return {
        "num_samples": len(gold_items),
        "merge_precision": merge_metrics["precision"],
        "merge_recall": merge_metrics["recall"],
        "merge_f1": merge_metrics["f1"],
        "meta_f1": round(sum(meta_f1s) / n * 100, 2),
        "notes_f1": round(sum(note_f1s) / n * 100, 2),
        "teds": round(sum(teds_scores) / n * 100, 2),
        "teds_structure": round(sum(struct_teds_scores) / n * 100, 2),
    }


def sweep_lcs_thresholds(
    header_pairs: list[dict[str, Any]],
    thresholds: tuple[float, ...] = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00),
) -> list[dict[str, Any]]:
    """
    Sweep LCS threshold tau on candidate adjacent table header pairs.
    Each entry: {"header1": str, "header2": str, "is_continuation": bool, "has_repeat_header": bool}
    """
    results = []
    for tau in thresholds:
        tp = fp = fn = llm_fallback = 0
        for item in header_pairs:
            sim = lcs_similarity(item["header1"], item["header2"])
            gold = bool(item["is_continuation"])
            if sim >= tau:
                pred = True
            else:
                llm_fallback += 1
                pred = False  # Pure LCS decision without Level-4 LLM
            if pred and gold:
                tp += 1
            elif pred and not gold:
                fp += 1
            elif not pred and gold:
                fn += 1
        p = tp / (tp + fp) if (tp + fp) else 1.0
        r = tp / (tp + fn) if (tp + fn) else 1.0
        f1 = 0.0 if (p + r) == 0 else 2 * p * r / (p + r)
        results.append(
            {
                "tau": tau,
                "precision": round(p * 100, 2),
                "recall": round(r * 100, 2),
                "f1": round(f1 * 100, 2),
                "llm_fallback_rate": round(llm_fallback / max(1, len(header_pairs)) * 100, 2),
            }
        )
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate FireTable-Bench predictions")
    parser.add_argument("--gold", type=Path, required=True, help="Path to FireTable-Bench gold JSON")
    parser.add_argument("--pred", type=Path, required=True, help="Path to model predictions JSON")
    parser.add_argument("--out", type=Path, default=None, help="Optional output metrics JSON path")
    args = parser.parse_args()

    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    pred = json.loads(args.pred.read_text(encoding="utf-8"))
    metrics = evaluate_table_predictions(gold, pred)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if args.out:
        args.out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
