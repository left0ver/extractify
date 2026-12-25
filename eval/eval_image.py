"""FireFig-Bench evaluation harness: subfigure mIoU, decorative filter P/R, fig metadata F1, and context coverage."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pylcs


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", "", (s or "").strip())


def char_f1(pred: str, gold: str) -> float:
    p, g = normalize_text(pred), normalize_text(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    lcs = pylcs.lcs_sequence_length(p, g)
    prec, rec = lcs / len(p), lcs / len(g)
    return 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)


def bbox_iou(box_a: list[float], box_b: list[float]) -> float:
    if len(box_a) != 4 or len(box_b) != 4:
        return 0.0
    ix0 = max(box_a[0], box_b[0])
    iy0 = max(box_a[1], box_b[1])
    ix1 = min(box_a[2], box_b[2])
    iy1 = min(box_a[3], box_b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return 0.0 if union <= 0 else inter / union


def context_keyword_coverage(context_text: str, required_keywords: list[str]) -> float:
    if not required_keywords:
        return 1.0
    norm_ctx = normalize_text(context_text)
    hit = sum(1 for kw in required_keywords if normalize_text(kw) in norm_ctx)
    return hit / len(required_keywords)


def evaluate_figure_predictions(gold_items: list[dict[str, Any]], pred_items: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Evaluate predictions against FireFig-Bench.
    Gold schema:
      id, is_valid_engineering_fig (bool), is_multi_subfigure (bool),
      bbox ([x0,y0,x1,y1]), fig_number, fig_name, required_context_keywords ([str]).
    Pred schema:
      id, kept (bool), bbox, fig_number, fig_name, context_text, image_summary, image_desc.
    """
    pred_map = {item["id"]: item for item in pred_items}
    valid_tp = valid_fp = valid_fn = noise_tn = noise_total = 0
    ious, multi_complete, meta_f1s, ctx_covs = [], [], [], []

    for g in gold_items:
        p = pred_map.get(g["id"], {"kept": False})
        is_valid = bool(g.get("is_valid_engineering_fig", True))
        kept = bool(p.get("kept", False))

        if is_valid:
            if kept:
                valid_tp += 1
            else:
                valid_fn += 1
            iou = bbox_iou(p.get("bbox", []), g.get("bbox", [])) if kept else 0.0
            ious.append(iou)
            if g.get("is_multi_subfigure", False):
                multi_complete.append(1.0 if iou >= 0.75 else 0.0)
            g_meta = f"{g.get('fig_number', '')}{g.get('fig_name', '')}"
            p_meta = f"{p.get('fig_number', '')}{p.get('fig_name', '')}" if kept else ""
            meta_f1s.append(char_f1(p_meta, g_meta))
            ctx_covs.append(
                context_keyword_coverage(p.get("context_text", "") if kept else "", g.get("required_context_keywords", []))
            )
        else:
            noise_total += 1
            if kept:
                valid_fp += 1
            else:
                noise_tn += 1

    valid_recall = valid_tp / (valid_tp + valid_fn) if (valid_tp + valid_fn) else 1.0
    noise_filter_rate = noise_tn / noise_total if noise_total else 1.0
    n_valid = max(1, len(ious))
    return {
        "num_total": len(gold_items),
        "num_valid_figs": len(ious),
        "num_noise_figs": noise_total,
        "valid_fig_recall": round(valid_recall * 100, 2),
        "noise_filter_rate": round(noise_filter_rate * 100, 2),
        "mean_iou": round(sum(ious) / n_valid, 4),
        "multi_subfigure_complete_rate": round(
            (sum(multi_complete) / len(multi_complete) * 100) if multi_complete else 0.0, 2
        ),
        "fig_meta_f1": round(sum(meta_f1s) / n_valid * 100, 2),
        "context_coverage": round(sum(ctx_covs) / n_valid * 100, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate FireFig-Bench predictions")
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    pred = json.loads(args.pred.read_text(encoding="utf-8"))
    metrics = evaluate_figure_predictions(gold, pred)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if args.out:
        args.out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
