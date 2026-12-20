#!/usr/bin/env python3
"""Random protocol (20 seeds x 10 positives/category) for Bonsai 2 2B zero-shot outputs.

Compares image-only, Jev, Bonsai alone, image+Bonsai fusions, and Bonsai with a per-category threshold
picked on the TRAINING items of each seed (10 positives + negatives), not on the test set.
Output: data/report_bonsai2_random.md
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from eval_d1 import load_jsonl_map
from eval_fusion import COLL_CATEGORIES, calc_f1, compute_fusion_preds, open_temp_db
from evaluate import predict_logreg, train_logreg

THRESHOLDS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def best_threshold(scores: list[float], truth: list[bool]) -> float:
    best, best_f1 = 0.5, -1.0
    for th in THRESHOLDS:
        f1 = calc_f1([s >= th for s in scores], truth)
        if f1 > best_f1 + 1e-9:
            best, best_f1 = th, f1
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bonsai", type=Path, default=SCRIPT_DIR / "data/bonsai2_image_only.jsonl")
    ap.add_argument("--db", type=Path, default=SCRIPT_DIR / "data/device/sift_database")
    ap.add_argument("--labels", type=Path, default=SCRIPT_DIR / "data/labels.jsonl")
    ap.add_argument("--coll-jev", type=Path, default=SCRIPT_DIR / "data/coll_jev_rapidocr.jsonl")
    ap.add_argument("--report", type=Path, default=SCRIPT_DIR / "data/report_bonsai2_random.md")
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()

    con, tmpdir = open_temp_db(args.db)
    try:
        rows = con.execute("SELECT id, displayName, embedding FROM screenshots WHERE embedding IS NOT NULL").fetchall()
    finally:
        con.close()
        shutil.rmtree(tmpdir, ignore_errors=True)
    X = {r[1]: np.frombuffer(r[2], dtype="<f4") for r in rows}

    ref = load_jsonl_map(args.labels)
    jev = load_jsonl_map(args.coll_jev)
    bon = load_jsonl_map(args.bonsai)
    pool = sorted(f for f in X if f in ref and f in jev and f in bon)
    print(f"pool={len(pool)}")

    def pb(f: str, c: str) -> float:
        return float(bon[f]["coll"][c])

    def pj(f: str, c: str):
        p = jev[f].get("p")
        return float(p[c]) if p is not None and c in p else None

    methods = ["image", "jev", "image+jev (or)", "bonsai (0.5)", "bonsai (train-tuned th)",
              "image+bonsai (mean)", "image+bonsai (or)", "image+bonsai (band)"]
    cat_f1 = {m: {c: [] for c in COLL_CATEGORIES} for m in methods}
    macro = {m: [] for m in methods}
    ncoll = {m: [] for m in methods}

    for s in range(args.seeds):
        rng = random.Random(s)
        pos = {c: set(rng.sample(sorted(f for f in pool if c in ref[f]["labels"]), 10)) for c in COLL_CATEGORIES}
        all_pos = set().union(*pos.values())
        test = sorted(f for f in pool if f not in all_pos)
        A = np.stack([X[f] for f in test])
        preds = {m: {} for m in methods}
        for c in COLL_CATEGORIES:
            others = set().union(*(v for k, v in pos.items() if k != c)) - pos[c]
            bg = rng.sample(sorted(set(pool) - pos[c]), 50)
            neg = sorted(others | set(bg))
            Xt = np.stack([X[f] for f in sorted(pos[c])] + [X[f] for f in neg])
            y = np.array([1.0] * len(pos[c]) + [0.0] * len(neg))
            p_img = predict_logreg(A, train_logreg(Xt, y, lam=1.0))
            truth = [c in ref[f]["labels"] for f in test]
            p_b = [pb(f, c) for f in test]
            p_j = [pj(f, c) for f in test]
            # threshold chosen from training items only
            train_files = sorted(pos[c]) + neg
            train_truth = [True] * len(pos[c]) + [c in ref[f]["labels"] for f in neg]
            th = best_threshold([pb(f, c) for f in train_files], train_truth)
            preds["image"][c] = compute_fusion_preds("image", p_img, p_j)
            preds["jev"][c] = compute_fusion_preds("jev", p_img, p_j)
            preds["image+jev (or)"][c] = compute_fusion_preds("or", p_img, p_j)
            preds["bonsai (0.5)"][c] = compute_fusion_preds("jev", p_img, p_b)
            preds["bonsai (train-tuned th)"][c] = [v >= th for v in p_b]
            preds["image+bonsai (mean)"][c] = compute_fusion_preds("mean", p_img, p_b)
            preds["image+bonsai (or)"][c] = compute_fusion_preds("or", p_img, p_b)
            preds["image+bonsai (band)"][c] = compute_fusion_preds("band", p_img, p_b)
            for m in methods:
                cat_f1[m][c].append(calc_f1(preds[m][c], truth))
        for m in methods:
            macro[m].append(float(np.mean([cat_f1[m][c][-1] for c in COLL_CATEGORIES])))
            ncoll[m].append(float(np.mean([sum(preds[m][c][i] for c in COLL_CATEGORIES) for i in range(len(test))])))

    lines = [f"# Bonsai 2 2B random protocol ({args.seeds} seeds x 10 positives/category, pool {len(pool)})", "",
             "| Method | Macro F1 | " + " | ".join(c.capitalize() for c in COLL_CATEGORIES) + " | Colls/screen |",
             "|" + "---|" * (len(COLL_CATEGORIES) + 3)]
    for m in methods:
        cats = " | ".join(f"{np.mean(cat_f1[m][c]):.3f}" for c in COLL_CATEGORIES)
        lines.append(f"| {m} | {np.mean(macro[m]):.3f} ± {np.std(macro[m], ddof=1):.3f} | {cats} | {np.mean(ncoll[m]):.2f} |")
        print(lines[-1])
    args.report.write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
