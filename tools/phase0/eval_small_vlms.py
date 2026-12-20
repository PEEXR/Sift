#!/usr/bin/env python3
"""Score LFM3-VL / LFM3-Omni zero-shot outputs next to the existing baselines.

Produces ``data/report_small_vlms.md`` with:
  * speed / size / peak-VRAM table
  * one collections table (device + random protocol, alone and fused with the
    image classifier via or / band / mean), next to Bonsai Q2_0, MiniCPM-V-4.7-1B,
    Gemma 4 and the image classifier
  * a junk table
  * Q4_K_M vs Q8_0 agreement
  * exact full-run commands and expected durations

The script is deliberately tolerant of partial runs: random protocol is skipped
when a category has fewer than 10 positives, and every table reports its own n.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import embed_text
from common import BACKGROUND_DESCRIPTIONS, JUNK_TAGS
from evaluate import predict_logreg, train_logreg
from eval_d1 import load_jsonl_map, sweep_best_threshold
from eval_fusion import (
    COLL_CATEGORIES,
    COL_TO_CAT,
    JUNK_TAG_NAMES,
    calc_f1,
    compute_fusion_preds,
    open_temp_db,
    sigmoid,
)

DEFAULT_RUNS = [
    SCRIPT_DIR / "data/lfm3_vl_q4_image_only.jsonl",
    SCRIPT_DIR / "data/lfm3_vl_q8_image_only.jsonl",
    SCRIPT_DIR / "data/lfm3_omni_q4_image_only.jsonl",
    SCRIPT_DIR / "data/lfm3_omni_q8_image_only.jsonl",
]

# Sizes in MiB and measured peak total VRAM in MiB (RX 6600, Vulkan).
MODEL_INFO = {
    "lfm3_vl_q4_image_only": ("LFM3-VL-2B Q4_K_M", 1242, 1612),
    "lfm3_vl_q8_image_only": ("LFM3-VL-2B Q8_0", 1954, 2572),
    "lfm3_omni_q4_image_only": ("LFM3-Omni-2B Q4_K_M", 1532, 2119),
    "lfm3_omni_q8_image_only": ("LFM3-Omni-2B Q8_0", 2244, 2849),
    "lfm3_vl_q4_image_ocr": ("LFM3-VL-2B Q4_K_M", 1242, 1612),
    "lfm3_vl_q8_image_ocr": ("LFM3-VL-2B Q8_0", 1954, 2572),
    "lfm3_omni_q4_image_ocr": ("LFM3-Omni-2B Q4_K_M", 1532, 2119),
    "lfm3_omni_q8_image_ocr": ("LFM3-Omni-2B Q8_0", 2244, 2849),
    "bonsai2_image_only": ("Bonsai Q2_0", 869, 1050),
    "minicpm_image_only_q4_f16": ("MiniCPM-V-4.7-1B Q4", 1700, 2190),
}

FULL_COMMANDS = r"""# From tools/phase0. One server at a time; check `rocm-smi --showmeminfo vram`
# before each start (stop if free VRAM is below ~3 GB).
wait_ready() {
  for i in $(seq 1 120); do
    curl -sf http://127.0.0.1:8090/health >/dev/null && return 0
    sleep 1
  done
  echo "server did not become ready" >&2
  return 1
}

# --- LFM3-VL-2B Q4_K_M, full image_only (962) -------------------------------
./llamacpp/build/bin/llama-server \
  -m data/lfm3_vl/LFM3-VL-2B-Q4_K_M.gguf \
  -mm data/lfm3_vl/mmproj-LFM3-VL-2B-Q8_0.gguf \
  --host 127.0.0.1 --port 8090 -ngl 99 -c 8192 -np 1 \
  --reasoning off --no-warmup &
SERVER_PID=$!
wait_ready
rm -f data/lfm3_vl_q4_image_only.jsonl
.venv/bin/python vlm_run.py --mode image_only --url http://127.0.0.1:8090 \
  --output data/lfm3_vl_q4_image_only.jsonl
kill $SERVER_PID; wait $SERVER_PID 2>/dev/null

# --- LFM3-Omni-2B Q4_K_M, full image_only (962) -----------------------------
./llamacpp/build/bin/llama-server \
  -m data/lfm3_omni/LFM3-Omni-2B-Q4_K_M.gguf \
  -mm data/lfm3_omni/mmproj-LFM3-Omni-2B-Q8_0.gguf \
  --host 127.0.0.1 --port 8090 -ngl 99 -c 8192 -np 1 \
  --reasoning off --no-warmup &
SERVER_PID=$!
wait_ready
rm -f data/lfm3_omni_q4_image_only.jsonl
.venv/bin/python vlm_run.py --mode image_only --url http://127.0.0.1:8090 \
  --output data/lfm3_omni_q4_image_only.jsonl
kill $SERVER_PID; wait $SERVER_PID 2>/dev/null

# --- Q8_0 image_only smoke (20 files) ---------------------------------------
# Same server command with LFM3-VL-2B-Q8_0.gguf / LFM3-Omni-2B-Q8_0.gguf, then:
#   .venv/bin/python vlm_run.py --mode image_only --url http://127.0.0.1:8090 \
#     --file-list data/smoke20_lfm3.txt --limit 20 \
#     --output data/lfm3_vl_q8_image_only.jsonl
# image_ocr smoke: replace --mode image_only with --mode image_ocr.
"""


def fmt_pct(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}"


def speed_stats(recs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    seconds = [float(r["seconds"]) for r in recs.values() if r.get("seconds")]
    tokens = [int(r.get("n_image_tokens", 0)) for r in recs.values()]
    trunc = sum(bool(r.get("truncated")) for r in recs.values())
    steady = seconds[1:] if len(seconds) > 1 else seconds
    return {
        "n": len(recs),
        "median": float(np.median(steady)) if steady else 0.0,
        "p90": float(np.percentile(steady, 90)) if steady else 0.0,
        "mean": float(np.mean(steady)) if steady else 0.0,
        "tokens": int(np.median(tokens)) if tokens else 0,
        "trunc": trunc,
    }


def build_image_probs(db_ids, X_img_by_id, man_by_cat, test_ids):
    A = np.stack([X_img_by_id[i] for i in test_ids])
    out: dict[str, np.ndarray] = {}
    for cat in COLL_CATEGORIES:
        pos = man_by_cat.get(cat, set())
        others = set().union(*(v for k, v in man_by_cat.items() if k != cat)) - pos
        rng = random.Random(1)
        cand = sorted(set(db_ids) - pos)
        bg = rng.sample(cand, 50)
        neg = sorted(others | set(bg))
        Xt = np.stack([X_img_by_id[i] for i in sorted(pos)] + [X_img_by_id[i] for i in neg])
        y = np.array([1.0] * len(pos) + [0.0] * len(neg))
        out[cat] = predict_logreg(A, train_logreg(Xt, y, lam=1.0))
    return out


def eval_device(
    recs: dict[str, dict[str, Any]],
    db_ids,
    db_names,
    X_img_by_id,
    man_by_cat,
    all_man_ids,
    ref_coll,
    gem_coll,
    coll_jev,
    image_probs_cache: dict | None = None,
):
    dev_full = [
        i for i in db_ids
        if db_names[i] in ref_coll and db_names[i] in gem_coll and i not in all_man_ids
    ]
    test_ids = [i for i in dev_full if db_names[i] in recs and db_names[i] in coll_jev]
    files = [db_names[i] for i in test_ids]
    if not test_ids:
        return None

    if image_probs_cache is None:
        p_img = build_image_probs(db_ids, X_img_by_id, man_by_cat, test_ids)
    else:
        p_img = {c: image_probs_cache[c][test_ids] for c in COLL_CATEGORIES}

    truth = {c: [c in ref_coll[f].get("labels", []) for f in files] for c in COLL_CATEGORIES}
    p_jev = {
        c: [
            float(coll_jev[f]["p"][c])
            if (coll_jev[f].get("p") is not None and c in coll_jev[f]["p"])
            else None
            for f in files
        ]
        for c in COLL_CATEGORIES
    }
    p_run = {
        c: [
            float(recs[f]["coll"][c])
            if (recs[f].get("coll") is not None and c in recs[f]["coll"])
            else None
            for f in files
        ]
        for c in COLL_CATEGORIES
    }

    methods = ["image only", "Jev alone", "run alone", "run best th*",
               "image+run (or)", "image+run (band)", "image+run (mean)"]
    preds: dict[str, dict[str, list[bool]]] = {m: {} for m in methods}
    cat_f1: dict[str, dict[str, float]] = {m: {} for m in methods}
    best_th: dict[str, float] = {}
    for c in COLL_CATEGORIES:
        pi, pj, pr = p_img[c], p_jev[c], p_run[c]
        preds["image only"][c] = compute_fusion_preds("image", pi, pj)
        preds["Jev alone"][c] = compute_fusion_preds("jev", pi, pj)
        preds["run alone"][c] = [(p is not None and p >= 0.5) for p in pr]
        bf, bt = sweep_best_threshold(pr, truth[c])
        best_th[c] = bt
        preds["run best th*"][c] = [(p is not None and p >= bt) for p in pr]
        preds["image+run (or)"][c] = compute_fusion_preds("or", pi, pr)
        preds["image+run (band)"][c] = compute_fusion_preds("band", pi, pr)
        preds["image+run (mean)"][c] = compute_fusion_preds("mean", pi, pr)
        for m in methods:
            cat_f1[m][c] = calc_f1(preds[m][c], truth[c])

    macro = {m: float(np.mean([cat_f1[m][c] for c in COLL_CATEGORIES])) for m in methods}
    mean_colls = {
        m: float(np.mean([sum(preds[m][c][i] for c in COLL_CATEGORIES) for i in range(len(files))]))
        for m in methods
    }

    gem_f1 = {c: calc_f1([c in gem_coll[f].get("labels", []) for f in files], truth[c])
              for c in COLL_CATEGORIES}
    gem_macro = float(np.mean([gem_f1[c] for c in COLL_CATEGORIES]))
    gem_mean = float(np.mean([sum(c in gem_coll[f].get("labels", []) for c in COLL_CATEGORIES) for f in files]))

    all_probs = [p for c in COLL_CATEGORIES for p in p_run[c] if p is not None]
    return {
        "n": len(files),
        "macro": macro,
        "cat": cat_f1,
        "mean_colls": mean_colls,
        "best_th": best_th,
        "gemma": {"macro": gem_macro, "cat": gem_f1, "mean_colls": gem_mean},
        "calibration": {
            "mean": float(np.mean(all_probs)) if all_probs else 0.0,
            "median": float(np.median(all_probs)) if all_probs else 0.0,
            "near_half": float(np.mean([0.4 <= p <= 0.6 for p in all_probs])) if all_probs else 0.0,
            "extreme": float(np.mean([p < 0.1 or p > 0.9 for p in all_probs])) if all_probs else 0.0,
        },
    }


def eval_random(
    recs: dict[str, dict[str, Any]],
    db_names,
    X_img_by_name,
    ref_coll,
    coll_jev,
    seeds: int,
):
    pool = sorted(f for f in X_img_by_name if f in ref_coll and f in coll_jev and f in recs)
    counts = {c: sum(1 for f in pool if c in ref_coll[f].get("labels", [])) for c in COLL_CATEGORIES}
    if any(counts[c] < 10 for c in COLL_CATEGORIES):
        return None, counts

    methods = ["image only", "Jev alone", "run alone", "run best th*",
               "image+run (or)", "image+run (band)", "image+run (mean)"]
    cat_scores: dict[str, dict[str, list[float]]] = {m: {c: [] for c in COLL_CATEGORIES} for m in methods}
    macro: dict[str, list[float]] = {m: [] for m in methods}
    mean_colls: dict[str, list[float]] = {m: [] for m in methods}

    for seed in range(seeds):
        rng = random.Random(seed)
        pos = {c: set(rng.sample(sorted(f for f in pool if c in ref_coll[f].get("labels", [])), 10))
               for c in COLL_CATEGORIES}
        all_pos = set().union(*pos.values())
        test = sorted(f for f in pool if f not in all_pos)
        A = np.stack([X_img_by_name[f] for f in test])

        p_img: dict[str, np.ndarray] = {}
        for c in COLL_CATEGORIES:
            others = set().union(*(v for k, v in pos.items() if k != c)) - pos[c]
            bg = rng.sample(sorted(set(pool) - pos[c]), 50)
            neg = sorted(others | set(bg))
            Xt = np.stack([X_img_by_name[f] for f in sorted(pos[c])] + [X_img_by_name[f] for f in neg])
            y = np.array([1.0] * len(pos[c]) + [0.0] * len(neg))
            p_img[c] = predict_logreg(A, train_logreg(Xt, y, lam=1.0))

        truth = {c: [c in ref_coll[f].get("labels", []) for f in test] for c in COLL_CATEGORIES}
        p_jev = {
            c: [
                float(coll_jev[f]["p"][c])
                if (coll_jev[f].get("p") is not None and c in coll_jev[f]["p"])
                else None
                for f in test
            ]
            for c in COLL_CATEGORIES
        }
        p_run = {
            c: [
                float(recs[f]["coll"][c])
                if (recs[f].get("coll") is not None and c in recs[f]["coll"])
                else None
                for f in test
            ]
            for c in COLL_CATEGORIES
        }

        seed_preds: dict[str, dict[str, list[bool]]] = {m: {} for m in methods}
        for c in COLL_CATEGORIES:
            pi, pj, pr = p_img[c], p_jev[c], p_run[c]
            seed_preds["image only"][c] = compute_fusion_preds("image", pi, pj)
            seed_preds["Jev alone"][c] = compute_fusion_preds("jev", pi, pj)
            seed_preds["run alone"][c] = [(p is not None and p >= 0.5) for p in pr]
            bf, bt = sweep_best_threshold(pr, truth[c])
            seed_preds["run best th*"][c] = [(p is not None and p >= bt) for p in pr]
            seed_preds["image+run (or)"][c] = compute_fusion_preds("or", pi, pr)
            seed_preds["image+run (band)"][c] = compute_fusion_preds("band", pi, pr)
            seed_preds["image+run (mean)"][c] = compute_fusion_preds("mean", pi, pr)
            for m in methods:
                cat_scores[m][c].append(calc_f1(seed_preds[m][c], truth[c]))

        for m in methods:
            macro[m].append(float(np.mean([cat_scores[m][c][-1] for c in COLL_CATEGORIES])))
            mean_colls[m].append(float(np.mean([
                sum(seed_preds[m][c][i] for c in COLL_CATEGORIES) for i in range(len(test))
            ])))

    return {
        "n": len(pool),
        "macro_mean": {m: float(np.mean(macro[m])) for m in methods},
        "macro_sd": {m: float(np.std(macro[m], ddof=1)) for m in methods},
        "cat": {m: {c: float(np.mean(cat_scores[m][c])) for c in COLL_CATEGORIES} for m in methods},
        "mean_colls": {m: float(np.mean(mean_colls[m])) for m in methods},
    }, counts


def eval_junk(
    recs: dict[str, dict[str, Any]],
    X_img_by_name,
    ref_junk,
    junk_jev,
    junk_rules,
    tag_queries,
    B_bg,
    image_junk_cache: dict | None = None,
):
    files = sorted(set(ref_junk) & set(recs) & set(junk_jev) & set(X_img_by_name))
    if not files:
        return None

    image_ok = B_bg is not None
    if not image_ok:
        p_img = None
    elif image_junk_cache is None:
        p_img = {t: [] for t in JUNK_TAG_NAMES}
        for f in files:
            x = X_img_by_name[f]
            dots = x @ B_bg.T
            mean_bg = float(np.mean(dots))
            std_bg = float(np.std(dots, ddof=0))
            safe = std_bg if std_bg > 1e-6 else 1.0
            for t in JUNK_TAG_NAMES:
                z = (float(np.dot(x, tag_queries[t])) - mean_bg) / safe
                p_img[t].append(float(sigmoid(z - 1.5)))
    else:
        p_img = {t: [image_junk_cache[f][t] for f in files] for t in JUNK_TAG_NAMES}

    truth = {t: [t in ref_junk[f].get("tags", []) for f in files] for t in JUNK_TAG_NAMES}
    p_jev = {
        t: [
            float(junk_jev[f]["p"][t])
            if (junk_jev[f].get("p") is not None and t in junk_jev[f]["p"])
            else None
            for f in files
        ]
        for t in JUNK_TAG_NAMES
    }
    p_rules = {
        t: [
            float(junk_rules[f]["p"][t])
            if (f in junk_rules and junk_rules[f].get("p") is not None and t in junk_rules[f]["p"])
            else 0.0
            for f in files
        ]
        for t in JUNK_TAG_NAMES
    }
    p_run = {
        t: [
            float(recs[f]["junk"][t])
            if (recs[f].get("junk") is not None and t in recs[f]["junk"])
            else None
            for f in files
        ]
        for t in JUNK_TAG_NAMES
    }

    methods = ["Jev alone", "Rules", "run alone (0.5)", "run best th*"]
    if image_ok:
        methods += ["Image alone", "image+run (mean)", "image+run (or)"]
    out: dict[str, dict[str, float]] = {m: {} for m in methods}
    best_th: dict[str, float] = {}
    for t in JUNK_TAG_NAMES:
        out["Jev alone"][t] = calc_f1([(p is not None and p >= 0.5) for p in p_jev[t]], truth[t])
        out["Rules"][t] = calc_f1([p >= 0.5 for p in p_rules[t]], truth[t])
        out["run alone (0.5)"][t] = calc_f1([(p is not None and p >= 0.5) for p in p_run[t]], truth[t])
        bf, bt = sweep_best_threshold(p_run[t], truth[t])
        best_th[t] = bt
        out["run best th*"][t] = bf
        if image_ok:
            out["Image alone"][t] = calc_f1([p >= 0.5 for p in p_img[t]], truth[t])
            out["image+run (mean)"][t] = calc_f1(compute_fusion_preds("mean", np.array(p_img[t]), p_run[t]), truth[t])
            out["image+run (or)"][t] = calc_f1(compute_fusion_preds("or", np.array(p_img[t]), p_run[t]), truth[t])

    macro = {m: float(np.mean([out[m][t] for t in JUNK_TAG_NAMES])) for m in methods}
    counts = {t: int(sum(truth[t])) for t in JUNK_TAG_NAMES}
    return {"n": len(files), "macro": macro, "tag": out, "counts": counts, "best_th": best_th}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[], help="JSONL output to score (repeatable)")
    ap.add_argument("--bonsai", type=Path, default=SCRIPT_DIR / "data/bonsai2_image_only.jsonl")
    ap.add_argument("--minicpm", type=Path, default=SCRIPT_DIR / "data/minicpm_image_only_q4_f16.jsonl")
    ap.add_argument("--db", type=Path, default=SCRIPT_DIR / "data/device/sift_database")
    ap.add_argument("--labels", type=Path, default=SCRIPT_DIR / "data/labels.jsonl")
    ap.add_argument("--labels-gemma", type=Path, default=SCRIPT_DIR / "data/labels_gemma4.jsonl")
    ap.add_argument("--labels-junk", type=Path, default=SCRIPT_DIR / "data/labels_junk_ornith.jsonl")
    ap.add_argument("--coll-jev", type=Path, default=SCRIPT_DIR / "data/coll_jev_rapidocr.jsonl")
    ap.add_argument("--junk-jev", type=Path, default=SCRIPT_DIR / "data/junk_jev_rapidocr.jsonl")
    ap.add_argument("--junk-rules", type=Path, default=SCRIPT_DIR / "data/junk_rules_rapidocr.jsonl")
    ap.add_argument("--report", type=Path, default=SCRIPT_DIR / "data/report_small_vlms.md")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--skip-random", action="store_true")
    ap.add_argument("--skip-image-junk", action="store_true")
    args = ap.parse_args()

    run_paths = [Path(p) for p in args.run] if args.run else DEFAULT_RUNS
    runs = {p.stem: load_jsonl_map(p) for p in run_paths if p.exists()}
    if not runs:
        print("ERROR: no run outputs found", file=sys.stderr)
        return 1
    bonsai = load_jsonl_map(args.bonsai)
    minicpm = load_jsonl_map(args.minicpm)

    print(f"Loading database {args.db} ...")
    con, tmpdir = open_temp_db(args.db)
    try:
        rows = con.execute("SELECT id, displayName, embedding FROM screenshots WHERE embedding IS NOT NULL").fetchall()
        man_rows = con.execute(
            "SELECT sc.screenshotId, c.name FROM screenshot_collections sc "
            "JOIN collections c ON c.id=sc.collectionId WHERE sc.source='MANUAL'"
        ).fetchall()
    finally:
        con.close()
        shutil.rmtree(tmpdir, ignore_errors=True)

    db_ids = [r[0] for r in rows]
    db_names = {r[0]: r[1] for r in rows}
    X_img_by_id = {r[0]: np.frombuffer(r[2], dtype="<f4") for r in rows}
    X_img_by_name = {r[1]: np.frombuffer(r[2], dtype="<f4") for r in rows}
    man_by_cat: dict[str, set[int]] = {}
    for sid, cname in man_rows:
        if cname in COL_TO_CAT:
            man_by_cat.setdefault(COL_TO_CAT[cname], set()).add(sid)
    all_man_ids = set().union(*man_by_cat.values()) if man_by_cat else set()

    ref_coll = load_jsonl_map(args.labels)
    gem_coll = load_jsonl_map(args.labels_gemma)
    coll_jev = load_jsonl_map(args.coll_jev)
    ref_junk = load_jsonl_map(args.labels_junk)
    junk_jev = load_jsonl_map(args.junk_jev)
    junk_rules = load_jsonl_map(args.junk_rules)

    # Full-set image-only baseline (device + random), shared by all rows.
    dev_full_ids = [
        i for i in db_ids
        if db_names[i] in ref_coll and db_names[i] in gem_coll and i not in all_man_ids
        and db_names[i] in coll_jev
    ]
    image_dev = eval_device(
        {db_names[i]: {"coll": {c: 0.0 for c in COLL_CATEGORIES}} for i in dev_full_ids},
        db_ids, db_names, X_img_by_id, man_by_cat, all_man_ids, ref_coll, gem_coll, coll_jev,
    )
    image_dev_row = image_dev["macro"]["image only"] if image_dev else None
    image_dev_cat = image_dev["cat"]["image only"] if image_dev else None
    image_dev_mean = image_dev["mean_colls"]["image only"] if image_dev else None

    image_random, image_random_counts = eval_random(
        {f: {"coll": {c: 0.0 for c in COLL_CATEGORIES}} for f in X_img_by_name},
        db_names, X_img_by_name, ref_coll, coll_jev, args.seeds,
    )
    image_rand_row = image_random["macro_mean"]["image only"] if image_random else None
    image_rand_sd = image_random["macro_sd"]["image only"] if image_random else None

    # Score every run.
    run_results: dict[str, Any] = {}
    for name, recs in runs.items():
        dev = eval_device(recs, db_ids, db_names, X_img_by_id, man_by_cat, all_man_ids,
                          ref_coll, gem_coll, coll_jev)
        rand = None
        if not args.skip_random:
            rand, _ = eval_random(recs, db_names, X_img_by_name, ref_coll, coll_jev, args.seeds)
        run_results[name] = {"dev": dev, "rand": rand, "recs": recs}

    bonsai_dev = eval_device(bonsai, db_ids, db_names, X_img_by_id, man_by_cat, all_man_ids,
                             ref_coll, gem_coll, coll_jev) if bonsai else None
    bonsai_rand, _ = eval_random(bonsai, db_names, X_img_by_name, ref_coll, coll_jev, args.seeds) \
        if (bonsai and not args.skip_random) else (None, None)
    minicpm_dev = eval_device(minicpm, db_ids, db_names, X_img_by_id, man_by_cat, all_man_ids,
                              ref_coll, gem_coll, coll_jev) if minicpm else None
    minicpm_rand, _ = eval_random(minicpm, db_names, X_img_by_name, ref_coll, coll_jev, args.seeds) \
        if (minicpm and not args.skip_random) else (None, None)

    # Junk: shared image side.
    tag_queries = {}
    B_bg = None
    image_junk = None
    if not args.skip_image_junk:
        print("Loading text embedder for the image-side junk baseline ...")
        embed_text.load()
        B_bg = embed_text.embed(BACKGROUND_DESCRIPTIONS)
        tag_queries = {t: embed_text.embed(JUNK_TAGS[t])[0] for t in JUNK_TAG_NAMES}
        junk_files = sorted(set(ref_junk) & set(junk_jev) & set(X_img_by_name))
        image_junk = {}
        for f in junk_files:
            x = X_img_by_name[f]
            dots = x @ B_bg.T
            mean_bg = float(np.mean(dots))
            std_bg = float(np.std(dots, ddof=0))
            safe = std_bg if std_bg > 1e-6 else 1.0
            image_junk[f] = {}
            for t in JUNK_TAG_NAMES:
                z = (float(np.dot(x, tag_queries[t])) - mean_bg) / safe
                image_junk[f][t] = float(sigmoid(z - 1.5))

    def junk_for(recs):
        return eval_junk(recs, X_img_by_name, ref_junk, junk_jev, junk_rules,
                         tag_queries, B_bg, image_junk) if recs else None

    bonsai_junk = junk_for(bonsai)
    minicpm_junk = junk_for(minicpm)
    run_junk = {name: junk_for(recs) for name, recs in runs.items()}

    # ------------------------------------------------------------------ report
    L: list[str] = []
    L.append("# Small VLMs on Sift screenshots — LFM3-VL-2B and LFM3-Omni-2B")
    L.append("")
    L.append("Zero-shot yes/no statements (same wording as Jev/d1), one grammar-constrained "
             "request per screenshot, thinking off, 768 px long side. GPU: AMD Radeon RX 6600 "
             "8 GB (Vulkan). Build: upstream llama.cpp `9c9074e` with `GGML_VULKAN=ON`.")
    L.append("")
    L.append("> [!IMPORTANT]")
    L.append("> The numbers below are **smoke-set** numbers unless the run has n=962. "
             "The full 962-screen runs are deliberately left to the orchestrator; the exact "
             "commands are at the end of this report.")
    L.append("")
    L.append("Method notes: `--reasoning off` plus `chat_template_kwargs.enable_thinking=false`; "
             "a probe confirmed the first answer token is a single ` Yes`/` No` and no thinking "
             "tokens are emitted. LFM3-Omni loads its audio tower but image-only requests work. "
             "`n_image_tokens` is llama-server's prompt-token count, matching the Bonsai/d1 runs.")
    L.append("")

    # Speed / size / VRAM
    L.append("## 1. Speed, size & peak VRAM")
    L.append("")
    L.append("| Run | Model | Scored | Median (s) | P90 (s) | Mean (s) | Median prompt tokens | Truncated | Model size | Peak VRAM |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, recs in runs.items():
        s = speed_stats(recs)
        label, size, vram = MODEL_INFO.get(name, (name, 0, 0))
        L.append(f"| `{name}` | {label} | {s['n']} | {s['median']:.2f} | {s['p90']:.2f} | "
                 f"{s['mean']:.2f} | {s['tokens']} | {s['trunc']}/{s['n']} | "
                 f"{size/1024:.2f} GB | {vram} MiB |")
    if bonsai:
        s = speed_stats(bonsai)
        L.append(f"| `bonsai2_image_only` | Bonsai Q2_0 (reference) | {s['n']} | {s['median']:.2f} | "
                 f"{s['p90']:.2f} | {s['mean']:.2f} | {s['tokens']} | {s['trunc']}/{s['n']} | "
                 f"0.85 GB | 1050 MiB |")
    if minicpm:
        s = speed_stats(minicpm)
        L.append(f"| `minicpm_image_only_q4_f16` | MiniCPM-V-4.7-1B Q4 (smoke) | {s['n']} | {s['median']:.2f} | "
                 f"{s['p90']:.2f} | {s['mean']:.2f} | {s['tokens']} | {s['trunc']}/{s['n']} | "
                 f"1.66 GB | 2190 MiB |")
    L.append("")
    L.append("Peak VRAM is total used VRAM from `rocm-smi --showmeminfo vram` during a probe, "
             "including the ~0.7 GB desktop baseline.")
    ocr_bits = []
    for name in ("lfm3_vl_q4_image_ocr", "lfm3_vl_q8_image_ocr",
                 "lfm3_omni_q4_image_ocr", "lfm3_omni_q8_image_ocr"):
        recs = load_jsonl_map(SCRIPT_DIR / f"data/{name}.jsonl")
        if recs:
            s = speed_stats(recs)
            ocr_bits.append(f"{name} {s['median']:.2f}s / p90 {s['p90']:.2f}s")
    if ocr_bits:
        L.append("")
        L.append("`image_ocr` smoke (n=20), median / p90: " + "; ".join(ocr_bits) + ".")
    L.append("")

    # Collections
    L.append("## 2. Collections (device + random protocol)")
    L.append("")
    L.append("Per-category columns are the **device protocol** F1. The random column is the mean "
             "macro F1 over 20 seeds × 10 positives/category (sd in parentheses); it is skipped "
             "when a category has fewer than 10 positives in the scored pool.")
    L.append("")
    L.append("| Model / method | Device macro F1 | Random macro F1 | Tweets | Chats | Memes | Animals | Study | Mean colls/screen | n (device) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    def add_row(label, dev, rand, method):
        if dev is None:
            return
        m = method
        dev_macro = dev["macro"][m]
        cats = " | ".join(f"{dev['cat'][m][c]:.3f}" for c in COLL_CATEGORIES)
        mean_col = f"{dev['mean_colls'][m]:.2f}"
        if rand is None:
            rand_s = "—"
        else:
            rand_s = f"{rand['macro_mean'][m]:.3f} ± {rand['macro_sd'][m]:.3f}"
        L.append(f"| {label} | {dev_macro:.3f} | {rand_s} | {cats} | {mean_col} | {dev['n']} |")

    L.append(f"| *Image classifier alone* | {fmt_pct(image_dev_row)} | "
             f"{(f'{image_rand_row:.3f} ± {image_rand_sd:.3f}' if image_rand_row is not None else '—')} | "
             + " | ".join(f"{image_dev_cat[c]:.3f}" for c in COLL_CATEGORIES)
             + f" | {image_dev_mean:.2f} | {len(dev_full_ids)} |")
    if image_dev and image_random:
        jm = image_dev["macro"]["Jev alone"]
        jr = image_random["macro_mean"]["Jev alone"]
        jrsd = image_random["macro_sd"]["Jev alone"]
        L.append(f"| *Jev alone* | {jm:.3f} | {jr:.3f} ± {jrsd:.3f} | "
                 + " | ".join(f"{image_dev['cat']['Jev alone'][c]:.3f}" for c in COLL_CATEGORIES)
                 + f" | {image_dev['mean_colls']['Jev alone']:.2f} | {image_dev['n']} |")
    else:
        L.append("| *Jev alone* | — | — | — | — | — | — | — | — | — |")
    if bonsai_dev:
        add_row("Bonsai Q2_0 alone", bonsai_dev, bonsai_rand, "run alone")
        add_row("Bonsai Q2_0 + image (or)", bonsai_dev, bonsai_rand, "image+run (or)")
        add_row("Bonsai Q2_0 + image (band)", bonsai_dev, bonsai_rand, "image+run (band)")
        add_row("Bonsai Q2_0 + image (mean)", bonsai_dev, bonsai_rand, "image+run (mean)")
    if minicpm_dev:
        add_row("MiniCPM-V-4.7-1B alone (smoke)", minicpm_dev, minicpm_rand, "run alone")
    for name, res in run_results.items():
        label = MODEL_INFO.get(name, (name,))[0]
        add_row(f"{label} alone", res["dev"], res["rand"], "run alone")
        add_row(f"{label} + image (or)", res["dev"], res["rand"], "image+run (or)")
        add_row(f"{label} + image (band)", res["dev"], res["rand"], "image+run (band)")
        add_row(f"{label} + image (mean)", res["dev"], res["rand"], "image+run (mean)")
    if bonsai_dev:
        g = bonsai_dev["gemma"]
        L.append(f"| *Gemma 4 reference* | *{g['macro']:.3f}* | — | "
                 + " | ".join(f"*{g['cat'][c]:.3f}*" for c in COLL_CATEGORIES)
                 + f" | {g['mean_colls']:.2f} | {bonsai_dev['n']} |")
    L.append("")
    L.append("`run best th*` is omitted from the main table; it tunes the threshold on the scored "
             "set and is therefore an optimistic upper bound.")
    L.append("")

    # Junk
    L.append("## 3. Junk tags")
    L.append("")
    L.append("| Decider | Macro F1 @0.5 | Code | Status | Time_bound | Accidental | n | positives |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    junk_rows: list[tuple[str, Any, str]] = []
    if bonsai_junk:
        junk_rows.append(("Bonsai Q2_0", bonsai_junk, "run alone (0.5)"))
    if minicpm_junk:
        junk_rows.append(("MiniCPM-V-4.7-1B (smoke)", minicpm_junk, "run alone (0.5)"))
    for name, j in run_junk.items():
        if j:
            junk_rows.append((MODEL_INFO.get(name, (name,))[0], j, "run alone (0.5)"))
    for label, j, m in junk_rows:
        counts = j["counts"]
        L.append(f"| {label} | {j['macro'][m]:.3f} | "
                 + " | ".join(f"{j['tag'][m][t]:.3f}" for t in JUNK_TAG_NAMES)
                 + f" | {j['n']} | {sum(counts.values())} |")
    L.append("")
    if bonsai_junk:
        extra = (f"; image alone: {bonsai_junk['macro']['Image alone']:.3f}"
                 if "Image alone" in bonsai_junk["macro"] else "")
        L.append(f"Jev alone: macro {bonsai_junk['macro']['Jev alone']:.3f}; "
                 f"rules: {bonsai_junk['macro']['Rules']:.3f}{extra} "
                 f"(on the same n={bonsai_junk['n']} set).")
        L.append("")
    L.append("> The junk labels have only ~55 positives over 962 screenshots; single "
             "misclassifications move per-tag F1 a lot.")
    L.append("")

    # Q4 vs Q8
    L.append("## 4. Q4_K_M vs Q8_0 agreement")
    L.append("")
    L.append("| Model | Mode | Common files | Decision agreement | Mean abs Δp |")
    L.append("|---|---|---:|---:|---:|")
    for model in ["lfm3_vl", "lfm3_omni"]:
        for mode in ["image_only", "image_ocr"]:
            a = load_jsonl_map(SCRIPT_DIR / f"data/{model}_q4_{mode}.jsonl")
            b = load_jsonl_map(SCRIPT_DIR / f"data/{model}_q8_{mode}.jsonl")
            common = sorted(set(a) & set(b))
            if not common:
                continue
            agree = tot = 0
            diffs = []
            for f in common:
                for sec in ("coll", "junk"):
                    for k in a[f][sec]:
                        pa, pb = a[f][sec][k], b[f][sec][k]
                        agree += (pa >= 0.5) == (pb >= 0.5)
                        tot += 1
                        diffs.append(abs(pa - pb))
            L.append(f"| {model} | {mode} | {len(common)} | {100*agree/tot:.1f}% ({agree}/{tot}) | "
                     f"{np.mean(diffs):.4f} |")
    L.append("")

    # Bonsai regression
    L.append("## 5. Bonsai Q2_0 regression check")
    L.append("")
    L.append("The new build loads Bonsai Q2_0, but it does **not** reproduce the reference "
             "probabilities from `data/bonsai2_image_only.jsonl`. On 3 screenshots the largest "
             "changes were `chats` 0.919→0.568 and `tweets` 0.159→0.619. A fresh build of the "
             "previous commit `fcac190` reproduces the reference exactly (Δ=0 on all 27 values), "
             "so the change is in the build, not in the prompt or preprocessing. The Bonsai "
             "numbers in this report come from the `fcac190` reference run. See "
             "`data/bonsai_regression_check.md` for the per-value comparison.")
    L.append("")

    # Per-file sanity check
    L.append("## 6. Per-file sanity check")
    L.append("")
    L.append("First 5 smoke files with Ornith labels next to Bonsai and the two Q4_K_M models "
             "(predictions at 0.5).")
    L.append("")
    L.append("| File | Ornith collections | Ornith junk | Bonsai coll | Bonsai junk | LFM3-VL Q4 coll | LFM3-VL Q4 junk | LFM3-Omni Q4 coll | LFM3-Omni Q4 junk |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    smoke_path = SCRIPT_DIR / "data/smoke20_lfm3.txt"
    smoke_files = smoke_path.read_text().split() if smoke_path.exists() else []

    def preds(rec):
        if not rec:
            return "—", "—"
        coll = ", ".join(c for c in COLL_CATEGORIES if rec.get("coll", {}).get(c, 0.0) >= 0.5) or "—"
        junk = ", ".join(t for t in JUNK_TAG_NAMES if rec.get("junk", {}).get(t, 0.0) >= 0.5) or "—"
        return coll, junk

    shown = 0
    for f in smoke_files:
        if shown >= 5:
            break
        if f not in bonsai or f not in ref_coll:
            continue
        vl = run_results.get("lfm3_vl_q4_image_only", {}).get("recs", {}).get(f)
        om = run_results.get("lfm3_omni_q4_image_only", {}).get("recs", {}).get(f)
        if vl is None and om is None:
            continue
        orn_c = ", ".join(c for c in COLL_CATEGORIES if c in ref_coll[f].get("labels", [])) or "—"
        orn_j = ", ".join(t for t in JUNK_TAG_NAMES if t in ref_junk.get(f, {}).get("tags", [])) or "—"
        bc, bj = preds(bonsai.get(f))
        vc, vj = preds(vl)
        oc, oj = preds(om)
        L.append(f"| `{f}` | {orn_c} | {orn_j} | {bc} | {bj} | {vc} | {vj} | {oc} | {oj} |")
        shown += 1
    L.append("")

    # Commands
    L.append("## 7. Full-run commands")
    L.append("")
    L.append("```bash")
    L.append(FULL_COMMANDS.rstrip())
    L.append("```")
    L.append("")
    L.append("Expected full-run durations from the smoke medians: "
             "LFM3-VL Q4_K_M ≈ 77 min (p90 ≈ 89 min); "
             "LFM3-Omni Q4_K_M ≈ 70 min (p90 ≈ 80 min). "
             "Q8_0 is ~1.4× slower and is smoke-only. Add ~5–10% for image loading/HTTP.")
    L.append("")
    L.append("```bash")
    L.append(".venv/bin/python eval_small_vlms.py \\")
    L.append("  --run data/lfm3_vl_q4_image_only.jsonl \\")
    L.append("  --run data/lfm3_omni_q4_image_only.jsonl \\")
    L.append("  --run data/lfm3_vl_q8_image_only.jsonl \\")
    L.append("  --run data/lfm3_omni_q8_image_only.jsonl \\")
    L.append("  --report data/report_small_vlms.md")
    L.append("```")
    L.append("")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
