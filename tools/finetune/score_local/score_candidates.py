#!/usr/bin/env python
"""Score fine-tuned OmniDeBERTa ONNX image encoders with the Sift Phase 0 collection protocols.

Run with the Phase 0 venv, e.g.:
  systemd-run --user --scope -q -p MemoryMax=5G \
    /home/peexr/Work/Sift/tools/phase0/.venv/bin/python score_candidates.py \
    --models stock=models/vision_model_quantized.onnx c3=models/c3.onnx:36x16:ocr
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import json
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PHASE0 = HERE.parents[1] / "phase0"
DATA = PHASE0 / "data"
sys.path.insert(0, str(PHASE0))
from evaluate import predict_logreg, train_logreg  # noqa: E402

HF = "https://huggingface.co/knowledgator/OmniDeBERTa-300M-A115M-Embedder/resolve/main/"
STOCK_URL = HF + "onnx/vision_model_quantized.onnx"
STOCK_PATH = HERE / "models" / "vision_model_quantized.onnx"
TOK_URL = HF + "tokenizer.json"
TOK_PATH = HERE / "models" / "tokenizer.json"
CATS = ["tweets", "chats", "memes", "animals", "study"]
MAX_OCR_TOKENS = 256


def download(url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url} -> {dest}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)


def read_files() -> list[str]:
    return [l.strip() for l in (DATA / "files.txt").read_text().splitlines() if l.strip()]


def load_ocr() -> dict[str, str]:
    d = json.load(gzip.open(DATA / "sift-backup-2026-10-11.json.gz"))
    return {s["displayName"]: re.sub(r"\s+", " ", s.get("ocrText") or "").strip() for s in d["screenshots"]}


def parse_model(spec: str):
    """NAME=PATH[:GRIDxGRID][:ocr]  (path may not contain ':')."""
    name, rest = spec.split("=", 1)
    parts = rest.split(":")
    path, rows, cols, ocr = parts[0], 16, 16, False
    for p in parts[1:]:
        if p == "ocr":
            ocr = True
        elif re.fullmatch(r"\d+x\d+", p):
            rows, cols = map(int, p.split("x"))
        else:
            raise SystemExit(f"bad model option {p!r} in {spec!r}")
    return name, Path(path), rows, cols, ocr


def preprocess(path: Path, rows: int, cols: int) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB").resize((cols * 16, rows * 16), Image.LANCZOS)
        x = np.asarray(im, dtype=np.float32)
    x = (x / 255.0 - 0.5) / 0.5
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def build_ids(rows: int, cols: int, ocr_ids: list[int]) -> np.ndarray:
    ids = [1, 128009, 128001] + [128011] * (rows * cols) + [128002] + ocr_ids + [2]
    return np.asarray([ids], dtype=np.int64)


class Embedder:
    def __init__(self, path: Path, rows: int, cols: int, use_ocr: bool, threads: int):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.rows, self.cols, self.use_ocr = rows, cols, use_ocr
        self.tok = None
        if use_ocr:
            from tokenizers import Tokenizer
            download(TOK_URL, TOK_PATH)
            self.tok = Tokenizer.from_file(str(TOK_PATH))

    def embed(self, img_path: Path, ocr_text: str = "") -> tuple[np.ndarray, float]:
        ocr_ids: list[int] = []
        if self.use_ocr and ocr_text:
            ocr_ids = self.tok.encode(ocr_text, add_special_tokens=False).ids[:MAX_OCR_TOKENS]
        pv = preprocess(img_path, self.rows, self.cols)
        ids = build_ids(self.rows, self.cols, ocr_ids)
        feeds = {"input_ids": ids, "attention_mask": np.ones_like(ids), "pixel_values": pv}
        t = time.perf_counter()
        out = self.sess.run(["sentence_embedding"], feeds)[0]
        dt = time.perf_counter() - t
        v = np.asarray(out, dtype=np.float64).reshape(-1)
        return v / np.linalg.norm(v), dt


def trunc128(full: np.ndarray) -> np.ndarray:
    t = full[..., :128]
    return t / np.linalg.norm(t, axis=-1, keepdims=True)


def embed_model(name, path, rows, cols, ocr, files, ocr_map, threads, force):
    cache = HERE / "cache" / f"{name}.npz"
    if cache.exists() and not force:
        print(f"[{name}] cache hit {cache}", flush=True)
        return dict(np.load(cache, allow_pickle=False))
    if not path.exists():
        raise SystemExit(f"[{name}] model file missing: {path}")
    emb = Embedder(path, rows, cols, ocr, threads)
    full = np.zeros((len(files), 768), dtype=np.float32)
    secs = np.zeros(len(files), dtype=np.float32)
    for i, f in enumerate(files):
        full[i], secs[i] = emb.embed(DATA / "screenshots" / f, ocr_map.get(f, ""))
        if (i + 1) % 100 == 0 or i + 1 == len(files):
            print(f"[{name}] {i + 1}/{len(files)}  median {np.median(secs[:i + 1]):.3f}s/img", flush=True)
    cache.parent.mkdir(exist_ok=True)
    res = {"files": np.array(files), "full": full, "trunc128": trunc128(full).astype(np.float32), "seconds": secs}
    np.savez(cache, **res)
    return res


# ---------------------------------------------------------------- scoring
def f1_from(pred: np.ndarray, truth: np.ndarray) -> float:
    tp = float(np.sum(pred & truth)); fp = float(np.sum(pred & ~truth)); fn = float(np.sum(~pred & truth))
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0


def fit_predict(X, pos, neg, test_idx):
    idx = pos + neg
    y = np.array([1] * len(pos) + [0] * len(neg))
    theta = train_logreg(X[idx], y, lam=1.0)
    return predict_logreg(X[test_idx], theta) >= 0.5


def negatives(rng_seed, cat, pos_by_cat, all_idx):
    pos = set(pos_by_cat[cat])
    others = [i for c in CATS if c != cat for i in pos_by_cat[c] if i not in pos]
    pool = [i for i in all_idx if i not in pos]
    rnd = random.Random(rng_seed).sample(pool, 50)
    return list(dict.fromkeys(others + rnd))


class Protocols:
    def __init__(self, files):
        self.files = files
        self.ix = {f: i for i, f in enumerate(files)}
        self.labels = {}
        for l in open(DATA / "labels.jsonl"):
            r = json.loads(l)
            if r["file"] in self.ix:
                self.labels[r["file"]] = set(r["labels"])
        g4 = {json.loads(l)["file"] for l in open(DATA / "labels_gemma4.jsonl")}
        ex = json.load(open(DATA / "device_examples.json"))
        self.dev_pos = {c: [self.ix[f] for f in ex[c]] for c in CATS}
        ex_all = {i for v in self.dev_pos.values() for i in v}
        self.dev_test = [self.ix[f] for f in self.labels if f in g4 and self.ix[f] not in ex_all]
        self.all_idx = list(range(len(files)))
        self.lab_idx = [self.ix[f] for f in self.labels]
        self.cat_truth = {c: np.array([c in self.labels[files[i]] for i in self.dev_test]) for c in CATS}

    def device(self, X):
        f1 = {}
        for c in CATS:
            neg = negatives(1, c, self.dev_pos, self.all_idx)
            pred = fit_predict(X, self.dev_pos[c], neg, self.dev_test)
            f1[c] = f1_from(pred, self.cat_truth[c])
        return f1, float(np.mean(list(f1.values())))

    def random(self, X, seeds=20):
        macros = []
        by_cat = {c: [i for i in self.lab_idx if c in self.labels[self.files[i]]] for c in CATS}
        for s in range(seeds):
            rnd = random.Random(1000 + s)
            pos = {c: rnd.sample(by_cat[c], 10) for c in CATS}
            used = {i for v in pos.values() for i in v}
            test = [i for i in self.lab_idx if i not in used]
            f = []
            for c in CATS:
                neg = negatives(s, c, pos, self.all_idx)
                pred = fit_predict(X, pos[c], neg, test)
                truth = np.array([c in self.labels[self.files[i]] for i in test])
                f.append(f1_from(pred, truth))
            macros.append(np.mean(f))
        return float(np.mean(macros)), float(np.std(macros))


def select_rows(src_files, files, arr):
    pos = {f: i for i, f in enumerate(src_files.tolist())}
    return arr[[pos[f] for f in files]]


def selftest(threads):
    download(STOCK_URL, STOCK_PATH)
    files = read_files()[:3]
    emb = Embedder(STOCK_PATH, 16, 16, False, threads)
    vs = []
    for f in files:
        v, dt = emb.embed(DATA / "screenshots" / f)
        vs.append(v)
        print(f, f"{dt:.3f}s", "first8:", np.round(v[:8], 5).tolist(), "norm", round(float(np.linalg.norm(v)), 6))
    v2, _ = emb.embed(DATA / "screenshots" / files[0])
    same = float(vs[0] @ v2)
    diff = [float(vs[0] @ vs[1]), float(vs[0] @ vs[2]), float(vs[1] @ vs[2])]
    print("cos(same,same) =", same, " cos(different) =", [round(d, 4) for d in diff])
    ok = abs(same - 1.0) < 1e-6 and all(d < 0.99 for d in diff)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[], help="NAME=PATH[:RxC][:ocr]")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    if a.selftest:
        return selftest(a.threads)
    specs = [parse_model(m) for m in a.models]
    if any(n == "stock" for n, *_ in specs):
        download(STOCK_URL, STOCK_PATH)
    files = read_files()
    ocr_map = load_ocr()
    gem = np.load(DATA / "emb_litert_140.npz", allow_pickle=False)
    gem128 = select_rows(gem["files"], files, gem["trunc128"]).astype(np.float64)
    proto = Protocols(files)
    print(f"device test n={len(proto.dev_test)}, labelled n={len(proto.lab_idx)}", flush=True)

    rows = []

    def add(label, X, secs):
        f1, macro = proto.device(X)
        rm, rs = proto.random(X, a.seeds)
        rows.append((label, macro, f1, rm, rs, secs))
        print(f"  {label}: device {macro:.3f} random {rm:.3f}±{rs:.3f}", flush=True)

    add("EmbeddingGemma 2 (app, 128-d)", gem128, None)
    for name, path, r, c, ocr in specs:
        res = embed_model(name, path, r, c, ocr, files, ocr_map, a.threads, a.force)
        secs = float(np.median(res["seconds"]))
        cf = res["files"]
        full = select_rows(cf, files, res["full"]).astype(np.float64)
        t128 = select_rows(cf, files, res["trunc128"]).astype(np.float64)
        add(f"{name} 128-d", t128, secs)
        add(f"{name} 768-d", full, secs)
        add(f"{name} 128-d + EmbeddingGemma 2 128-d", np.hstack([t128, gem128]), secs)

    hdr = "| Model | Device macro | " + " | ".join(CATS) + " | Random mean±std | Median s/img |"
    lines = [hdr, "|" + "---|" * (len(CATS) + 4)]
    for label, macro, f1, rm, rs, secs in rows:
        lines.append(f"| {label} | {macro:.3f} | " + " | ".join(f"{f1[c]:.3f}" for c in CATS)
                     + f" | {rm:.3f} ± {rs:.3f} | {'-' if secs is None else format(secs, '.3f')} |")
    table = "\n".join(lines)
    out = f"# Candidate scores ({datetime.date.today()})\n\nDevice test n={len(proto.dev_test)}; random protocol {a.seeds} seeds.\n\n{table}\n"
    (HERE / "results.md").write_text(out)
    print("\n" + out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
