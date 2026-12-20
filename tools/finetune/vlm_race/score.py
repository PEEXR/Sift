"""Score VLM descriptions as collection features: embed with the app's text model (EmbeddingGemma 2 ONNX,
document prefix), then per-collection logistic regression vs Ornith labels (Phase 0 device + random protocols).

Usage: score.py NAME=desc.jsonl ...
"""
import json, random, sys
from pathlib import Path
import numpy as np

P0 = Path("/home/peexr/Work/Sift/tools/phase0")
sys.path.insert(0, str(P0))
import embed_text
from evaluate import train_logreg, predict_logreg

CATS = ["tweets", "chats", "memes", "animals", "study"]
ref = {d["file"]: set(d["labels"]) for d in map(json.loads, open(P0 / "data/labels.jsonl"))}
ex = {c: v for c, v in json.load(open(P0 / "data/device_examples.json")).items() if c in CATS}


def f1(p, y):
    tp = int((p & y).sum()); fp = int((p & ~y).sum()); fn = int((~p & y).sum())
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def run(X, pos_by_cat, test, seed):
    files = sorted(X); A = np.stack([X[f] for f in test]); out = {}
    for c in CATS:
        pos = [f for f in pos_by_cat[c] if f in X]
        others = set().union(*(set(pos_by_cat[k]) for k in CATS if k != c)) - set(pos)
        bg = random.Random(seed).sample(sorted(set(files) - set(pos)), 50)
        neg = sorted((others | set(bg)) & set(files))
        Xt = np.stack([X[f] for f in pos] + [X[f] for f in neg]); y = np.array([1.0] * len(pos) + [0.0] * len(neg))
        p = predict_logreg(A, train_logreg(Xt, y, lam=1.0))
        out[c] = f1(p >= 0.5, np.array([c in ref[f] for f in test]))
    return out


def protocols(X):
    allex = set().union(*map(set, ex.values()))
    dev = run(X, ex, [f for f in sorted(X) if f not in allex and f in ref], 1)
    files = [f for f in sorted(X) if f in ref]; ms = []
    for s in range(20):
        rng = random.Random(1000 + s)
        pos = {c: rng.sample([f for f in files if c in ref[f]], min(10, sum(c in ref[f] for f in files))) for c in CATS}
        used = set().union(*map(set, pos.values()))
        ms.append(np.mean(list(run(X, pos, [f for f in files if f not in used], s).values())))
    return dev, float(np.mean(ms)), float(np.std(ms))


def line(name, d, m, s):
    return f"{name:40} dev {np.mean(list(d.values())):.3f} " + " ".join(f"{c}:{d[c]:.2f}" for c in CATS) + f"  random {m:.3f}±{s:.3f}"


def main():
    rows = {}
    for spec in sys.argv[1:]:
        name, path = spec.split("=")
        rows[name] = {r["file"]: r for r in map(json.loads, open(path))}
    common = sorted(set.intersection(*(set(v) for v in rows.values())))
    print(f"common images: {len(common)}")
    img = np.load(P0 / "data/emb_litert_140.npz")
    imgX = {f: v for f, v in zip(img["files"], img["trunc128"]) if f in set(common)}
    print(line("reference: app image vectors (128-d)", *protocols(imgX)))
    for name, rr in rows.items():
        texts = [rr[f]["description"] or " " for f in common]
        V = embed_text.embed(texts, full=True, doc=True)
        V = V / np.linalg.norm(V, axis=1, keepdims=True)
        print(line(f"{name} descriptions (768-d)", *protocols(dict(zip(common, V)))))
        secs = np.array([rr[f]["seconds"] for f in common][5:])  # skip warm-up
        toks = [rr[f].get("usage", {}).get("completion_tokens", 0) for f in common]
        print(f"{'':40} speed median {np.median(secs):.2f}s p90 {np.percentile(secs, 90):.2f}s  mean tokens {np.mean(toks):.0f}  empty {sum(not t.strip() for t in texts)}")


if __name__ == "__main__":
    main()
