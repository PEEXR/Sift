"""Score "fast embedder first, small VLM only when unsure" combinations on the 962 vivo screenshots.

Base classifier: per-collection L2 logistic regression on an embedder's 128-d vectors (device protocol:
the vivo's 10 examples per collection; test = labelled screenshots not used as examples).
VLM: zero-shot P(yes) per collection from tools/phase0 vlm_run-style jsonl files.

For each (base, VLM) pair it reports macro-F1 for: base alone, VLM alone, "or", "mean", and "band"
(ask the VLM only when the base probability is in [lo, hi); otherwise keep the base decision), plus the
share of screenshots that needed at least one VLM call (= cost).

Usage: combo.py --base omni=PATH.npz --base eg2=PATH.npz --vlm visionpsy2=PATH.jsonl ...
"""
import argparse, json, random
from pathlib import Path
import numpy as np, sys

P0 = Path("/home/peexr/Work/Sift/tools/phase0")
sys.path.insert(0, str(P0))
from evaluate import train_logreg, predict_logreg

CATS = ["tweets", "chats", "memes", "animals", "study"]
ref = {d["file"]: set(d["labels"]) for d in map(json.loads, open(P0 / "data/labels.jsonl"))}
gem = {json.loads(l)["file"] for l in open(P0 / "data/labels_gemma4.jsonl")}
ex = {c: v for c, v in json.load(open(P0 / "data/device_examples.json")).items() if c in CATS}


def f1(p, y):
    tp = int((p & y).sum()); fp = int((p & ~y).sum()); fn = int((~p & y).sum())
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def base_probs(npz):
    d = np.load(npz)
    X = {f: v for f, v in zip(d["files"], d["trunc128"])}
    allex = set().union(*map(set, ex.values()))
    test = [f for f in sorted(X) if f in ref and f in gem and f not in allex]
    files = sorted(X); A = np.stack([X[f] for f in test]); P = {}
    for c in CATS:
        pos = ex[c]
        others = set().union(*(set(ex[k]) for k in CATS if k != c)) - set(pos)
        bg = random.Random(1).sample(sorted(set(files) - set(pos)), 50)
        neg = sorted(others | set(bg))
        Xt = np.stack([X[f] for f in pos] + [X[f] for f in neg]); y = np.array([1.0] * len(pos) + [0.0] * len(neg))
        P[c] = predict_logreg(A, train_logreg(Xt, y, lam=1.0))
    return test, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", action="append", required=True)
    ap.add_argument("--vlm", action="append", required=True)
    a = ap.parse_args()
    vlms = {}
    for spec in a.vlm:
        n, p = spec.split("=")
        recs = {r["file"]: r for r in map(json.loads, open(p))}
        vlms[n] = recs
    budgets = [0.1, 0.2, 0.3, 0.5]
    print("| Base | VLM | base alone | VLM alone | or | mean | " + " | ".join(f"ask {int(b*100)}% → F1" for b in budgets) + " | VLM s/img |")
    print("|" + "---|" * (6 + len(budgets) + 1))
    for bspec in a.base:
        bn, bp = bspec.split("=")
        test, P = base_probs(bp)
        for vn, recs in vlms.items():
            ok = [i for i, f in enumerate(test) if f in recs]
            if len(ok) < len(test):
                print(f"(note: {vn} covers {len(ok)}/{len(test)} test screenshots; scoring on the overlap)")
            T = [test[i] for i in ok]
            Y = {c: np.array([c in ref[f] for f in T]) for c in CATS}
            pb = {c: P[c][ok] for c in CATS}
            pv = {c: np.array([recs[f]["coll"][c] for f in T]) for c in CATS}
            def macro(pred):
                return np.mean([f1(pred[c], Y[c]) for c in CATS])
            row = [macro({c: pb[c] >= 0.5 for c in CATS}), macro({c: pv[c] >= 0.5 for c in CATS}),
                   macro({c: np.maximum(pb[c], pv[c]) >= 0.5 for c in CATS}),
                   macro({c: (pb[c] + pv[c]) / 2 >= 0.5 for c in CATS})]
            # Uncertainty per decision = |p - 0.5| in units of that category's spread; a screenshot's
            # uncertainty is its least certain category. Ask the VLM for the most uncertain screenshots.
            z = np.stack([np.abs(pb[c] - 0.5) / (np.std(pb[c]) + 1e-9) for c in CATS])  # (5, n)
            unsure = z.min(axis=0)
            order = np.argsort(unsure)
            cells = []
            for b in budgets:
                k = int(round(b * len(T)))
                asked = np.zeros(len(T), bool); asked[order[:k]] = True
                # for asked screenshots, the VLM decides (its zero-shot answer), others keep the base decision
                pred = {c: np.where(asked, pv[c] >= 0.5, pb[c] >= 0.5) for c in CATS}
                cells.append(f"{macro(pred):.3f}")
            secs = np.median([recs[f]["seconds"] for f in T])
            print(f"| {bn} | {vn} | " + " | ".join(f"{x:.3f}" for x in row) + " | " + " | ".join(cells) + f" | {secs:.2f} |")


if __name__ == "__main__":
    main()
