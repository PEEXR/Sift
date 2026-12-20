#!/usr/bin/env python3
"""Zero-shot Ternary-Bonsai-2-2B (Qwen3.5 VLM, GGUF) decider via a local llama-server.

For each screenshot asks the 5 collection + 4 junk yes/no statements (same wording as Jev/d1) and
reads P(yes) from the first generated token's logprobs (Yes vs No), thinking disabled.

Modes: image_only | image_ocr | ocr_only. Output matches d1_run.py:
  {"file","coll":{cat:p},"junk":{tag:p},"seconds","n_image_tokens","truncated"}
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from jev_collections import COLLECTION_STATEMENTS
from junk_common import JUNK_STATEMENTS, preprocess_ocr_text

QUESTIONS = {**COLLECTION_STATEMENTS, **JUNK_STATEMENTS}
COLL = list(COLLECTION_STATEMENTS)
SYSTEM_ALL = "You are a careful screenshot classifier. Judge each statement independently."
SYSTEM = "You are a careful screenshot classifier. Answer with exactly one word: Yes or No."


def post(url: str, payload: dict, timeout: float = 300.0) -> dict:
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def encode_image(path: Path, max_side: int) -> str:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = max_side / max(w, h)
    if s < 1:
        img = img.resize((round(w * s), round(h * s)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def ask(url: str, data_uri: str | None, ocr: str, statement: str, timeout: float = 300.0) -> tuple[float, int]:
    content: list[dict] = []
    if data_uri:
        content.append({"type": "image_url", "image_url": {"url": data_uri}})
    text = ""
    if ocr:
        text += f"Text read from the screenshot:\n{ocr}\n\n"
    text += f"Statement: {statement}\nIs the statement true? Answer Yes or No."
    content.append({"type": "text", "text": text})
    out = post(url + "/v1/chat/completions", {
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
        "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 20,
        "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False},
    }, timeout=timeout)
    tops = out["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    yes = [math.exp(t["logprob"]) for t in tops if t["token"].strip().lower() == "yes"]
    no = [math.exp(t["logprob"]) for t in tops if t["token"].strip().lower() == "no"]
    py, pn = sum(yes), sum(no)
    p = py / (py + pn) if py + pn > 0 else 0.0
    return p, out.get("usage", {}).get("prompt_tokens", 0)


def ask_all(url: str, data_uri: str | None, ocr: str, timeout: float = 300.0) -> tuple[dict[str, float], int]:
    """One request, nine constrained answers; P(yes) read from each answer token's logprobs."""
    content: list[dict] = []
    if data_uri:
        content.append({"type": "image_url", "image_url": {"url": data_uri}})
    text = f"Text read from the screenshot:\n{ocr}\n\n" if ocr else ""
    text += "For each statement about this screenshot answer Yes or No, one line per key as `key: Yes` or `key: No`.\n"
    text += "\n".join(f"{k}: {v}" for k, v in QUESTIONS.items())
    grammar = "root ::= " + ' "\\n" '.join(f'"{k}: " ans' for k in QUESTIONS) + '\nans ::= "Yes" | "No"\n'
    out = post(url + "/v1/chat/completions", {
        "messages": [{"role": "system", "content": SYSTEM_ALL}, {"role": "user", "content": content + [{"type": "text", "text": text}]}],
        "max_tokens": 120, "temperature": 0, "logprobs": True, "top_logprobs": 20, "grammar": grammar,
        "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False},
    }, timeout=timeout)
    toks = out["choices"][0]["logprobs"]["content"]
    probs: dict[str, float] = {}
    keys = iter(QUESTIONS)
    for t in toks:
        if t["token"].strip() in ("Yes", "No"):
            py = sum(math.exp(x["logprob"]) for x in t["top_logprobs"] if x["token"].strip() == "Yes")
            pn = sum(math.exp(x["logprob"]) for x in t["top_logprobs"] if x["token"].strip() == "No")
            k = next(keys, None)
            if k:
                probs[k] = py / (py + pn) if py + pn else 0.0
    return probs, out.get("usage", {}).get("prompt_tokens", 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["image_only", "image_ocr", "ocr_only"])
    ap.add_argument("--url", default="http://127.0.0.1:8089")
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--file-list", default=None)
    ap.add_argument("--per-question", action="store_true")
    ap.add_argument("--coll-statements", default=None,
                    help="JSON {category: full statement}; replaces the hand-written collection statements")
    ap.add_argument("--max-side", type=int, default=768)
    ap.add_argument("--timeout", type=float, default=300.0,
                    help="per-request HTTP timeout in seconds (raise for slow phone CPUs)")
    ap.add_argument("--screenshots-dir", default="data/screenshots")
    ap.add_argument("--input-ocr", default="data/ocr_rapidocr.jsonl")
    args = ap.parse_args()

    if args.coll_statements:
        QUESTIONS.update(json.loads(Path(args.coll_statements).read_text()))

    ocr = {}
    for line in Path(args.input_ocr).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            ocr[r["file"]] = r.get("text", "")
    files = (Path(args.file_list).read_text().split() if args.file_list else list(ocr))
    if args.limit:
        files = files[: args.limit]

    out_path = Path(args.output)
    done = set()
    if out_path.exists():
        done = {json.loads(l)["file"] for l in out_path.read_text().splitlines() if l.strip()}
    with out_path.open("a") as fh:
        for i, f in enumerate(files):
            if f in done:
                continue
            uri = None if args.mode == "ocr_only" else encode_image(Path(args.screenshots_dir) / f, args.max_side)
            text = "" if args.mode == "image_only" else preprocess_ocr_text(ocr.get(f, ""), None, 300)
            t0 = time.time()
            probs, ntok = {}, 0
            if args.per_question:
                for k, stmt in QUESTIONS.items():
                    probs[k], ntok = ask(args.url, uri, text, stmt, args.timeout)
            else:
                probs, ntok = ask_all(args.url, uri, text, args.timeout)
            rec = {"file": f, "coll": {k: probs[k] for k in COLL},
                   "junk": {k: v for k, v in probs.items() if k not in COLL},
                   "seconds": round(time.time() - t0, 4), "n_image_tokens": ntok, "truncated": False}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if i % 20 == 0:
                print(i, f, rec["seconds"], ntok, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
