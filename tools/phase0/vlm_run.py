#!/usr/bin/env python3
"""Zero-shot screenshot decider for small vision-language models on a local llama-server.

This is the generalised form of ``bonsai_run.py``. It keeps the same output format and
default behaviour, but adds the checks needed for models with hybrid thinking and
different Yes/No tokenisations (LFM3-VL, LFM3-Omni).

For each screenshot it asks the 5 collection + 4 junk yes/no statements (same wording as
Jev/d1) and reads P(yes) from the first answer token's logprobs. Thinking is disabled via
``chat_template_kwargs``; the server should also be started with ``--reasoning off``.

Modes: image_only | image_ocr | ocr_only. Output matches d1_run.py:
  {"file","coll":{cat:p},"junk":{tag:p},"seconds","n_image_tokens","truncated"}

The ``n_image_tokens`` field is the prompt token count reported by llama-server, matching
the existing Bonsai/d1 runs. Use ``--probe`` to inspect the first answer token and the
image/text prompt split without writing an output file.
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
COMPACT = False
IMAGE_LAST = False
NO_GRAMMAR = False
TOPLP = int(__import__("os").environ.get("VLM_TOPLP", "20"))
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


def _answer_kind(token: str) -> str | None:
    """Maps a token to 'yes'/'no' ignoring case and surrounding whitespace/punctuation."""
    t = token.strip().strip(".:,;\"'`").lower()
    if t == "yes":
        return "yes"
    if t == "no":
        return "no"
    return None


def _prob_yes(top_logprobs: list[dict]) -> float:
    py = sum(math.exp(t["logprob"]) for t in top_logprobs if _answer_kind(t["token"]) == "yes")
    pn = sum(math.exp(t["logprob"]) for t in top_logprobs if _answer_kind(t["token"]) == "no")
    return py / (py + pn) if py + pn > 0 else 0.0


def _chat_payload(data_uri: str | None, text: str, system: str, **extra) -> dict:
    content: list[dict] = []
    img = [{"type": "image_url", "image_url": {"url": data_uri}}] if data_uri else []
    # IMAGE_LAST puts the (identical) question text first so llama-server can reuse its cached prefix.
    content = ([{"type": "text", "text": text}] + img) if IMAGE_LAST else (img + [{"type": "text", "text": text}])
    payload = {
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
        "temperature": 0,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    payload.update(extra)
    return payload


def ask(url: str, data_uri: str | None, ocr: str, statement: str,
        timeout: float = 300.0, debug: bool = False) -> tuple[float, int]:
    text = ""
    if ocr:
        text += f"Text read from the screenshot:\n{ocr}\n\n"
    text += f"Statement: {statement}\nIs the statement true? Answer Yes or No."
    out = post(url + "/v1/chat/completions", _chat_payload(
        data_uri, text, SYSTEM, max_tokens=1, logprobs=True, top_logprobs=TOPLP,
    ), timeout=timeout)
    toks = out["choices"][0]["logprobs"]["content"]
    if not toks:
        raise RuntimeError(f"no answer token: {out}")
    first = toks[0]["token"]
    if _answer_kind(first) is None:
        print(f"WARNING: first answer token is not Yes/No: {first!r} (full: {toks[:3]!r})", file=sys.stderr)
    if debug:
        print(f"DEBUG first={first!r} top={[(t['token'], round(t['logprob'], 3)) for t in toks[0]['top_logprobs'][:6]]}", file=sys.stderr)
    p = _prob_yes(toks[0]["top_logprobs"])
    return p, out.get("usage", {}).get("prompt_tokens", 0)


def ask_all(url: str, data_uri: str | None, ocr: str,
            timeout: float = 300.0, debug: bool = False,
            max_tokens: int = 120) -> tuple[dict[str, float], int]:
    """One request, nine constrained answers; P(yes) read from each answer token's logprobs."""
    text = f"Text read from the screenshot:\n{ocr}\n\n" if ocr else ""
    if COMPACT:
        # Same statements, numbered; the answer is 9 bare Yes/No lines in order (~18 tokens instead of ~40).
        text += "For each numbered statement about this screenshot answer Yes or No, one answer per line, in order.\n"
        text += "\n".join(f"{i}. {v}" for i, v in enumerate(QUESTIONS.values(), 1))
        grammar = "root ::= " + ' "\\n" '.join("ans" for _ in QUESTIONS) + '\nans ::= "Yes" | "No"\n'
    else:
        text += "For each statement about this screenshot answer Yes or No, one line per key as `key: Yes` or `key: No`.\n"
        text += "\n".join(f"{k}: {v}" for k, v in QUESTIONS.items())
        grammar = "root ::= " + ' "\\n" '.join(f'"{k}: " ans' for k in QUESTIONS) + '\nans ::= "Yes" | "No"\n'
    out = post(url + "/v1/chat/completions", _chat_payload(
        data_uri, text, SYSTEM_ALL, max_tokens=max_tokens, logprobs=True,
        top_logprobs=TOPLP, **({} if NO_GRAMMAR else {"grammar": grammar}),
    ), timeout=timeout)
    toks = out["choices"][0]["logprobs"]["content"]
    probs: dict[str, float] = {}
    keys = iter(QUESTIONS)
    answer_tokens = []
    acc = ""  # text since the previous answer; without a grammar the key is read from it
    for t in toks:
        kind = _answer_kind(t["token"])
        if kind is None:
            acc += t["token"]
            continue
        k = None
        if NO_GRAMMAR and not COMPACT:
            line = acc.strip().splitlines()[-1] if acc.strip() else ""
            k = next((q for q in QUESTIONS if q in line and q not in probs), None)
        if k is None:
            k = next((q for q in keys if q not in probs), None)
        acc = ""
        if k is None:
            break
        answer_tokens.append(t["token"])
        probs[k] = _prob_yes(t["top_logprobs"])
    if debug:
        print(f"DEBUG content={out['choices'][0]['message']['content']!r}", file=sys.stderr)
        print(f"DEBUG answer_tokens={answer_tokens!r}", file=sys.stderr)
    missing = [k for k in QUESTIONS if k not in probs]
    if missing:
        print(f"WARNING: missing answers for {missing}; got tokens {answer_tokens!r}", file=sys.stderr)
        for k in missing:
            probs[k] = 0.5
    return probs, out.get("usage", {}).get("prompt_tokens", 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["image_only", "image_ocr", "ocr_only"])
    ap.add_argument("--url", default="http://127.0.0.1:8089")
    ap.add_argument("--output", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--file-list", default=None)
    ap.add_argument("--per-question", action="store_true")
    ap.add_argument("--coll-statements", default=None,
                    help="JSON {category: full statement}; replaces the hand-written collection statements")
    ap.add_argument("--max-side", type=int, default=768)
    ap.add_argument("--screenshots-dir", default="data/screenshots")
    ap.add_argument("--input-ocr", default="data/ocr_rapidocr.jsonl")
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--image-last", action="store_true", help="question text before the image (prefix caching)")
    ap.add_argument("--no-grammar", action="store_true", help="unconstrained answer (llama-server grammar sampling halves generation speed)")
    ap.add_argument("--compact", action="store_true", help="numbered statements, bare Yes/No lines (fewer output tokens)")
    ap.add_argument("--probe", action="store_true",
                    help="Print the first answer token/logprobs for the first file and exit")
    args = ap.parse_args()
    global COMPACT, IMAGE_LAST, NO_GRAMMAR
    NO_GRAMMAR = args.no_grammar
    COMPACT = args.compact
    IMAGE_LAST = args.image_last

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
    if not files:
        print("no files", file=sys.stderr)
        return 1

    if args.probe:
        f = files[0]
        uri = None if args.mode == "ocr_only" else encode_image(Path(args.screenshots_dir) / f, args.max_side)
        text = "" if args.mode == "image_only" else preprocess_ocr_text(ocr.get(f, ""), None, 300)
        probs, ntok = ask_all(args.url, uri, text, timeout=args.timeout, debug=True,
                              max_tokens=args.max_tokens)
        print(json.dumps({"file": f, "prompt_tokens": ntok, "probs": probs}, indent=2))
        return 0

    if not args.output:
        ap.error("--output is required unless --probe is used")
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
                    probs[k], ntok = ask(args.url, uri, text, stmt, timeout=args.timeout, debug=args.debug)
            else:
                probs, ntok = ask_all(args.url, uri, text, timeout=args.timeout,
                                      debug=args.debug, max_tokens=args.max_tokens)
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
