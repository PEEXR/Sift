"""v3 `ocr` stage: real OCR (RapidOCR / PP-OCR mobile, CPU) for EVERY image, rendered ones included.

Output `<out>/ocr.jsonl`, one line per image, same schema `kaggle/sift_train.py` writes in its own ocr stage:
    {"id": ..., "ocr_text": "<lines joined top-to-bottom, left-to-right with \\n>", "source": "rapidocr"}
Resumable (skips ids already present). The text is NOT derived from `known_text`; the manifest keeps
`known_text` separately.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from v3_common import read_jsonl

logger = logging.getLogger("ocr_v3")
_ENGINE: Any = None


def _init() -> None:
    global _ENGINE
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    from rapidocr_onnxruntime import RapidOCR

    _ENGINE = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)


def reading_order(items: list[Any]) -> str:
    """Join detections top-to-bottom, left-to-right (rows by vertical centre), one detection per line."""
    boxes = []
    for box, text, _score in items:
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        h = max(ys) - min(ys)
        boxes.append(((min(ys) + max(ys)) / 2.0, min(xs), max(h, 1.0), str(text).strip()))
    boxes = [b for b in boxes if b[3]]
    if not boxes:
        return ""
    boxes.sort(key=lambda b: b[0])
    rows: list[list[tuple[float, float, float, str]]] = []
    for b in boxes:
        if rows and abs(b[0] - rows[-1][-1][0]) <= 0.6 * max(b[2], rows[-1][-1][2]):
            rows[-1].append(b)
        else:
            rows.append([b])
    out: list[str] = []
    for row in rows:
        out += [b[3] for b in sorted(row, key=lambda b: b[1])]
    return "\n".join(out)


def _run(path: str) -> str:
    try:
        res, _ = _ENGINE(path)
        return reading_order(res or [])
    except Exception as exc:  # keep going; empty text is a valid answer
        print(f"[ocr] failed {path}: {exc}", flush=True)
        return ""


def run_ocr(out_dir: Path, limit: int | None = None, workers: int = 4) -> None:
    manifest = read_jsonl(out_dir / "manifest.jsonl") or []
    if not manifest:
        for name in ("app", "real", "rendered"):
            manifest += read_jsonl(out_dir / "parts" / f"{name}.jsonl")
    out_path = out_dir / "ocr.jsonl"
    done = {r["id"] for r in read_jsonl(out_path)}
    todo = [r for r in manifest if r["id"] not in done]
    if limit:
        todo = todo[:limit]
    logger.info("ocr: %d total, %d done, %d todo, %d workers", len(manifest), len(done), len(todo), workers)
    if not todo:
        return
    t0 = time.monotonic()
    paths = [str(out_dir / r["path"]) for r in todo]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init) as ex, out_path.open("a", encoding="utf-8") as f:
        for i, (rec, text) in enumerate(zip(todo, ex.map(_run, paths, chunksize=2)), 1):
            f.write(json.dumps({"id": rec["id"], "ocr_text": text, "source": "rapidocr"}, ensure_ascii=False) + "\n")
            if i % 100 == 0 or i == len(todo):
                f.flush()
                dt = time.monotonic() - t0
                logger.info("ocr %d/%d (%.2f img/s, eta %.0f min)", i, len(todo), i / dt, (len(todo) - i) / (i / dt) / 60)
    logger.info("ocr done in %.1f min", (time.monotonic() - t0) / 60)
