#!/usr/bin/env python3
"""Prepare inputs for sift-sys1: questions JSON (same statements and system prompt as vlm_run.py
--per-question) and screenshots resized exactly like vlm_run.encode_image (long side <= max_side,
JPEG q90), plus a name<TAB>path list.

usage: prep.py OUT_DIR [--max-side 768] [--limit N]
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

from PIL import Image

P0 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P0))
import vlm_run  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--max-side", type=int, default=768)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--screenshots-dir", type=Path, default=P0 / "data/screenshots")
    ap.add_argument("--input-ocr", type=Path, default=P0 / "data/ocr_rapidocr.jsonl")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = a.out_dir / f"img{a.max_side}"
    img_dir.mkdir(exist_ok=True)
    (a.out_dir / "questions.json").write_text(json.dumps({
        "system": vlm_run.SYSTEM,
        "coll": vlm_run.COLL,
        "questions": [[k, v] for k, v in vlm_run.QUESTIONS.items()],
    }, indent=1))
    files = [json.loads(l)["file"] for l in a.input_ocr.read_text().splitlines() if l.strip()]
    if a.limit:
        files = files[: a.limit]
    lines = []
    for f in files:
        dst = img_dir / (Path(f).stem + ".jpg")
        if not dst.exists():
            img = Image.open(a.screenshots_dir / f).convert("RGB")
            w, h = img.size
            s = a.max_side / max(w, h)
            if s < 1:
                img = img.resize((round(w * s), round(h * s)), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=90)
            dst.write_bytes(buf.getvalue())
        lines.append(f"{f}\t{dst}")
    (a.out_dir / f"list{a.max_side}.txt").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} screenshots -> {img_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
