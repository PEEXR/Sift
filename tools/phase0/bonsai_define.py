#!/usr/bin/env python3
"""Let Bonsai 2 2B write each collection's definition from what the user gave it on the vivo:
the collection name, the typed description and the ~10 MANUAL example screenshots.

1. Describe each example screenshot in one line.
2. From name + description + those lines, write one "This screenshot is ..." statement.

Output: data/bonsai2_generated_definitions.json {category: statement} (+ captions in *_captions.json)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from bonsai_run import encode_image, post
from eval_fusion import COL_TO_CAT, open_temp_db


def chat(url: str, content: list[dict] | str, max_tokens: int) -> str:
    out = post(url + "/v1/chat/completions", {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
    })
    return out["choices"][0]["message"]["content"].strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8089")
    ap.add_argument("--db", type=Path, default=SCRIPT_DIR / "data/device/sift_database")
    ap.add_argument("--screenshots-dir", type=Path, default=SCRIPT_DIR / "data/screenshots")
    ap.add_argument("--output", type=Path, default=SCRIPT_DIR / "data/bonsai2_generated_definitions.json")
    args = ap.parse_args()

    con, tmp = open_temp_db(args.db)
    try:
        colls = con.execute("SELECT id, name, description FROM collections").fetchall()
        ex = con.execute(
            "SELECT sc.collectionId, s.displayName FROM screenshot_collections sc "
            "JOIN screenshots s ON s.id = sc.screenshotId WHERE sc.source = 'MANUAL'"
        ).fetchall()
    finally:
        con.close()
        shutil.rmtree(tmp, ignore_errors=True)

    defs, captions = {}, {}
    for cid, name, desc in colls:
        cat = COL_TO_CAT.get(name)
        if cat is None:
            continue
        files = sorted(f for c, f in ex if c == cid and (args.screenshots_dir / f).exists())
        lines = []
        for f in files:
            uri = encode_image(args.screenshots_dir / f, 768)
            lines.append(chat(args.url, [
                {"type": "image_url", "image_url": {"url": uri}},
                {"type": "text", "text": "Describe what kind of screenshot this is in one short sentence "
                                         "(type of app or content, main subject). No details about specific text."},
            ], 60))
        captions[cat] = lines
        prompt = (
            f'A user made a photo-gallery collection named "{name}" and described it as "{desc}". '
            f"They picked these example screenshots for it:\n" + "\n".join(f"- {l}" for l in lines) +
            "\n\nWrite ONE sentence that defines which screenshots belong in this collection, general enough to "
            "cover new screenshots of the same kind, not just these examples. Start with \"This screenshot\"."
        )
        defs[cat] = chat(args.url, prompt, 80).splitlines()[0].strip()
        print(f"[{cat}] {len(files)} examples -> {defs[cat]}", flush=True)

    args.output.write_text(json.dumps(defs, indent=1))
    args.output.with_name(args.output.stem + "_captions.json").write_text(json.dumps(captions, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
