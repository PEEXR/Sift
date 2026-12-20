"""Dataset v3 builder (separate entry point; v2 stays reproducible via build_dataset.py).

Stages (each resumable, writing part files under <out>/parts/):
  app       real Android app screens (AndroidControl, RICO-Screen2Words, AitW)
  real      standalone real photos/documents + photo pools for embedding
  render    rendered phone screenshots (Playwright)
  assemble  merge parts, stratified val split, invariants, reports (manifest.jsonl, stats.md, sources.md)
  ocr       RapidOCR text for every image -> ocr.jsonl (separate, skippable)

Wrap heavy runs in:  systemd-run --user --scope -q -p MemoryMax=5G python build_v3.py --stage ...
"""

from __future__ import annotations

import argparse
import logging
import resource
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
for _n in ("httpx", "httpx2", "httpcore", "urllib3", "huggingface_hub", "fsspec"):
    logging.getLogger(_n).setLevel(logging.WARNING)
logger = logging.getLogger("build_v3")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build dataset v3")
    ap.add_argument("--stage", required=True, choices=["app", "real", "render", "assemble", "ocr", "all"])
    ap.add_argument("--out", type=Path, default=Path("tools/finetune/data/v3"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.0, help="Scale all targets (e.g. 0.02 for a smoke test)")
    ap.add_argument("--ocr-limit", type=int, default=None)
    ap.add_argument("--ocr-workers", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    stages = ["app", "real", "render", "assemble"] if args.stage == "all" else [args.stage]  # `all` skips ocr (separate, optional)
    for stage in stages:
        if stage == "app":
            from app_sources_v3 import run_app_stage

            run_app_stage(args.out, args.seed, args.scale)
        elif stage == "real":
            from real_stage_v3 import run_real_stage

            run_real_stage(args.out, args.seed, args.scale)
        elif stage == "render":
            from render_stage_v3 import run_render_stage

            run_render_stage(args.out, args.seed, args.scale)
        elif stage == "assemble":
            from assemble_v3 import run_assemble

            run_assemble(args.out, args.seed)
        elif stage == "ocr":
            from ocr_v3 import run_ocr

            run_ocr(args.out, limit=args.ocr_limit, workers=args.ocr_workers)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    logger.info("Peak RSS (self): %.0f MiB", rss)


if __name__ == "__main__":
    main()
