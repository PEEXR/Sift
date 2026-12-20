"""v3 `real` stage: standalone real photos/documents plus split-exclusive photo pools for embedding.

Re-uses RealSourceHarvester (licence-verified fetchers). The v2 photo pool is copied once into
`<out>/.cache/photo_pool` so photos already sourced are not downloaded again; new standalone items are
drawn from items not in that pool. Records go to `parts/real.jsonl`, images to `images/rXXXXXX.jpg`.
"""

from __future__ import annotations

import json
import logging
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

import real_sources
from config import assign_split
from quality import low_info_reason, record_drop
from real_sources import FetchedItem, RealSourceHarvester
from v3_common import (
    HashIndex,
    LowDiskError,
    append_jsonl,
    check_disk,
    dhash64,
    keep_existing,
    read_jsonl,
)

logger = logging.getLogger("real_v3")

V2_POOL = Path(__file__).resolve().parent / "data" / "v2" / ".cache" / "photo_pool"

# (wikimedia category, tags, pool category, standalone limit)
WM_STANDALONE: list[tuple[str, list[str], str, int]] = [
    ("Category:Kittens", ["animal"], "animal", 110),
    ("Category:Dogs", ["animal"], "animal", 90),
    ("Category:Cats", ["animal"], "animal", 70),
    ("Category:Pets", ["animal"], "animal", 50),
    ("Category:Dogs_in_snow", ["animal", "nature"], "animal", 40),
    ("Category:Horses", ["animal"], "animal", 30),
    ("Category:Rabbits", ["animal"], "animal", 30),
    ("Category:Birds_in_flight", ["animal", "nature"], "animal", 40),
    ("Category:Desserts", ["food"], "food", 50),
    ("Category:Salads", ["food"], "food", 40),
    ("Category:Cakes", ["food"], "food", 30),
    ("Category:Fruits", ["food"], "food", 30),
    ("Category:Mountains", ["nature"], "nature", 55),
    ("Category:Forests", ["nature"], "nature", 45),
    ("Category:Beaches", ["nature", "travel"], "nature", 45),
    ("Category:Sunsets", ["nature"], "nature", 45),
    ("Category:Waterfalls", ["nature"], "nature", 30),
    ("Category:Selfies", ["people"], "people", 40),
    ("Category:Portrait_photographs", ["people"], "people", 35),
    ("Category:Thumbs_up", ["people"], "reaction", 25),
    ("Category:Basketball", ["sports"], "sports", 30),
    ("Category:Football", ["sports"], "sports", 30),
    ("Category:Bicycles", ["sports"], "sports", 25),
    ("Category:Tennis", ["sports"], "sports", 15),
    ("Category:Handwriting", ["handwritten_notes", "study_notes"], "handwritten_notes", 55),
    ("Category:Whiteboards", ["study_notes", "handwritten_notes"], "handwritten_notes", 40),
    ("Category:Blackboards", ["study_notes", "handwritten_notes"], "handwritten_notes", 30),
    ("Category:Notebooks", ["study_notes", "handwritten_notes"], "handwritten_notes", 30),
    ("Category:Textbooks", ["study_notes"], "handwritten_notes", 30),
    ("Category:Chemistry_diagrams", ["study_notes", "charts"], "charts", 25),
    ("Category:Line_charts", ["charts", "finance"], "charts", 40),
    ("Category:Bar_charts", ["charts", "finance"], "charts", 30),
]

# pool-only (embedded photos): (wikimedia category, tags, pool category, count)
WM_POOL_ONLY: list[tuple[str, list[str], str, int]] = [
    ("Category:Kittens", [], "animal", 70),
    ("Category:Dogs", [], "animal", 60),
    ("Category:Puppies", [], "animal", 40),
    ("Category:Horses", [], "animal", 25),
    ("Category:Facial_expressions", [], "reaction", 50),
    ("Category:Laughing", [], "reaction", 45),
    ("Category:Shrugging", [], "reaction", 30),
    ("Category:Thumbs_up", [], "reaction", 30),
    ("Category:People_with_smartphones", [], "reaction", 30),
    ("Category:Smartphones", [], "objects", 40),
    ("Category:Laptops", [], "objects", 35),
    ("Category:Coffee_cups", [], "objects", 35),
    ("Category:Keyboards", [], "objects", 25),
    ("Category:Desks", [], "objects", 35),
    ("Category:Books", [], "objects", 45),
    ("Category:Signs", [], "objects", 35),
    ("Category:Posters", [], "objects", 25),
    ("Category:Mountains", [], "nature", 40),
    ("Category:Lakes", [], "nature", 40),
    ("Category:Forests", [], "nature", 30),
    ("Category:Sunsets", [], "nature", 30),
    ("Category:Street_food", [], "food", 35),
    ("Category:Sushi", [], "food", 30),
    ("Category:Pasta", [], "food", 30),
    ("Category:Coffee", [], "food", 30),
    ("Category:Burgers", [], "food", 25),
    ("Category:Quality_images_of_people", [], "people", 50),
    ("Category:Selfies", [], "people", 30),
    ("Category:Basketball", [], "sports", 25),
    ("Category:Football", [], "sports", 25),
    ("Category:Tennis", [], "sports", 15),
    # held-out pools (recipes / food photos are embedded only in held-out renders)
    ("Category:Cakes", [], "heldout_food", 40),
    ("Category:Pastries", [], "heldout_food", 30),
    ("Category:Desserts", [], "heldout_food", 40),
    ("Category:Pasta", [], "heldout_food", 20),
]


def _fix_path(item: FetchedItem) -> FetchedItem:
    """With force_jpeg the harvester writes `.jpg` even when it asked for `.png`."""
    if not item.image_path.exists():
        alt = item.image_path.with_suffix(".jpg")
        if alt.exists():
            item.image_path = alt
    return item


def _seed_pool(out_dir: Path) -> None:
    for name in ("wikipedia_ccbysa.json", "oasst1_apache2.json", "quotes_pd.json"):
        src_f = V2_POOL.parent / name
        dst_f = out_dir / ".cache" / name
        if src_f.exists() and not dst_f.exists():
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dst_f)
    dst = out_dir / ".cache" / "photo_pool"
    if dst.exists() and any(dst.iterdir()):
        return
    if not V2_POOL.exists():
        return
    logger.info("Seeding photo pool from v2 (%s)", V2_POOL)
    shutil.copytree(V2_POOL, dst, dirs_exist_ok=True)


class RealState:
    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.parts = out_dir / "parts" / "real.jsonl"
        self.records = keep_existing(read_jsonl(self.parts), out_dir)
        self.hashes = HashIndex(threshold=3)
        self.max_id = 0
        self.counts: Counter[str] = Counter()
        for r in self.records:
            self.counts[r["source"]] += 1
            if r.get("phash"):
                self.hashes.add(int(r["phash"], 16))
            if r["id"][1:].isdigit():
                self.max_id = max(self.max_id, int(r["id"][1:]))
        self.dir = out_dir / "images"
        self.dir.mkdir(parents=True, exist_ok=True)

    def next_id(self) -> str:
        self.max_id += 1
        return f"r{self.max_id:06d}"

    def take(self, harvester: RealSourceHarvester, items: list[FetchedItem]) -> int:
        n = 0
        for item in items:
            _fix_path(item)
            try:
                with Image.open(item.image_path) as im:
                    im.load()
                    why = low_info_reason(im)
                    h = dhash64(im)
            except Exception:
                item.image_path.unlink(missing_ok=True)
                continue
            if why or self.hashes.is_dup(h):
                record_drop(item.source)
                item.image_path.unlink(missing_ok=True)
                continue
            split = assign_split(item.tags)
            rec: dict[str, Any] = {
                "id": item.image_path.stem,
                "path": item.image_path.relative_to(self.out_dir).as_posix(),
                "split": split,
                "kind": "real",
                "source": item.source,
                "source_url": item.source_url,
                "license": item.license,
                "tags": item.tags,
                "known_text": None,
                "seed_description": None,
                "width": item.width,
                "height": item.height,
                "phash": f"{h:016x}",
            }
            harvester.register_real_item(item.source_url, split)
            append_jsonl(self.parts, rec)
            self.records.append(rec)
            self.hashes.add(h)
            self.counts[item.source] += 1
            n += 1
        return n


def run_real_stage(out_dir: Path, seed: int, scale: float = 1.0) -> None:
    real_sources.SAVE_PROFILE.update({"force_jpeg": True, "quality": 88, "max_side": 1600})
    _seed_pool(out_dir)
    cache = out_dir / ".cache"
    harvester = RealSourceHarvester(cache_dir=cache, seed=seed + 11)
    state = RealState(out_dir)
    harvester.register_existing_records(state.records)
    images_dir = state.dir

    def s(n: int) -> int:
        return max(1, round(n * scale))

    def stop_ok() -> bool:
        try:
            check_disk()
            return True
        except LowDiskError as exc:
            logger.error("STOP: %s", exc)
            return False

    prog_path = out_dir / "parts" / "real_progress.json"
    try:
        done_steps: set[str] = set(json.loads(prog_path.read_text()))
    except Exception:
        done_steps = set()

    def mark(step: str) -> None:
        done_steps.add(step)
        prog_path.parent.mkdir(parents=True, exist_ok=True)
        prog_path.write_text(json.dumps(sorted(done_steps)))

    def run(name: str, target: int, fn, **kw: Any) -> None:
        if name in done_steps:
            return
        need = target - state.counts[name]
        if need <= 0:
            mark(name)
            return
        if not stop_ok():
            return
        logger.info("fetch %s: need %d", name, need)
        got = state.take(harvester, fn(images_dir, need, state.next_id, **kw))
        logger.info("  %s: +%d (total %d)", name, got, state.counts[name])
        mark(name)

    run("oxford_pet", s(420), harvester.fetch_oxford_pet, pool_extra=s(180))
    run("doclaynet", s(380), harvester.fetch_doclaynet)
    run("nasa_images", s(55), harvester.fetch_nasa_space, pool_extra=s(60))
    run("openfoodfacts", s(55), harvester.fetch_openfoodfacts, pool_extra=s(60))
    run("websight", s(60), harvester.fetch_websight, allow_heldout=False)
    run("arxiv_ccby", s(90), harvester.fetch_arxiv_ccby, space_mode=False)

    for cat, tags, pool_cat, limit in WM_STANDALONE:
        step = f"wm_standalone:{cat}"
        if step in done_steps:
            continue
        if not stop_ok():
            break
        lim = s(limit)
        logger.info("wikimedia standalone %s (limit %d)", cat, lim)
        items = harvester.fetch_wikimedia_commons(images_dir, [(cat, tags, pool_cat, lim)], state.next_id, pool_only=False)
        got = state.take(harvester, items)
        logger.info("  %s: +%d", cat, got)
        mark(step)

    for cat, tags, pool_cat, lim in WM_POOL_ONLY:
        step = f"wm_pool:{cat}:{pool_cat}"
        if step in done_steps:
            continue
        if not stop_ok():
            break
        logger.info("pool %s -> %s (+%d)", cat, pool_cat, s(lim))
        harvester.fetch_wikimedia_commons(None, [(cat, tags, pool_cat, s(lim))], None, pool_only=True)
        mark(step)

    sizes = {k: len(v) for k, v in harvester.photo_pool.items()}
    logger.info("real stage done: standalone %s; pool sizes %s", dict(state.counts), sizes)
