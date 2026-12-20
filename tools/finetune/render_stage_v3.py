"""v3 `render` stage: realistic rendered phone screenshots -> images/sXXXXXX.jpg + parts/rendered.jsonl."""

from __future__ import annotations

import base64
import io
import logging
import random
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

import generic_v3 as gv
import rendered_v3 as rv
from config import HELDOUT_TAGS
from quality import low_info_file, record_drop
from real_sources import RealSourceHarvester
from renderer_v3 import MobileRendererV3, finalize
from text_corpus import TextCorpus
from v3_common import LowDiskError, append_jsonl, check_disk, keep_existing, read_jsonl

logger = logging.getLogger("render_v3")
TEMPLATES = Path(__file__).resolve().parent / "templates"

# family -> share of the rendered target (non-held-out). Held-out families are planned separately.
FAMILY_PLAN: dict[str, float] = {
    "tweet": 0.185, "chat": 0.175, "meme": 0.14, "study": 0.095, "gallery": 0.015, "maps": 0.017,
    "article": 0.04, "receipt": 0.016, "ticket": 0.016, "code": 0.014, "sports": 0.014, "music": 0.016, "game": 0.011,
    "settings": 0.011, "notification": 0.013, "form": 0.013, "video": 0.017, "profile": 0.015, "charts": 0.013,
    "calendar": 0.011, "email": 0.013, "quote": 0.013, "accidental": 0.017,
}
HELDOUT_EACH = 0.038  # recipe, shopping, space each ~3.8% of rendered (~130 at full scale)
NESTED_SHARE = 0.03


def _data_uri(img: Image.Image, max_side: int = 900) -> str:
    im = img.convert("RGB")
    if max(im.size) > max_side:
        im = im.copy()
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _plan(total: int, rng: random.Random) -> list[tuple[str, bool]]:
    entries: list[tuple[str, bool]] = []
    for fam, share in FAMILY_PLAN.items():
        entries += [(fam, False)] * round(total * share)
    n_held = round(total * HELDOUT_EACH)
    for h in ("recipe", "shopping", "space"):
        entries += [(h, False)] * n_held
    rng.shuffle(entries)
    # nested screenshot-of-screenshot picks (only for families that have a clean inner screen)
    eligible = [i for i, (f, _) in enumerate(entries) if f in ("tweet", "chat", "meme", "article", "study", "profile", "email")]
    for i in rng.sample(eligible, min(len(eligible), round(total * NESTED_SHARE))):
        entries[i] = (entries[i][0], True)
    return entries


def _build(rng: random.Random, fam: str, corpus: TextCorpus, harvester: RealSourceHarvester) -> rv.V3Spec:
    if fam == "tweet":
        return rv.build_tweet_v3(rng, corpus, harvester)
    if fam == "chat":
        return rv.build_chat_v3(rng, corpus, harvester)
    if fam == "meme":
        return rv.build_meme_v3(rng, harvester)
    if fam == "study":
        return rv.build_study_v3(rng, corpus, harvester)
    if fam == "gallery":
        return rv.build_gallery_photo_v3(rng, harvester)
    if fam == "maps":
        return rv.build_maps_v3(rng)
    if fam in gv.BUILDERS:
        spec = gv.BUILDERS[fam](rng)
        spec.split = rv._split(rng)
        return spec
    if fam in ("recipe", "shopping", "space"):
        return rv.build_heldout_v3(rng, corpus, harvester, fam)
    return rv.build_generic_v3(rng, corpus, harvester, fam)


def _record(spec: rv.V3Spec, item_id: str, w: int, h: int, vp: tuple[int, int, float], out_dir: Path) -> dict[str, Any]:
    return {
        "id": item_id,
        "path": f"images/{item_id}.jpg",
        "split": spec.split,
        "kind": "rendered",
        "source": "rendered_playwright",
        "source_url": f"local://tools/finetune/templates/v3/{spec.template}",
        "license": spec.license,
        "tags": spec.tags,
        "known_text": spec.known_text or None,
        "seed_description": spec.seed_description,
        "embedded": spec.embedded,
        "width": w,
        "height": h,
        "theme": "dark" if spec.dark else "light",
        "family": spec.family,
        "flags": spec.flags,
        "viewport": f"{int(vp[0] * vp[2])}x{int(vp[1] * vp[2])}",
    }


def run_render_stage(out_dir: Path, seed: int, scale: float = 1.0) -> None:
    from config_v3 import V3_SHARES, V3_TOTAL

    total = round(V3_TOTAL * V3_SHARES["rendered"] * scale)
    parts = out_dir / "parts" / "rendered.jsonl"
    existing = keep_existing(read_jsonl(parts), out_dir)
    done_by_fam: Counter[str] = Counter(r.get("family", "") for r in existing)
    nested_done = sum(1 for r in existing if "nested" in r.get("flags", []))
    max_id = max([int(r["id"][1:]) for r in existing if r["id"][1:].isdigit()] or [0])

    rng = random.Random(seed + 7)
    cache = out_dir / ".cache"
    harvester = RealSourceHarvester(cache_dir=cache, seed=seed + 5)
    real_recs = keep_existing(read_jsonl(out_dir / "parts" / "real.jsonl"), out_dir)
    harvester.register_existing_records(real_recs + existing)
    corpus = TextCorpus(cache_dir=cache, seed=seed + 5)
    corpus.ensure_loaded(dry_run=False)

    plan = _plan(total, random.Random(seed + 99))
    # drop already-done entries per family (plan order is deterministic)
    todo: list[tuple[str, bool]] = []
    seen: Counter[str] = Counter()
    for fam, nested in plan:
        seen[fam] += 1
        if seen[fam] <= done_by_fam[fam]:
            continue
        todo.append((fam, nested))
    logger.info("render: total %d, existing %d, todo %d", total, len(existing), len(todo))
    max_acc = max(1, int(0.03 * total))
    n_acc = sum(1 for r in existing if "accidental" in r.get("tags", []))
    scratch = out_dir / ".cache" / "render_scratch"
    fails = Counter()
    n_done = 0
    try:
        with MobileRendererV3(TEMPLATES, scratch) as renderer:
            for fam, nested in todo:
                try:
                    if n_done % 25 == 0:
                        check_disk()
                    spec = None
                    for attempt in range(6):
                        try:
                            spec = _build(rng, fam, corpus, harvester)
                            break
                        except RuntimeError as e:  # pool exhausted for a category/split
                            fails[str(e)[:60]] += 1
                    if spec is None:
                        record_drop(f"rendered_playwright ({fam} spec)")
                        continue
                    is_acc = "accidental" in spec.tags
                    if is_acc and n_acc >= max_acc:
                        harvester.release_embedded_uses(spec.embedded)
                        record_drop("rendered_playwright (accidental cap)")
                        continue
                    vp = spec.context.get("_viewport") or (360, 780, 3.0)
                    if nested:
                        inner_img = renderer.render_html(spec.template, spec.context, vp)
                        spec = rv.V3Spec(
                            "gallery.html",
                            {"dark_mode": True, "status_time": spec.context["status_time"], "battery_pct": spec.context["battery_pct"], "punch": spec.context.get("punch"),
                             "nav_buttons": spec.context.get("nav_buttons"), "image_uri": _data_uri(inner_img), "date_label": rng.choice(["Screenshot · Today", "Screenshots · Dec 14", "Yesterday"]), "_viewport": rv.pick_viewport(rng)},
                            list(spec.tags), spec.known_text,
                            "A screenshot of a screenshot: a phone gallery viewer showing a saved screenshot. The saved screenshot is: " + spec.seed_description,
                            spec.license, split=spec.split, embedded=spec.embedded, family=spec.family, flags=spec.flags + ["nested"],
                        )
                        vp = spec.context["_viewport"]
                    img = renderer.render_html(spec.template, spec.context, vp)
                    max_id += 1
                    item_id = f"s{max_id:06d}"
                    out_path = out_dir / "images" / f"{item_id}.jpg"
                    w, h = finalize(img, out_path, rng, spec.post)
                    if not is_acc:
                        why = low_info_file(out_path)
                        if why:
                            logger.info("drop low-info %s (%s)", item_id, why)
                            record_drop("rendered_playwright")
                            out_path.unlink(missing_ok=True)
                            harvester.release_embedded_uses(spec.embedded)
                            continue
                    else:
                        n_acc += 1
                    rec = _record(spec, item_id, w, h, vp, out_dir)
                    append_jsonl(parts, rec)
                    n_done += 1
                    if n_done % 50 == 0:
                        logger.info("rendered %d / %d", n_done, len(todo))
                except LowDiskError:
                    raise
                except Exception as exc:  # render error: skip, keep going
                    logger.warning("render failed for %s: %s", fam, str(exc)[:160])
                    record_drop("rendered_playwright (render error)")
    except LowDiskError as exc:
        logger.error("STOP: %s", exc)
    if fails:
        logger.info("spec failures: %s", dict(fails))
    logger.info("render stage done: +%d", n_done)
