"""Public screenshot-like & multi-label dataset builder for OmniDeBERTa fine-tuning."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import random
import resource
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from app_sources import AppScreenItem, fetch_android_control, fetch_rico_screen2words
from config import (
    APP_SCREEN_SOURCE_METADATA,
    HELDOUT_TAGS,
    REJECTED_SOURCES,
    SOURCE_METADATA,
    assign_split,
    ACCIDENTAL_SHARE_CAP,
    canonicalize_topic,
    is_app_dialog_like,
    is_heldout_tags,
)
from quality import DROPPED, low_info_file, record_drop
from real_sources import FetchedItem, RealSourceHarvester
from rendered_specs import (
    RenderSpec,
    build_accidental_spec,
    build_article_spec,
    build_calendar_spec,
    build_charts_spec,
    build_chat_spec,
    build_code_spec,
    build_email_spec,
    build_form_spec,
    build_game_spec,
    build_meme_spec,
    build_music_spec,
    build_notes_spec,
    build_notification_spec,
    build_profile_spec,
    build_quote_spec,
    build_receipt_spec,
    build_recipe_spec,
    build_settings_spec,
    build_shop_spec,
    build_sports_spec,
    build_ticket_spec,
    build_tweet_spec,
    build_video_spec,
)
from renderer import MobileRenderer
from text_corpus import TextCorpus

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("build_dataset")

_PHOTO_SOURCES = frozenset({"oxford_pet", "nasa_images", "openfoodfacts", "wikimedia_commons"})


def _load_existing_manifest(out_dir: Path) -> list[dict[str, Any]]:
    manifest_path = out_dir / "manifest.jsonl"
    if not manifest_path.exists():
        return []
    kept: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            img_path = out_dir / rec.get("path", "")
            if img_path.exists() and img_path.stat().st_size > 0:
                kept.append(rec)
    return kept


def _write_manifest(out_dir: Path, records: list[dict[str, Any]]) -> None:
    tmp = out_dir / "manifest.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(out_dir / "manifest.jsonl")


def _compute_photo_checks(records: list[dict[str, Any]]) -> dict[str, Any]:
    url_splits: dict[str, set[str]] = defaultdict(set)
    photo_counts: Counter[str] = Counter()
    app_counts: Counter[str] = Counter()
    embedded_meta: dict[str, dict[str, Any]] = {}
    embedded_counts: Counter[str] = Counter()

    for r in records:
        sp = r["split"]
        if r.get("kind") == "real":
            url = r.get("source_url", "")
            if url:
                url_splits[url].add(sp)
                if r.get("source") in _PHOTO_SOURCES:
                    photo_counts[url] += 1
        elif r.get("kind") == "app_screen":
            url = r.get("source_url", "")
            if url:
                url_splits[url].add(sp)
                app_counts[url] += 1
        elif r.get("kind") == "rendered":
            for emb in r.get("embedded", []) or []:
                url = emb.get("source_url", "")
                if not url:
                    continue
                url_splits[url].add(sp)
                photo_counts[url] += 1
                embedded_counts[url] += 1
                if url not in embedded_meta:
                    embedded_meta[url] = emb

    shared_across_splits = sorted(u for u, sps in url_splits.items() if len(sps) > 1)
    max_reuse = max(photo_counts.values()) if photo_counts else 0
    mean_reuse = (sum(photo_counts.values()) / len(photo_counts)) if photo_counts else 0.0
    max_app_reuse = max(app_counts.values()) if app_counts else 0
    return {
        "shared_across_splits": shared_across_splits,
        "photo_counts": photo_counts,
        "max_reuse": max_reuse,
        "mean_reuse": mean_reuse,
        "max_app_reuse": max_app_reuse,
        "embedded_meta": embedded_meta,
        "embedded_counts": embedded_counts,
    }


def _write_reports(out_dir: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    src_counts = Counter(r["source"] for r in records)
    split_counts = Counter(r["split"] for r in records)
    kind_counts = Counter(r["kind"] for r in records)
    tag_counts: Counter[str] = Counter()
    multi_count = 0
    for r in records:
        tags = r.get("tags", [])
        if len(tags) >= 2:
            multi_count += 1
        for t in tags:
            tag_counts[t] += 1

    n_accidental = sum(1 for r in records if "accidental" in r.get("tags", []))

    # Heldout leakage verification
    leak_count = sum(
        1 for r in records if r["split"] == "train" and is_heldout_tags(r.get("tags", []))
    )
    checks = _compute_photo_checks(records)
    shared_count = len(checks["shared_across_splits"])

    # 1. sources.md
    regular_src_counts = Counter(
        r["source"] for r in records if r.get("kind") != "app_screen"
    )
    app_src_counts = Counter(
        r["source"] for r in records if r.get("kind") == "app_screen"
    )
    src_lines = [
        "# Dataset Sources & Licenses",
        "",
        "| Source ID | Name | Verified License | Count | Attribution |",
        "|---|---|---|---|---|",
    ]
    for src_id, count in sorted(regular_src_counts.items(), key=lambda x: (-x[1], x[0])):
        meta = SOURCE_METADATA.get(
            src_id,
            {"name": src_id, "license": "Verified", "attribution": src_id},
        )
        src_lines.append(
            f"| `{src_id}` | {meta['name']} | {meta['license']} | {count} | {meta['attribution']} |"
        )

    if app_src_counts:
        src_lines.extend(
            [
                "",
                "## App Screen Sources (Opt-in Proprietary App UIs)",
                "",
                "| Source ID | Name | Stated License | Proprietary Content | Count | Attribution |",
                "|---|---|---|---|---|---|",
            ]
        )
        for src_id, count in sorted(app_src_counts.items(), key=lambda x: (-x[1], x[0])):
            meta = APP_SCREEN_SOURCE_METADATA.get(
                src_id,
                {"name": src_id, "license": "unspecified", "attribution": src_id},
            )
            src_lines.append(
                f"| `{src_id}` | {meta['name']} | {meta['license']} | true | {count} | {meta['attribution']} |"
            )

    embedded_meta = checks["embedded_meta"]
    embedded_counts = checks["embedded_counts"]
    if embedded_meta:
        src_lines.extend(
            [
                "",
                "## Embedded Photos Attribution (Used Inside Rendered Screens)",
                "",
                "| Title | License | Embeds | Source URL | Attribution |",
                "|---|---|---|---|---|",
            ]
        )
        for url, emb in sorted(
            embedded_meta.items(),
            key=lambda kv: (-embedded_counts[kv[0]], kv[1].get("title", "")),
        ):
            title = (emb.get("title") or "").replace("|", "/")
            lic = (emb.get("license") or "").replace("|", "/")
            attr = (emb.get("attribution") or "").replace("|", "/")
            src_lines.append(
                f"| {title} | {lic} | {embedded_counts[url]} | {url} | {attr} |"
            )

    (out_dir / "sources.md").write_text("\n".join(src_lines) + "\n", encoding="utf-8")

    # 2. stats.md
    pct_multi = (100.0 * multi_count / total) if total else 0.0
    n_rendered = kind_counts.get("rendered", 0)
    n_real = kind_counts.get("real", 0)
    n_app = kind_counts.get("app_screen", 0)
    pct_rendered = (100.0 * n_rendered / total) if total else 0.0
    pct_real = (100.0 * n_real / total) if total else 0.0
    pct_app = (100.0 * n_app / total) if total else 0.0
    stat_lines = [
        "# Dataset Statistics",
        "",
        f"- **Total images:** {total}",
        f"- **Multi-tag (2+ tags):** {multi_count} ({pct_multi:.1f}%)",
        f"- **Rendered:** {n_rendered} ({pct_rendered:.1f}%)",
        f"- **Real:** {n_real} ({pct_real:.1f}%)",
        f"- **App screens:** {n_app} ({pct_app:.1f}%)",
        f"- **Held-out train leakage check:** {leak_count} violations",
        f"- **photos shared across splits:** {shared_count}",
        f"- **Unique source photos used (real + embedded):** {len(checks['photo_counts'])}",
        f"- **Max photo reuse:** {checks['max_reuse']}",
        f"- **Mean photo reuse:** {checks['mean_reuse']:.2f}",
        f"- **Max app screen reuse:** {checks['max_app_reuse']}",
        f"- **Accidental renders:** {n_accidental} ({100.0 * n_accidental / total if total else 0.0:.1f}%, cap {100 * ACCIDENTAL_SHARE_CAP:.0f}%)",
        f"- **`settings` tag share:** {tag_counts.get('settings', 0)} ({100.0 * tag_counts.get('settings', 0) / total if total else 0.0:.1f}%)",
        f"- **Low-information images dropped:** {sum(DROPPED.values())}",
        "",
        "## Low-information Drops by Source",
        "",
        "| Source | Dropped |",
        "|---|---|",
        *([f"| `{src}` | {c} |" for src, c in sorted(DROPPED.items())] or ["| (none this run) | 0 |"]),
        "",
        "## Counts by Split",
        "",
        "| Split | Count | Share |",
        "|---|---|---|",
    ]
    for sp in ("train", "val", "heldout"):
        c = split_counts.get(sp, 0)
        pct = (100.0 * c / total) if total else 0.0
        stat_lines.append(f"| `{sp}` | {c} | {pct:.1f}% |")

    stat_lines.extend(
        [
            "",
            "## Counts by Kind and Split",
            "",
            "| Kind | train | val | heldout | val share of non-heldout |",
            "|---|---|---|---|---|",
        ]
    )
    for kd in ("real", "rendered", "app_screen"):
        kc = Counter(r["split"] for r in records if r.get("kind") == kd)
        nonheld = kc.get("train", 0) + kc.get("val", 0)
        vs = (100.0 * kc.get("val", 0) / nonheld) if nonheld else 0.0
        stat_lines.append(
            f"| `{kd}` | {kc.get('train', 0)} | {kc.get('val', 0)} | {kc.get('heldout', 0)} | {vs:.1f}% |"
        )

    if n_app > 0:
        n_dialog = sum(
            1
            for r in records
            if r.get("kind") == "app_screen"
            and is_app_dialog_like(r.get("tags", []), r.get("seed_description") or "")
        )
        stat_lines.extend(
            [
                "",
                f"- **Login/permission/dialog-like app screens:** {n_dialog} ({100.0 * n_dialog / n_app:.1f}% of app screens, cap 5%)",
            ]
        )
        app_split_counts = Counter(
            r["split"] for r in records if r.get("kind") == "app_screen"
        )
        app_cat_counts = Counter(
            (r.get("app_category") or "Uncategorized")
            for r in records
            if r.get("kind") == "app_screen"
        )
        stat_lines.extend(
            [
                "",
                "## App Screen Share per Split",
                "",
                "| Split | App Screens | Split Total | App Screen Share of Split |",
                "|---|---|---|---|",
            ]
        )
        for sp in ("train", "val", "heldout"):
            ac = app_split_counts.get(sp, 0)
            sc = split_counts.get(sp, 0)
            sp_pct = (100.0 * ac / sc) if sc else 0.0
            stat_lines.append(f"| `{sp}` | {ac} | {sc} | {sp_pct:.1f}% |")

        stat_lines.extend(
            [
                "",
                "## App Screens by Dataset",
                "",
                "| Dataset | Count | Share of App Screens |",
                "|---|---|---|",
            ]
        )
        for src, c in sorted(app_src_counts.items(), key=lambda x: (-x[1], x[0])):
            ap_pct = (100.0 * c / n_app) if n_app else 0.0
            stat_lines.append(f"| `{src}` | {c} | {ap_pct:.1f}% |")

        stat_lines.extend(
            [
                "",
                "## App Screens by Category",
                "",
                "| Category | Count | Share of App Screens |",
                "|---|---|---|",
            ]
        )
        for cat, c in sorted(app_cat_counts.items(), key=lambda x: (-x[1], x[0])):
            cat_pct = (100.0 * c / n_app) if n_app else 0.0
            stat_lines.append(f"| {cat} | {c} | {cat_pct:.1f}% |")

    stat_lines.extend(["", "## Counts by Source", "", "| Source | Count |", "|---|---|"])
    for src, c in sorted(src_counts.items(), key=lambda x: (-x[1], x[0])):
        stat_lines.append(f"| `{src}` | {c} |")

    stat_lines.extend(["", "## Counts by Tag", "", "| Tag | Count | Share |", "|---|---|---|"])
    for tag, c in sorted(tag_counts.items(), key=lambda x: (-x[1], x[0])):
        pct = (100.0 * c / total) if total else 0.0
        held = " (heldout)" if tag in HELDOUT_TAGS else ""
        stat_lines.append(f"| `{tag}`{held} | {c} | {pct:.1f}% |")

    (out_dir / "stats.md").write_text("\n".join(stat_lines) + "\n", encoding="utf-8")

    # 3. rejected_sources.md
    rej_lines = [
        "# Rejected Candidate Sources",
        "",
        "Sources inspected during verification and excluded due to non-commercial, research-only, copyleft (GPL/AGPL), or unclear third-party screenshot licensing:",
        "",
        "| Source | URL | License / Terms Found | Reason Rejected |",
        "|---|---|---|---|",
    ]
    for item in REJECTED_SOURCES:
        rej_lines.append(
            f"| {item['source']} | {item['url']} | {item['license_found']} | {item['reason']} |"
        )
    (out_dir / "rejected_sources.md").write_text("\n".join(rej_lines) + "\n", encoding="utf-8")
    return {"leak_count": leak_count, **checks}


def _matches_only(tags: list[str], only_set: set[str] | None) -> bool:
    if not only_set:
        return True
    return any(t in only_set for t in tags)


def _record_from_real(
    item: FetchedItem,
    out_dir: Path,
    rng: random.Random,
) -> dict[str, Any]:
    rel = item.image_path.relative_to(out_dir).as_posix()
    item_id = item.image_path.stem
    split = assign_split(item.tags, rng)
    return {
        "id": item_id,
        "path": rel,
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
    }


def _record_from_app_screen(
    item: AppScreenItem,
    out_dir: Path,
) -> dict[str, Any]:
    rel = item.image_path.relative_to(out_dir).as_posix()
    item_id = item.image_path.stem
    return {
        "id": item_id,
        "path": rel,
        "split": item.split,
        "kind": "app_screen",
        "source": item.source,
        "source_url": item.source_url,
        "license": item.license,
        "proprietary_content": True,
        "app_category": item.app_category,
        "tags": item.tags,
        "known_text": None,
        "seed_description": item.seed_description,
        "width": item.width,
        "height": item.height,
    }


def _render_and_record(
    spec: RenderSpec,
    item_id: str,
    out_dir: Path,
    renderer: MobileRenderer,
    rng: random.Random,
) -> dict[str, Any]:
    viewport = (412, 915, 2.625) if rng.random() < 0.80 else (360, 800, 3.0)
    out_path = out_dir / "images" / f"{item_id}.png"
    w, h = renderer.render_to_file(spec.template, spec.context, out_path, viewport=viewport)
    return {
        "id": item_id,
        "path": f"images/{item_id}.png",
        "split": spec.split,
        "kind": "rendered",
        "source": "rendered_playwright",
        "source_url": f"local://tools/finetune/templates/{spec.template}",
        "license": spec.license,
        "tags": spec.tags,
        "known_text": spec.known_text,
        "seed_description": spec.seed_description,
        "embedded": spec.embedded,
        "width": w,
        "height": h,
    }


def _stratify_val(records: list[dict[str, Any]], seed: int, frac: float = 0.05) -> None:
    """Deterministically pick ~`frac` of each kind (non-heldout) as val, in place.

    Records sharing a source photo (standalone real item or embedded photo) form one
    component that moves between train and val as a unit, so a photo never spans splits.
    Heldout records are never touched.
    """
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    url_owner: dict[str, int] = {}
    for i, r in enumerate(records):
        urls: list[str] = []
        if r.get("kind") in ("real", "app_screen") and r.get("source_url"):
            urls.append(r["source_url"])
        for emb in r.get("embedded", []) or []:
            if emb.get("source_url"):
                urls.append(emb["source_url"])
        for u in urls:
            if u in url_owner:
                a, b = find(i), find(url_owner[u])
                if a != b:
                    parent[a] = b
            else:
                url_owner[u] = i

    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)

    eligible = [
        idxs for idxs in comps.values() if all(records[i]["split"] != "heldout" for i in idxs)
    ]
    kind_total: Counter[str] = Counter()
    for idxs in eligible:
        for i in idxs:
            kind_total[records[i].get("kind", "")] += 1
    quota = {k: (max(1, round(frac * c)) if c >= 10 else round(frac * c)) for k, c in kind_total.items()}

    def comp_key(idxs: list[int]) -> str:
        first = min(records[i]["id"] for i in idxs)
        return hashlib.sha1(f"{seed}:{first}".encode()).hexdigest()

    for idxs in eligible:
        for i in idxs:
            records[i]["split"] = "train"

    val_count: Counter[str] = Counter()
    ordered = sorted(eligible, key=comp_key)
    for kind in ("app_screen", "real", "rendered"):
        for idxs in ordered:
            if val_count[kind] >= quota.get(kind, 0):
                break
            if records[idxs[0]]["split"] == "val":
                continue
            if not any(records[i].get("kind") == kind for i in idxs):
                continue
            add = Counter(records[i].get("kind", "") for i in idxs)
            if any(val_count[k] + c > max(quota.get(k, 0), 1) and k != kind for k, c in add.items()):
                continue
            if val_count[kind] + add[kind] > quota.get(kind, 0) + 1:
                continue
            for i in idxs:
                records[i]["split"] = "val"
            val_count.update(add)


def _validate_invariants(report_checks: dict[str, Any]) -> None:
    shared = report_checks["shared_across_splits"]
    if shared:
        raise RuntimeError(
            f"Split-exclusivity invariant violated: {len(shared)} photo(s) shared across splits: {shared[:5]}"
        )
    if report_checks["leak_count"] > 0:
        raise RuntimeError(
            f"Held-out train leakage invariant violated: {report_checks['leak_count']} violation(s)"
        )
    if report_checks.get("max_app_reuse", 0) > 3:
        raise RuntimeError(
            f"App screen reuse cap violated: max_app_reuse={report_checks['max_app_reuse']} > 3"
        )


def _log_peak_rss() -> None:
    ru_self_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    ru_child_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    logger.info("Peak RSS: self=%.1f MiB, children=%.1f MiB", ru_self_mb, ru_child_mb)


def run_build(
    n: int,
    out_dir: Path,
    seed: int,
    only_topics: set[str] | None,
    dry_run: bool,
    include_app_screens: bool = False,
    app_share: float = 0.30,
) -> None:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / ".cache"

    existing = _load_existing_manifest(out_dir)
    records: list[dict[str, Any]] = list(existing)

    # Track next numeric IDs cleanly across restarts
    max_r = 0
    max_s = 0
    max_a = 0
    for rec in records:
        rid = rec.get("id", "")
        if rid.startswith("r") and rid[1:].isdigit():
            max_r = max(max_r, int(rid[1:]))
        elif rid.startswith("s") and rid[1:].isdigit():
            max_s = max(max_s, int(rid[1:]))
        elif rid.startswith("a") and rid[1:].isdigit():
            max_a = max(max_a, int(rid[1:]))

    real_counter = [max_r]
    syn_counter = [max_s]
    app_counter = [max_a]

    def next_real_id() -> str:
        real_counter[0] += 1
        return f"r{real_counter[0]:06d}"

    def next_syn_id() -> str:
        syn_counter[0] += 1
        return f"s{syn_counter[0]:06d}"

    def next_app_id() -> str:
        app_counter[0] += 1
        return f"a{app_counter[0]:06d}"

    harvester = RealSourceHarvester(cache_dir=cache_dir, seed=seed)
    harvester.register_existing_records(records)

    target_total = 60 if dry_run else n
    remaining = max(0, target_total - len(records))
    if remaining == 0:
        logger.info("Already have %d/%d items on disk. Regenerating reports.", len(records), target_total)
        _stratify_val(records, seed)
        _write_manifest(out_dir, records)
        checks = _write_reports(out_dir, records)
        _validate_invariants(checks)
        _log_peak_rss()
        return

    logger.info(
        "Resuming from %d existing items; building %d more (target=%d, dry_run=%s, include_app_screens=%s).",
        len(records),
        remaining,
        target_total,
        dry_run,
        include_app_screens,
    )

    corpus = TextCorpus(cache_dir=cache_dir, seed=seed)
    corpus.ensure_loaded(dry_run=dry_run)

    # ------------------------------------------------------------------
    # 1. Real public sources + split-exclusive photo pools
    # ------------------------------------------------------------------
    def want(tags_hint: list[str]) -> bool:
        return _matches_only(tags_hint, only_topics)

    app_target = round(target_total * app_share) if include_app_screens and app_share > 0 else 0

    if dry_run:
        if include_app_screens:
            plan_real = {
                "oxford_pet": 2 if want(["animal"]) else 0,
                "oxford_pool_extra": 12,
                "doclaynet": 2 if want(["paper", "study_notes", "charts", "finance", "article"]) else 0,
                "websight": 2 if want(["article", "form", "charts", "code", "travel", "music"]) else 0,
                "arxiv_ccby": 1 if want(["paper", "study_notes"]) else 0,
                "nasa_images": 2 if want(["space", "nature"]) else 0,
                "nasa_pool_extra": 6,
                "openfoodfacts": 2 if want(["shopping", "food"]) else 0,
                "off_pool_extra": 5,
                "wikimedia_cats": [
                    ("Category:Featured_pictures_of_landscapes", ["nature"], "nature", 1 if want(["nature"]) else 0),
                    ("Category:Featured_pictures_of_food", ["food"], "food", 1 if want(["food"]) else 0),
                    ("Category:Featured_pictures_of_sports", ["sports"], "sports", 1 if want(["sports"]) else 0),
                    ("Category:Portrait_photographs", ["people"], "people", 1 if want(["people"]) else 0),
                    ("Category:Handwritten_notes", ["handwritten_notes", "study_notes"], "handwritten_notes", 1 if want(["handwritten_notes", "study_notes"]) else 0),
                ],
                "wikimedia_pool_only": [
                    ("Category:Quality_images_of_food", [], "heldout_food", 6),
                    ("Category:Pastries", [], "heldout_food", 4),
                    ("Category:Facial_expressions", [], "reaction", 8),
                    ("Category:Coffee_cups", [], "objects", 4),
                    ("Category:Laptops", [], "objects", 4),
                    ("Category:Quality_images_of_landscapes", [], "nature", 6),
                    ("Category:Coffee", [], "food", 4),
                    ("Category:Quality_images_of_sports", [], "sports", 4),
                    ("Category:Quality_images_of_people", [], "people", 4),
                    ("Category:Cats", [], "animal", 4),
                ],
            }
        else:
            plan_real = {
                "oxford_pet": 3 if want(["animal"]) else 0,
                "oxford_pool_extra": 12,
                "doclaynet": 4 if want(["paper", "study_notes", "charts", "finance", "article"]) else 0,
                "websight": 3 if want(["article", "form", "charts", "code", "travel", "music"]) else 0,
                "arxiv_ccby": 2 if want(["paper", "study_notes"]) else 0,
                "nasa_images": 3 if want(["space", "nature"]) else 0,
                "nasa_pool_extra": 6,
                "openfoodfacts": 3 if want(["shopping", "food"]) else 0,
                "off_pool_extra": 5,
                "wikimedia_cats": [
                    ("Category:Featured_pictures_of_landscapes", ["nature"], "nature", 1 if want(["nature"]) else 0),
                    ("Category:Featured_pictures_of_food", ["food"], "food", 1 if want(["food"]) else 0),
                    ("Category:Featured_pictures_of_sports", ["sports"], "sports", 1 if want(["sports"]) else 0),
                    ("Category:Portrait_photographs", ["people"], "people", 1 if want(["people"]) else 0),
                    ("Category:Handwritten_notes", ["handwritten_notes", "study_notes"], "handwritten_notes", 1 if want(["handwritten_notes", "study_notes"]) else 0),
                ],
                "wikimedia_pool_only": [
                    ("Category:Quality_images_of_food", [], "heldout_food", 6),
                    ("Category:Pastries", [], "heldout_food", 4),
                    ("Category:Facial_expressions", [], "reaction", 8),
                    ("Category:Coffee_cups", [], "objects", 4),
                    ("Category:Laptops", [], "objects", 4),
                    ("Category:Quality_images_of_landscapes", [], "nature", 6),
                    ("Category:Coffee", [], "food", 4),
                    ("Category:Quality_images_of_sports", [], "sports", 4),
                    ("Category:Quality_images_of_people", [], "people", 4),
                    ("Category:Cats", [], "animal", 4),
                ],
            }
    else:
        existing_app = sum(1 for r in records if r.get("kind") == "app_screen")
        app_remaining = max(0, app_target - existing_app)
        non_app_remaining = max(0, remaining - app_remaining)
        scale = non_app_remaining / 3000.0
        pool_scale = remaining / 3000.0
        plan_real = {
            "oxford_pet": round(180 * scale) if want(["animal"]) else 0,
            "oxford_pool_extra": max(12, round(200 * pool_scale)),
            "doclaynet": round(240 * scale) if want(["paper", "study_notes", "charts", "finance", "article"]) else 0,
            "websight": round(220 * scale) if want(["article", "form", "charts", "code", "travel", "music"]) else 0,
            "arxiv_ccby": round(80 * scale) if want(["paper", "study_notes"]) else 0,
            "nasa_images": round(75 * scale) if want(["space", "nature"]) else 0,
            "nasa_pool_extra": max(10, round(85 * pool_scale)),
            "openfoodfacts": round(65 * scale) if want(["shopping", "food"]) else 0,
            "off_pool_extra": max(10, round(95 * pool_scale)),
            "wikimedia_cats": [
                ("Category:Featured_pictures_of_landscapes", ["nature"], "nature", round(90 * scale) if want(["nature"]) else 0),
                ("Category:Featured_pictures_of_food", ["food"], "food", round(75 * scale) if want(["food"]) else 0),
                ("Category:Featured_pictures_of_sports", ["sports"], "sports", round(55 * scale) if want(["sports"]) else 0),
                ("Category:Portrait_photographs", ["people"], "people", round(55 * scale) if want(["people"]) else 0),
                ("Category:Handwritten_notes", ["handwritten_notes", "study_notes"], "handwritten_notes", round(45 * scale) if want(["handwritten_notes", "study_notes"]) else 0),
                ("Category:Line_charts", ["charts", "finance"], "charts", round(35 * scale) if want(["charts", "finance"]) else 0),
                ("Category:Featured_pictures_of_animals", ["animal"], "animal", round(50 * scale) if want(["animal"]) else 0),
            ],
            "wikimedia_pool_only": [
                ("Category:Quality_images_of_food", [], "heldout_food", max(6, round(45 * pool_scale))),
                ("Category:Pastries", [], "heldout_food", max(6, round(30 * pool_scale))),
                ("Category:Cakes", [], "heldout_food", max(5, round(20 * pool_scale))),
                ("Category:Facial_expressions", [], "reaction", max(10, round(75 * pool_scale))),
                ("Category:Coffee_cups", [], "objects", max(6, round(35 * pool_scale))),
                ("Category:Laptops", [], "objects", max(6, round(30 * pool_scale))),
                ("Category:Quality_images_of_landscapes", [], "nature", max(10, round(80 * pool_scale))),
                ("Category:Quality_images_of_sports", [], "sports", max(8, round(50 * pool_scale))),
                ("Category:Quality_images_of_people", [], "people", max(8, round(60 * pool_scale))),
                ("Category:Cats", [], "animal", max(8, round(45 * pool_scale))),
                ("Category:Dogs", [], "animal", max(8, round(45 * pool_scale))),
                ("Category:Coffee", [], "food", max(6, round(45 * pool_scale))),
            ],
        }

    existing_src = Counter(r["source"] for r in records)
    real_batches: list[FetchedItem] = []

    if plan_real["oxford_pet"] > 0 or plan_real["oxford_pool_extra"] > 0:
        need = max(0, plan_real["oxford_pet"] - (0 if dry_run else existing_src.get("oxford_pet", 0)))
        if need > 0 or not harvester.photo_pool.get("animal"):
            logger.info("Fetching %d items (+%d pool) from oxford_pet...", need, plan_real["oxford_pool_extra"])
            real_batches.extend(
                harvester.fetch_oxford_pet(
                    images_dir, need, next_real_id, pool_extra=plan_real["oxford_pool_extra"]
                )
            )

    if plan_real["doclaynet"] > 0:
        need = max(0, plan_real["doclaynet"] - (0 if dry_run else existing_src.get("doclaynet", 0)))
        if need > 0:
            logger.info("Fetching %d items from doclaynet...", need)
            real_batches.extend(harvester.fetch_doclaynet(images_dir, need, next_real_id))

    if plan_real["websight"] > 0:
        need = max(0, plan_real["websight"] - (0 if dry_run else existing_src.get("websight", 0)))
        if need > 0:
            logger.info("Fetching %d items from websight...", need)
            real_batches.extend(harvester.fetch_websight(images_dir, need, next_real_id, allow_heldout=False))

    if plan_real["arxiv_ccby"] > 0:
        need = max(0, plan_real["arxiv_ccby"] - (0 if dry_run else existing_src.get("arxiv_ccby", 0)))
        if need > 0:
            logger.info("Fetching %d items from arxiv_ccby...", need)
            real_batches.extend(harvester.fetch_arxiv_ccby(images_dir, need, next_real_id, space_mode=False))

    if plan_real["nasa_images"] > 0 or plan_real["nasa_pool_extra"] > 0:
        need = max(0, plan_real["nasa_images"] - (0 if dry_run else existing_src.get("nasa_images", 0)))
        if need > 0 or not harvester.photo_pool.get("space"):
            logger.info("Fetching %d items (+%d pool) from nasa_images (heldout)...", need, plan_real["nasa_pool_extra"])
            real_batches.extend(
                harvester.fetch_nasa_space(
                    images_dir, need, next_real_id, pool_extra=plan_real["nasa_pool_extra"]
                )
            )

    if plan_real["openfoodfacts"] > 0 or plan_real["off_pool_extra"] > 0:
        need = max(0, plan_real["openfoodfacts"] - (0 if dry_run else existing_src.get("openfoodfacts", 0)))
        if need > 0 or not harvester.photo_pool.get("shopping"):
            logger.info("Fetching %d items (+%d pool) from openfoodfacts (heldout)...", need, plan_real["off_pool_extra"])
            real_batches.extend(
                harvester.fetch_openfoodfacts(
                    images_dir, need, next_real_id, pool_extra=plan_real["off_pool_extra"]
                )
            )

    wm_cats = [(c, t, p, lim) for (c, t, p, lim) in plan_real["wikimedia_cats"] if lim > 0]
    if wm_cats and (dry_run or existing_src.get("wikimedia_commons", 0) < sum(x[3] for x in wm_cats)):
        logger.info("Fetching Wikimedia Commons standalone categories...")
        real_batches.extend(harvester.fetch_wikimedia_commons(images_dir, wm_cats, next_real_id, pool_only=False))

    # Populate pool-only Wikimedia categories (meme reactions, objects, heldout_food, extra scenery)
    wm_pool_targets = []
    for wiki_cat, tags, pool_cat, lim in plan_real["wikimedia_pool_only"]:
        cur = len(harvester.photo_pool.get(pool_cat, []))
        if cur < lim:
            wm_pool_targets.append((wiki_cat, tags, pool_cat, lim))
    if wm_pool_targets:
        logger.info("Populating split-exclusive Wikimedia photo pools (%d categories)...", len(wm_pool_targets))
        harvester.fetch_wikimedia_commons(None, wm_pool_targets, None, pool_only=True)

    for item in real_batches:
        if not _matches_only(item.tags, only_topics):
            try:
                item.image_path.unlink(missing_ok=True)
            except Exception:
                pass
            continue
        why = low_info_file(item.image_path)
        if why:
            logger.info("Dropping low-information %s image %s (%s)", item.source, item.image_path.name, why)
            record_drop(item.source)
            try:
                item.image_path.unlink(missing_ok=True)
            except Exception:
                pass
            continue
        rec = _record_from_real(item, out_dir, rng)
        harvester.register_real_item(rec["source_url"], rec["split"])
        records.append(rec)

    _write_manifest(out_dir, records)
    logger.info("After real sources: %d total records.", len(records))
    gc.collect()

    # ------------------------------------------------------------------
    # 1b. Opt-in real app screenshots (Round 2: RICO-Screen2Words + AndroidControl)
    # ------------------------------------------------------------------
    if include_app_screens and app_target > 0:
        rico_target = round(app_target * 0.75)
        ac_target = max(0, app_target - rico_target)
        need_rico = max(0, rico_target - existing_src.get("rico_screen2words", 0))
        need_ac = max(0, ac_target - existing_src.get("android_control", 0))
        seen_app_urls = {
            r["source_url"]
            for r in records
            if r.get("kind") == "app_screen" and r.get("source_url")
        }
        only_heldout_forced = bool(only_topics) and only_topics.issubset(HELDOUT_TAGS)

        if need_rico > 0:
            rico_heldout_cap = (
                None
                if only_heldout_forced
                else max(1 if dry_run else 2, round(need_rico * (0.25 if dry_run else 0.15)))
            )
            logger.info("Fetching %d app_screen items from RICO-Screen2Words...", need_rico)
            rico_items = fetch_rico_screen2words(
                images_dir=images_dir,
                limit=need_rico,
                next_id_fn=next_app_id,
                rng=rng,
                seen_urls=seen_app_urls,
                only_topics=only_topics,
                heldout_cap=rico_heldout_cap,
            )
            for item in rico_items:
                records.append(_record_from_app_screen(item, out_dir))
            _write_manifest(out_dir, records)
            gc.collect()
            logger.info("After RICO-Screen2Words: %d added (%d total records).", len(rico_items), len(records))

        if need_ac > 0:
            ac_heldout_cap = (
                None
                if only_heldout_forced
                else max(1, round(need_ac * (0.25 if dry_run else 0.15)))
            )
            logger.info("Fetching %d app_screen items from AndroidControl...", need_ac)
            ac_items = fetch_android_control(
                images_dir=images_dir,
                limit=need_ac,
                next_id_fn=next_app_id,
                rng=rng,
                seen_urls=seen_app_urls,
                only_topics=only_topics,
                heldout_cap=ac_heldout_cap,
            )
            for item in ac_items:
                records.append(_record_from_app_screen(item, out_dir))
            _write_manifest(out_dir, records)
            gc.collect()
            logger.info("After AndroidControl: %d added (%d total records).", len(ac_items), len(records))

    # ------------------------------------------------------------------
    # 2. Rendered mobile screenshots (Playwright)
    # ------------------------------------------------------------------
    render_remaining = max(0, target_total - len(records))
    if render_remaining == 0:
        _stratify_val(records, seed)
        _write_manifest(out_dir, records)
        checks = _write_reports(out_dir, records)
        _validate_invariants(checks)
        _log_peak_rss()
        return

    templates_dir = Path(__file__).resolve().parent / "templates"
    specs_to_render: list[RenderSpec] = []

    if dry_run:
        # First 23 builders cover every unique HTML template; remaining cover extra layouts/languages/heldout
        candidate_builders = [
            lambda: build_chat_spec(rng, corpus, harvester, heldout_space=False, make_pair=False),
            lambda: build_tweet_spec(rng, corpus, harvester, heldout_space=False, make_pair=False),
            lambda: build_meme_spec(rng, harvester, heldout_space=False, force_style="macro"),
            lambda: build_notes_spec(rng, corpus, harvester),
            lambda: build_article_spec(rng, corpus, harvester, heldout_space=False),
            lambda: build_recipe_spec(rng, harvester),
            lambda: build_shop_spec(rng, harvester),
            lambda: build_receipt_spec(rng),
            lambda: build_ticket_spec(rng),
            lambda: build_code_spec(rng),
            lambda: build_sports_spec(rng, harvester),
            lambda: build_music_spec(rng, harvester),
            lambda: build_game_spec(rng),
            lambda: build_settings_spec(rng),
            lambda: build_notification_spec(rng),
            lambda: build_form_spec(rng),
            lambda: build_video_spec(rng, harvester),
            lambda: build_profile_spec(rng, harvester),
            lambda: build_charts_spec(rng),
            lambda: build_calendar_spec(rng),
            lambda: build_email_spec(rng),
            lambda: build_quote_spec(rng, corpus, harvester),
            lambda: build_accidental_spec(rng),
            lambda: build_chat_spec(rng, corpus, harvester, heldout_space=False, make_pair=False, force_lang="hindi"),
            lambda: build_meme_spec(rng, harvester, heldout_space=False, force_style="caption"),
            lambda: build_meme_spec(rng, harvester, heldout_space=False, force_style="two_panel"),
            lambda: build_meme_spec(rng, harvester, heldout_space=False, force_style="multi_panel"),
            lambda: build_chat_spec(rng, corpus, harvester, heldout_space=False, make_pair=True, force_share_meme=True),
            lambda: build_tweet_spec(rng, corpus, harvester, heldout_space=False, make_pair=True, force_share_meme=True),
            lambda: build_tweet_spec(rng, corpus, harvester, heldout_space=True, make_pair=False),
            lambda: build_accidental_spec(rng),
            lambda: build_recipe_spec(rng, harvester),
            lambda: build_shop_spec(rng, harvester),
            lambda: build_meme_spec(rng, harvester, heldout_space=True),
        ]
        for fn in candidate_builders:
            if len(specs_to_render) >= render_remaining:
                break
            sp = fn()
            if _matches_only(sp.tags, only_topics):
                specs_to_render.append(sp)
                if sp.near_dup_pair and len(specs_to_render) < render_remaining:
                    specs_to_render.append(sp.near_dup_pair)
                elif sp.near_dup_pair:
                    harvester.release_embedded_uses(sp.near_dup_pair.embedded, count=1)
            else:
                harvester.release_embedded_uses(sp.embedded, count=2 if sp.near_dup_pair else 1)

        safety = 0
        while len(specs_to_render) < render_remaining and safety < 200:
            safety += 1
            sp = rng.choice(candidate_builders)()
            if _matches_only(sp.tags, only_topics):
                specs_to_render.append(sp)
                if sp.near_dup_pair:
                    harvester.release_embedded_uses(sp.near_dup_pair.embedded, count=1)
            else:
                harvester.release_embedded_uses(sp.embedded, count=2 if sp.near_dup_pair else 1)
        specs_to_render = specs_to_render[:render_remaining]
    else:
        heldout_existing = Counter()
        for r in records:
            if r["split"] == "heldout":
                for ht in HELDOUT_TAGS:
                    if ht in r["tags"]:
                        heldout_existing[ht] += 1

        heldout_quota = max(1, round(target_total * (100 / 3000)))
        need_recipe = max(0, heldout_quota - heldout_existing["recipe"]) if want(["recipe"]) else 0
        need_space = max(0, heldout_quota - heldout_existing["space"]) if want(["space"]) else 0
        need_shop = max(0, heldout_quota - heldout_existing["shopping"]) if want(["shopping"]) else 0

        for _ in range(need_recipe):
            if len(specs_to_render) >= render_remaining:
                break
            sp = build_recipe_spec(rng, harvester)
            if _matches_only(sp.tags, only_topics):
                specs_to_render.append(sp)
            else:
                harvester.release_embedded_uses(sp.embedded, count=1)

        for _ in range(need_space):
            if len(specs_to_render) >= render_remaining:
                break
            sp = rng.choice([
                lambda: build_tweet_spec(rng, corpus, harvester, heldout_space=True),
                lambda: build_article_spec(rng, corpus, harvester, heldout_space=True),
                lambda: build_chat_spec(rng, corpus, harvester, heldout_space=True),
                lambda: build_meme_spec(rng, harvester, heldout_space=True),
            ])()
            if _matches_only(sp.tags, only_topics):
                specs_to_render.append(sp)
            else:
                harvester.release_embedded_uses(sp.embedded, count=1)

        for _ in range(need_shop):
            if len(specs_to_render) >= render_remaining:
                break
            sp = build_shop_spec(rng, harvester)
            if _matches_only(sp.tags, only_topics):
                specs_to_render.append(sp)
            else:
                harvester.release_embedded_uses(sp.embedded, count=1)

        weighted_non_heldout = [
            (lambda: build_chat_spec(rng, corpus, harvester, make_pair=(rng.random() < 0.05)), 16),
            (lambda: build_tweet_spec(rng, corpus, harvester, make_pair=(rng.random() < 0.05)), 16),
            (lambda: build_meme_spec(rng, harvester), 13),
            (lambda: build_notes_spec(rng, corpus, harvester), 10),
            (lambda: build_article_spec(rng, corpus, harvester), 6),
            (lambda: build_receipt_spec(rng), 4),
            (lambda: build_ticket_spec(rng), 4),
            (lambda: build_code_spec(rng), 4),
            (lambda: build_sports_spec(rng, harvester), 3),
            (lambda: build_music_spec(rng, harvester), 3),
            (lambda: build_game_spec(rng), 3),
            (lambda: build_settings_spec(rng), 3),
            (lambda: build_notification_spec(rng), 3),
            (lambda: build_form_spec(rng), 3),
            (lambda: build_video_spec(rng, harvester), 3),
            (lambda: build_profile_spec(rng, harvester), 4),
            (lambda: build_charts_spec(rng), 3),
            (lambda: build_calendar_spec(rng), 3),
            (lambda: build_email_spec(rng), 3),
            (lambda: build_quote_spec(rng, corpus, harvester), 4),
            (lambda: build_accidental_spec(rng), 3),
        ]
        fns = [x[0] for x in weighted_non_heldout]
        weights = [x[1] for x in weighted_non_heldout]

        attempts = 0
        while len(specs_to_render) < render_remaining and attempts < render_remaining * 10:
            attempts += 1
            fn = rng.choices(fns, weights=weights, k=1)[0]
            sp = fn()
            if _matches_only(sp.tags, only_topics):
                specs_to_render.append(sp)
                if sp.near_dup_pair and len(specs_to_render) < render_remaining:
                    specs_to_render.append(sp.near_dup_pair)
                elif sp.near_dup_pair:
                    harvester.release_embedded_uses(sp.near_dup_pair.embedded, count=1)
            else:
                harvester.release_embedded_uses(sp.embedded, count=2 if sp.near_dup_pair else 1)

    logger.info("Rendering %d mobile UI screenshots via Playwright...", len(specs_to_render))
    with MobileRenderer(templates_dir) as renderer:
        max_accidental = max(1, int(ACCIDENTAL_SHARE_CAP * target_total))
        n_accidental = sum(1 for r in records if "accidental" in r.get("tags", []))
        for i, spec in enumerate(specs_to_render, 1):
            is_acc = "accidental" in spec.tags
            if is_acc and n_accidental >= max_accidental:
                harvester.release_embedded_uses(spec.embedded, count=1)
                record_drop("rendered_playwright (accidental cap)")
                continue
            try:
                rec = _render_and_record(spec, next_syn_id(), out_dir, renderer, rng)
            except Exception as e:  # renderer already restarted Chromium and retried once
                logger.warning("Render failed for %s, skipping: %s", spec.template, str(e)[:200])
                harvester.release_embedded_uses(spec.embedded, count=1)
                record_drop("rendered_playwright (render error)")
                continue
            if not is_acc:
                why = low_info_file(out_dir / rec["path"])
                if why:
                    logger.info("Dropping low-information render %s (%s)", rec["id"], why)
                    record_drop("rendered_playwright")
                    (out_dir / rec["path"]).unlink(missing_ok=True)
                    continue
            else:
                n_accidental += 1
            records.append(rec)
            if i % 50 == 0 or i == len(specs_to_render):
                _write_manifest(out_dir, records)
                logger.info("Rendered %d / %d (total=%d)", i, len(specs_to_render), len(records))

    _stratify_val(records, seed)
    _write_manifest(out_dir, records)
    checks = _write_reports(out_dir, records)
    _validate_invariants(checks)
    logger.info("Done! Wrote %d records to %s", len(records), out_dir)
    _log_peak_rss()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build public screenshot-like dataset for OmniDeBERTa.")
    parser.add_argument(
        "--version",
        choices=["v2", "v3"],
        default="v2",
        help="v3 delegates to build_v3.py (stages app/real/render/assemble/ocr); v2 behaviour is unchanged",
    )
    parser.add_argument("--stage", default="all", help="v3 only: app|real|render|assemble|ocr|all")
    parser.add_argument("--n", type=int, default=3000, help="Total target number of images")
    parser.add_argument("--out", type=Path, default=Path("tools/finetune/data/v1"), help="Output directory")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--only", type=str, default=None, help="Comma-separated topics to include")
    parser.add_argument("--dry-run", action="store_true", help="Build ~60 images across all sources & templates")
    parser.add_argument(
        "--include-app-screens",
        action="store_true",
        help="Opt-in: include real Android app screenshots (RICO-Screen2Words + AndroidControl)",
    )
    parser.add_argument(
        "--app-share",
        type=float,
        default=0.30,
        help="Target share of app_screen items when --include-app-screens is set (default: 0.30)",
    )
    args = parser.parse_args()

    if args.version == "v3":
        import sys

        import build_v3

        sys.argv = ["build_v3.py", "--stage", args.stage, "--out", str(args.out), "--seed", str(args.seed)]
        build_v3.main()
        return

    if not (0.0 <= args.app_share <= 1.0):
        parser.error("--app-share must be between 0.0 and 1.0")

    only_set: set[str] | None = None
    if args.only:
        only_set = {canonicalize_topic(t) for t in args.only.split(",") if t.strip()}

    run_build(
        n=args.n,
        out_dir=args.out,
        seed=args.seed,
        only_topics=only_set,
        dry_run=args.dry_run,
        include_app_screens=args.include_app_screens,
        app_share=args.app_share,
    )


if __name__ == "__main__":
    main()
