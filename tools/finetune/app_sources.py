"""Opt-in Round 2 real app screenshot harvesters (RICO-Screen2Words & AndroidControl)."""

from __future__ import annotations

import base64
import gc
import io
import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from config import (
    APP_DIALOG_SHARE_CAP,
    assign_split,
    extract_app_screen_tags,
    is_app_dialog_like,
    is_heldout_tags,
)
from quality import low_info_reason, record_drop
from real_sources import normalize_and_save

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

logger = logging.getLogger(__name__)

RICO_PARQUET_FILES: tuple[str, ...] = tuple(
    f"datasets/bevaya/RICO-Screen2Words/data/train-{i:05d}-of-00008.parquet"
    for i in range(8)
)
RICO_COLUMNS: list[str] = [
    "screenId",
    "captions",
    "app_package_name",
    "play_store_name",
    "category",
    "image",
]

ANDROID_CONTROL_FILES: tuple[str, ...] = tuple(
    f"datasets/smolagents/android-control/data/test-{i:05d}-of-00067.parquet"
    for i in range(3)
)
ANDROID_CONTROL_COLUMNS: list[str] = [
    "episode_id",
    "goal",
    "screenshots_b64",
    "actions",
    "step_instructions",
]


@dataclass
class AppScreenItem:
    source: str
    source_url: str
    license: str
    tags: list[str]
    split: str
    seed_description: str | None
    app_category: str
    image_path: Path
    width: int
    height: int


def _matches_only(tags: list[str], only_set: set[str] | None) -> bool:
    if not only_set:
        return True
    return any(t in only_set for t in tags)


def _format_rico_description(
    play_store_name: str | None,
    app_package_name: str | None,
    category: str | None,
    captions: list[str] | None,
) -> str | None:
    clean_caps: list[str] = []
    seen_low: set[str] = set()
    for c in captions or []:
        if not isinstance(c, str):
            continue
        s = " ".join(c.strip().split())
        if not s:
            continue
        low = s.lower()
        if low not in seen_low:
            seen_low.add(low)
            clean_caps.append(s)

    if not clean_caps:
        return None

    first = clean_caps[0]
    if len(clean_caps) > 1:
        if first[-1] not in ".!?":
            first = f"{first}."
        caption_text = f"{first} {clean_caps[1]}"
    else:
        caption_text = first

    app_label = (play_store_name or "").strip() or (app_package_name or "").strip() or "Unknown App"
    cat_label = (category or "").strip()
    if cat_label:
        return f"A screenshot of the Android app '{app_label}' ({cat_label}): {caption_text}"
    return f"A screenshot of the Android app '{app_label}': {caption_text}"


def _format_ac_description(
    app_name: str,
    goal: str,
    step_instr: str,
) -> str | None:
    goal_clean = " ".join((goal or "").strip().split())
    if not goal_clean:
        return None
    app_clean = " ".join((app_name or "").strip().split())
    if app_clean:
        base = f"A screenshot from the Android app '{app_clean}' while a user works on: {goal_clean}"
    else:
        base = f"A screenshot from an Android app while a user works on: {goal_clean}"
    step_clean = " ".join((step_instr or "").strip().split())
    if step_clean:
        if base[-1] not in ".!?":
            base = f"{base}."
        return f"{base} Step: {step_clean}"
    return base


def _decode_b64_image(b64_str: str) -> Image.Image | None:
    if not b64_str:
        return None
    payload = b64_str.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]
    raw = base64.b64decode(payload)
    im = Image.open(io.BytesIO(raw))
    im.load()
    return im


def fetch_rico_screen2words(
    images_dir: Path,
    limit: int,
    next_id_fn,
    rng: random.Random,
    seen_urls: set[str],
    only_topics: set[str] | None = None,
    heldout_cap: int | None = None,
) -> list[AppScreenItem]:
    """Stream bevaya/RICO-Screen2Words one parquet file & one row group at a time."""
    if limit <= 0:
        return []

    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    hffs = HfFileSystem()
    files = list(RICO_PARQUET_FILES)
    rng.shuffle(files)

    items: list[AppScreenItem] = []
    heldout_count = 0
    dialog_count = 0
    dialog_cap = max(1, round(limit * APP_DIALOG_SHARE_CAP))
    app_counts: dict[str, int] = {}
    per_app_cap = max(1, min(15, limit // 10)) if limit >= 10 else 1
    per_rg_cap = max(2, (limit + 5) // 6)

    for repo_path in files:
        if len(items) >= limit:
            break
        try:
            with hffs.open(repo_path, "rb") as f:
                pf = pq.ParquetFile(f)
                rg_indices = list(range(pf.num_row_groups))
                rng.shuffle(rg_indices)

                for rg_idx in rg_indices:
                    if len(items) >= limit:
                        break
                    table = None
                    rg_added = 0
                    try:
                        table = pf.read_row_group(rg_idx, columns=RICO_COLUMNS)
                        row_indices = list(range(table.num_rows))
                        rng.shuffle(row_indices)

                        col_screen_id = table["screenId"]
                        col_captions = table["captions"]
                        col_pkg = table["app_package_name"]
                        col_name = table["play_store_name"]
                        col_cat = table["category"]
                        col_img = table["image"]

                        for r_idx in row_indices:
                            if len(items) >= limit or rg_added >= per_rg_cap:
                                break
                            screen_id = col_screen_id[r_idx].as_py()
                            if screen_id is None:
                                continue
                            src_url = f"https://huggingface.co/datasets/bevaya/RICO-Screen2Words#screen/{screen_id}"
                            if src_url in seen_urls:
                                continue

                            pkg_name = col_pkg[r_idx].as_py()
                            play_name = col_name[r_idx].as_py()
                            app_key = (pkg_name or play_name or str(screen_id)).strip().lower()
                            if app_counts.get(app_key, 0) >= per_app_cap:
                                continue

                            category = col_cat[r_idx].as_py()
                            captions = col_captions[r_idx].as_py()

                            cap_joined = " ".join(c for c in (captions or []) if isinstance(c, str))
                            tags = extract_app_screen_tags(category, cap_joined, play_name)
                            if not tags or not _matches_only(tags, only_topics):
                                continue

                            is_dialog = is_app_dialog_like(tags, f"{play_name or ''} {cap_joined}")
                            if is_dialog and dialog_count >= dialog_cap:
                                continue

                            if is_heldout_tags(tags):
                                if heldout_cap is not None and heldout_count >= heldout_cap:
                                    continue
                                split = "heldout"
                            else:
                                split = assign_split(tags, rng)

                            img_struct = col_img[r_idx].as_py()
                            img_bytes = img_struct.get("bytes") if isinstance(img_struct, dict) else None
                            if not img_bytes:
                                continue

                            try:
                                with Image.open(io.BytesIO(img_bytes)) as img:
                                    if img.height <= img.width or min(img.size) < 100:
                                        continue
                                    if low_info_reason(img):
                                        record_drop("rico_screen2words")
                                        continue
                                    item_id = next_id_fn()
                                    out_path = images_dir / f"{item_id}.jpg"
                                    w, h = normalize_and_save(img, out_path, as_png=False, max_side=2400)
                            except Exception:
                                continue

                            seen_urls.add(src_url)
                            if is_dialog:
                                dialog_count += 1
                            app_counts[app_key] = app_counts.get(app_key, 0) + 1
                            rg_added += 1
                            if split == "heldout":
                                heldout_count += 1

                            desc = _format_rico_description(play_name, pkg_name, category, captions)
                            items.append(
                                AppScreenItem(
                                    source="rico_screen2words",
                                    source_url=src_url,
                                    license="CC BY 4.0",
                                    tags=tags,
                                    split=split,
                                    seed_description=desc,
                                    app_category=(category or "").strip() or "Uncategorized",
                                    image_path=out_path,
                                    width=w,
                                    height=h,
                                )
                            )
                    finally:
                        del table
                        gc.collect()
                        pa.default_memory_pool().release_unused()
        except Exception as exc:
            logger.warning("RICO-Screen2Words read error on %s: %s", repo_path, exc)
            continue

    return items


def fetch_android_control(
    images_dir: Path,
    limit: int,
    next_id_fn,
    rng: random.Random,
    seen_urls: set[str],
    only_topics: set[str] | None = None,
    heldout_cap: int | None = None,
) -> list[AppScreenItem]:
    """Stream smolagents/android-control one parquet file & one row group at a time."""
    if limit <= 0:
        return []

    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    hffs = HfFileSystem()
    files = list(ANDROID_CONTROL_FILES)
    rng.shuffle(files)

    items: list[AppScreenItem] = []
    heldout_count = 0
    dialog_count = 0
    dialog_cap = max(1, round(limit * APP_DIALOG_SHARE_CAP))

    for repo_path in files:
        if len(items) >= limit:
            break
        try:
            with hffs.open(repo_path, "rb") as f:
                pf = pq.ParquetFile(f)
                rg_indices = list(range(pf.num_row_groups))
                rng.shuffle(rg_indices)

                for rg_idx in rg_indices:
                    if len(items) >= limit:
                        break
                    table = None
                    try:
                        table = pf.read_row_group(rg_idx, columns=ANDROID_CONTROL_COLUMNS)
                        row_indices = list(range(table.num_rows))
                        rng.shuffle(row_indices)

                        col_ep = table["episode_id"]
                        col_goal = table["goal"]
                        col_b64 = table["screenshots_b64"]
                        col_actions = table["actions"]
                        col_steps = table["step_instructions"]

                        # Pass 0: first screenshot per episode; Pass 1 (if more needed): middle screenshot
                        for pass_idx in (0, 1):
                            if len(items) >= limit:
                                break
                            for r_idx in row_indices:
                                if len(items) >= limit:
                                    break
                                ep_id = col_ep[r_idx].as_py()
                                if ep_id is None:
                                    continue
                                b64_scalar = col_b64[r_idx]
                                n_shots = len(b64_scalar)
                                if n_shots <= 0:
                                    continue

                                step_idx = 0 if pass_idx == 0 else (n_shots // 2)
                                if pass_idx == 1 and step_idx == 0:
                                    continue

                                src_url = f"https://huggingface.co/datasets/smolagents/android-control#episode/{ep_id}/step/{step_idx}"
                                if src_url in seen_urls:
                                    continue

                                goal = (col_goal[r_idx].as_py() or "").strip()
                                actions = col_actions[r_idx].as_py() or []
                                step_instructions = col_steps[r_idx].as_py() or []

                                fallback_app = ""
                                for act in actions:
                                    if isinstance(act, dict) and act.get("app_name"):
                                        fallback_app = str(act["app_name"]).strip()
                                        break

                                step_app = ""
                                if step_idx < len(actions) and isinstance(actions[step_idx], dict):
                                    step_app = str(actions[step_idx].get("app_name") or "").strip()
                                app_name = step_app or fallback_app

                                step_instr = ""
                                if step_idx < len(step_instructions) and step_instructions[step_idx]:
                                    step_instr = str(step_instructions[step_idx]).strip()

                                tags = extract_app_screen_tags(None, f"{goal} {step_instr}", app_name)
                                if not tags or not _matches_only(tags, only_topics):
                                    continue

                                is_dialog = is_app_dialog_like(tags, f"{app_name} {goal} {step_instr}")
                                if is_dialog and dialog_count >= dialog_cap:
                                    continue

                                if is_heldout_tags(tags):
                                    if heldout_cap is not None and heldout_count >= heldout_cap:
                                        continue
                                    split = "heldout"
                                else:
                                    split = assign_split(tags, rng)

                                try:
                                    b64_str = b64_scalar[step_idx].as_py()
                                    img = _decode_b64_image(b64_str)
                                    if img is None:
                                        continue
                                    try:
                                        if img.height <= img.width or min(img.size) < 100:
                                            continue
                                        if low_info_reason(img):
                                            record_drop("android_control")
                                            continue
                                        item_id = next_id_fn()
                                        out_path = images_dir / f"{item_id}.jpg"
                                        w, h = normalize_and_save(img, out_path, as_png=False, max_side=2400)
                                    finally:
                                        img.close()
                                except Exception:
                                    continue

                                seen_urls.add(src_url)
                                if is_dialog:
                                    dialog_count += 1
                                if split == "heldout":
                                    heldout_count += 1

                                desc = _format_ac_description(app_name, goal, step_instr)
                                items.append(
                                    AppScreenItem(
                                        source="android_control",
                                        source_url=src_url,
                                        license="unspecified",
                                        tags=tags,
                                        split=split,
                                        seed_description=desc,
                                        app_category=f"AndroidControl ({tags[0]})",
                                        image_path=out_path,
                                        width=w,
                                        height=h,
                                    )
                                )
                    finally:
                        del table
                        gc.collect()
                        pa.default_memory_pool().release_unused()
        except Exception as exc:
            logger.warning("AndroidControl read error on %s: %s", repo_path, exc)
            continue

    return items
