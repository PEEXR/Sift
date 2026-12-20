"""v3 real app-screenshot harvesters: RICO-Screen2Words, AndroidControl, Android in the Wild (AitW).

Everything streams one parquet row group at a time over HfFileSystem (no dataset is ever loaded whole,
nothing is cached on disk). Accepted screens are saved as JPEG q88 (long side <= 1600) and appended to
`parts/app.jsonl` immediately so the stage is resumable.
"""

from __future__ import annotations

import base64
import gc
import io
import json
import logging
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from app_sources import _format_ac_description, _format_rico_description
from config import APP_DIALOG_SHARE_CAP, is_app_dialog_like, is_heldout_tags
from config_v3 import (
    HELDOUT_APP_CAP_SHARE,
    SETTINGS_SHARE_CAP,
    V3_APP_SOURCE_METADATA,
    V3_APP_SPLIT,
    extract_app_tags_v3,
    package_info,
)
from quality import low_info_reason, record_drop
from v3_common import (
    HashIndex,
    LowDiskError,
    append_jsonl,
    check_disk,
    dhash64,
    keep_existing,
    read_jsonl,
    save_v3_jpeg,
)

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
logger = logging.getLogger("app_v3")

RICO_FILES = [f"datasets/bevaya/RICO-Screen2Words/data/train-{i:05d}-of-00008.parquet" for i in range(8)]
RICO_COLS = ["screenId", "captions", "app_package_name", "play_store_name", "category", "image"]
AC_TRAIN = [f"datasets/smolagents/android-control/data/train-{i:05d}-of-00275.parquet" for i in range(275)]
AC_TEST = [f"datasets/smolagents/android-control/data/test-{i:05d}-of-00067.parquet" for i in range(67)]
AC_COLS = ["episode_id", "goal", "screenshots_b64", "actions", "step_instructions"]
# AITW_General mirror stores raw pixel buffers without shape metadata (unusable); AITW_Single keeps PNG bytes.
AITW_FILES = (
    [f"datasets/cjfcsjt/AITW_Single/unseen_subject/train-{i:05d}-of-00021.parquet" for i in range(21)]
    + [f"datasets/cjfcsjt/AITW_Single/unseen_subject/validation-{i:05d}-of-00004.parquet" for i in range(4)]
)
AITW_COLS = ["ep_id", "step_id", "current_activity", "goal_info", "device_type", "image_encoded"]

HOMESCREEN_SHARE_CAP = 0.04


class AppState:
    """Cross-source acceptance state, rebuilt from parts/app.jsonl on resume."""

    def __init__(self, out_dir: Path, total_target: int) -> None:
        self.out_dir = out_dir
        self.parts = out_dir / "parts" / "app.jsonl"
        self.total_target = total_target
        recs = keep_existing(read_jsonl(self.parts), out_dir)
        self.records = recs
        self.hashes = HashIndex(threshold=4)
        self.seen_urls: set[str] = set()
        self.source_counts: Counter[str] = Counter()
        self.tag_counts: Counter[str] = Counter()
        self.app_counts: Counter[str] = Counter()
        self.heldout = 0
        self.dialogs = 0
        self.max_id = 0
        for r in recs:
            self.seen_urls.add(r["source_url"])
            self.source_counts[r["source"]] += 1
            for t in r.get("tags", []):
                self.tag_counts[t] += 1
            self.app_counts[f"{r['source']}:{r.get('app_key', '')}"] += 1
            if r["split"] == "heldout":
                self.heldout += 1
            if is_app_dialog_like(r.get("tags", []), r.get("seed_description") or ""):
                self.dialogs += 1
            if r.get("phash"):
                self.hashes.add(int(r["phash"], 16))
            if r["id"][1:].isdigit():
                self.max_id = max(self.max_id, int(r["id"][1:]))
        self.since_disk_check = 0

    def next_id(self) -> str:
        self.max_id += 1
        return f"a{self.max_id:06d}"

    @property
    def heldout_cap(self) -> int:
        return round(self.total_target * HELDOUT_APP_CAP_SHARE)

    def accept(
        self,
        img: Image.Image,
        *,
        source: str,
        source_url: str,
        tags: list[str],
        desc: str | None,
        category: str,
        app_key: str,
        per_app_cap: int,
        extra: dict[str, Any] | None = None,
    ) -> bool:
        if source_url in self.seen_urls or not tags:
            return False
        if img.height <= img.width or min(img.size) < 200:
            return False
        if self.app_counts[f"{source}:{app_key}"] >= per_app_cap:
            return False
        n_after = self.total_target
        if "settings" in tags and self.tag_counts["settings"] >= round(SETTINGS_SHARE_CAP * n_after):
            return False
        if "homescreen" in tags and self.tag_counts["homescreen"] >= round(HOMESCREEN_SHARE_CAP * n_after):
            return False
        dialog = is_app_dialog_like(tags, desc or "")
        if dialog and self.dialogs >= round(APP_DIALOG_SHARE_CAP * n_after):
            return False
        held = is_heldout_tags(tags)
        if held and self.heldout >= self.heldout_cap:
            return False
        why = low_info_reason(img)
        if why:
            record_drop(source)
            return False
        h = dhash64(img)
        if self.hashes.is_dup(h):
            record_drop(f"{source} (near-duplicate)")
            return False
        self.since_disk_check += 1
        if self.since_disk_check >= 25:
            check_disk()
            self.since_disk_check = 0
        item_id = self.next_id()
        rel = f"images/{item_id}.jpg"
        w, hgt = save_v3_jpeg(img, self.out_dir / rel)
        meta = V3_APP_SOURCE_METADATA[source]
        rec = {
            "id": item_id,
            "path": rel,
            "split": "heldout" if held else "train",
            "kind": "app_screen",
            "source": source,
            "source_url": source_url,
            "license": meta["license"],
            "proprietary_content": True,
            "app_category": category,
            "app_key": app_key,
            "tags": tags,
            "known_text": None,
            "seed_description": desc,
            "width": w,
            "height": hgt,
            "phash": f"{h:016x}",
        }
        append_jsonl(self.parts, rec)
        self.records.append(rec)
        self.hashes.add(h)
        self.seen_urls.add(source_url)
        self.source_counts[source] += 1
        for t in tags:
            self.tag_counts[t] += 1
        self.app_counts[f"{source}:{app_key}"] += 1
        if held:
            self.heldout += 1
        if dialog:
            self.dialogs += 1
        return True


def _progress_path(out_dir: Path) -> Path:
    return out_dir / "parts" / "app_progress.json"


def _load_progress(out_dir: Path) -> dict[str, list[str]]:
    p = _progress_path(out_dir)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return {}
    return {}


def _mark_done(out_dir: Path, source: str, key: str) -> None:
    prog = _load_progress(out_dir)
    prog.setdefault(source, [])
    if key not in prog[source]:
        prog[source].append(key)
    _progress_path(out_dir).write_text(json.dumps(prog))


def _release(pa: Any) -> None:
    gc.collect()
    try:
        pa.default_memory_pool().release_unused()
    except Exception:
        pass


# ---------------------------------------------------------------------------------------------
# RICO-Screen2Words
# ---------------------------------------------------------------------------------------------


def harvest_rico(state: AppState, target: int, rng: random.Random, per_rg_cap: int = 14, per_app_cap: int = 6) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    source = "rico_screen2words"
    if state.source_counts[source] >= target:
        return
    hffs = HfFileSystem()
    done = set(_load_progress(state.out_dir).get(source, []))
    files = [f for f in RICO_FILES if f not in done]
    rng.shuffle(files)
    for repo_path in files:
        if state.source_counts[source] >= target:
            break
        try:
            with hffs.open(repo_path, "rb") as f:
                pf = pq.ParquetFile(f)
                rgs = list(range(pf.num_row_groups))
                rng.shuffle(rgs)
                for rg in rgs:
                    if state.source_counts[source] >= target:
                        break
                    table = None
                    added = 0
                    try:
                        table = pf.read_row_group(rg, columns=RICO_COLS)
                        rows = list(range(table.num_rows))
                        rng.shuffle(rows)
                        for r in rows:
                            if added >= per_rg_cap or state.source_counts[source] >= target:
                                break
                            sid = table["screenId"][r].as_py()
                            if sid is None:
                                continue
                            url = f"https://huggingface.co/datasets/bevaya/RICO-Screen2Words#screen/{sid}"
                            if url in state.seen_urls:
                                continue
                            pkg = table["app_package_name"][r].as_py()
                            name = table["play_store_name"][r].as_py()
                            cat = table["category"][r].as_py()
                            caps = table["captions"][r].as_py()
                            cap_text = " ".join(c for c in (caps or []) if isinstance(c, str))
                            tags = extract_app_tags_v3(cat, cap_text, name, pkg)
                            if not tags:
                                continue
                            st = table["image"][r].as_py()
                            data = st.get("bytes") if isinstance(st, dict) else None
                            if not data:
                                continue
                            try:
                                with Image.open(io.BytesIO(data)) as img:
                                    img.load()
                                    ok = state.accept(
                                        img,
                                        source=source,
                                        source_url=url,
                                        tags=tags,
                                        desc=_format_rico_description(name, pkg, cat, caps),
                                        category=(cat or "Uncategorized").strip() or "Uncategorized",
                                        app_key=(pkg or name or str(sid)).lower(),
                                        per_app_cap=per_app_cap,
                                    )
                                if ok:
                                    added += 1
                            except LowDiskError:
                                raise
                            except Exception:
                                continue
                    finally:
                        del table
                        _release(pa)
                    logger.info("rico: %d/%d", state.source_counts[source], target)
            _mark_done(state.out_dir, source, repo_path)
        except LowDiskError:
            raise
        except Exception as exc:
            logger.warning("RICO read error on %s: %s", repo_path, exc)


# ---------------------------------------------------------------------------------------------
# AndroidControl
# ---------------------------------------------------------------------------------------------


def _spaced_indices(n: int, k: int, rng: random.Random) -> list[int]:
    if n <= 0:
        return []
    k = min(k, n)
    if k == n:
        return list(range(n))
    base = [round(i * (n - 1) / (k - 1)) if k > 1 else n // 2 for i in range(k)]
    out: list[int] = []
    for b in base:
        j = max(0, min(n - 1, b + rng.randint(-1, 1)))
        if j not in out:
            out.append(j)
    return out


def harvest_android_control(
    state: AppState, target: int, rng: random.Random, per_file_cap: int = 160, per_app_cap: int = 90
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    source = "android_control"
    if state.source_counts[source] >= target:
        return
    hffs = HfFileSystem()
    done = set(_load_progress(state.out_dir).get(source, []))
    files = [f for f in AC_TRAIN + AC_TEST if f not in done]
    rng.shuffle(files)
    for repo_path in files:
        if state.source_counts[source] >= target:
            break
        added_file = 0
        try:
            with hffs.open(repo_path, "rb") as f:
                pf = pq.ParquetFile(f)
                for rg in range(pf.num_row_groups):
                    table = None
                    try:
                        table = pf.read_row_group(rg, columns=AC_COLS)
                        rows = list(range(table.num_rows))
                        rng.shuffle(rows)
                        for r in rows:
                            if added_file >= per_file_cap or state.source_counts[source] >= target:
                                break
                            ep = table["episode_id"][r].as_py()
                            shots = table["screenshots_b64"][r]
                            n = len(shots)
                            if ep is None or n <= 0:
                                continue
                            goal = (table["goal"][r].as_py() or "").strip()
                            actions = table["actions"][r].as_py() or []
                            steps = table["step_instructions"][r].as_py() or []
                            fallback_app = next(
                                (str(a["app_name"]).strip() for a in actions if isinstance(a, dict) and a.get("app_name")),
                                "",
                            )
                            for idx in _spaced_indices(n, 3, rng):
                                url = f"https://huggingface.co/datasets/smolagents/android-control#episode/{ep}/step/{idx}"
                                if url in state.seen_urls:
                                    continue
                                app_name = fallback_app
                                if idx < len(actions) and isinstance(actions[idx], dict) and actions[idx].get("app_name"):
                                    app_name = str(actions[idx]["app_name"]).strip()
                                step_instr = str(steps[idx]).strip() if idx < len(steps) and steps[idx] else ""
                                tags = extract_app_tags_v3(None, f"{goal} {step_instr}", app_name, None)
                                if not tags:
                                    continue
                                try:
                                    raw = shots[idx].as_py()
                                    payload = (raw or "").strip()
                                    if payload.startswith("data:") and "," in payload:
                                        payload = payload.split(",", 1)[1]
                                    img = Image.open(io.BytesIO(base64.b64decode(payload)))
                                    img.load()
                                    try:
                                        ok = state.accept(
                                            img,
                                            source=source,
                                            source_url=url,
                                            tags=tags,
                                            desc=_format_ac_description(app_name, goal, step_instr),
                                            category=f"AndroidControl ({tags[0]})",
                                            app_key=(app_name or "unknown").lower(),
                                            per_app_cap=per_app_cap,
                                        )
                                    finally:
                                        img.close()
                                    if ok:
                                        added_file += 1
                                except LowDiskError:
                                    raise
                                except Exception:
                                    continue
                    finally:
                        del table
                        _release(pa)
            logger.info("android_control %s: file added %d, total %d/%d", repo_path.rsplit("/", 1)[-1], added_file, state.source_counts[source], target)
            _mark_done(state.out_dir, source, repo_path)
        except LowDiskError:
            raise
        except Exception as exc:
            logger.warning("AndroidControl read error on %s: %s", repo_path, exc)


# ---------------------------------------------------------------------------------------------
# Android in the Wild
# ---------------------------------------------------------------------------------------------

_AITW_BAD_GOAL = re.compile(r"^\s*$")


def harvest_aitw(
    state: AppState, target: int, rng: random.Random, per_rg_cap: int = 12, per_app_cap: int = 250, per_ep_cap: int = 3
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    source = "aitw"
    if state.source_counts[source] >= target:
        return
    hffs = HfFileSystem()
    done = set(_load_progress(state.out_dir).get(source, []))
    files = [f for f in AITW_FILES if f not in done]
    rng.shuffle(files)
    ep_counts: Counter[str] = Counter(
        r["source_url"].split("#ep/")[1].split("/")[0] for r in state.records if r["source"] == source and "#ep/" in r["source_url"]
    )
    for repo_path in files:
        if state.source_counts[source] >= target:
            break
        try:
            with hffs.open(repo_path, "rb") as f:
                pf = pq.ParquetFile(f)
                rgs = list(range(pf.num_row_groups))
                rng.shuffle(rgs)
                for rg in rgs:
                    if state.source_counts[source] >= target:
                        break
                    table = None
                    added = 0
                    try:
                        table = pf.read_row_group(rg, columns=AITW_COLS)
                        rows = list(range(table.num_rows))
                        rng.shuffle(rows)
                        for r in rows:
                            if added >= per_rg_cap or state.source_counts[source] >= target:
                                break
                            ep = str(table["ep_id"][r].as_py() or "")
                            step = table["step_id"][r].as_py()
                            if not ep or ep_counts[ep] >= per_ep_cap:
                                continue
                            url = f"https://huggingface.co/datasets/cjfcsjt/AITW_Single#ep/{ep}/step/{step}"
                            if url in state.seen_urls:
                                continue
                            activity = table["current_activity"][r].as_py() or ""
                            goal = (table["goal_info"][r].as_py() or "").strip()
                            package = activity.split("/")[0]
                            tags = extract_app_tags_v3(None, goal, None, package)
                            if not tags:
                                continue
                            _, pname = package_info(package)
                            app_key = package.lower() or "unknown"
                            cap = per_app_cap
                            if state.app_counts[f"{source}:{app_key}"] >= cap:
                                continue
                            st = table["image_encoded"][r].as_py()
                            data = st.get("bytes") if isinstance(st, dict) else st
                            if not data:
                                continue
                            app_name = pname or package
                            try:
                                with Image.open(io.BytesIO(data)) as img:
                                    img.load()
                                    ok = state.accept(
                                        img,
                                        source=source,
                                        source_url=url,
                                        tags=tags,
                                        desc=_format_ac_description(app_name, goal, ""),
                                        category=f"AitW ({tags[0]})",
                                        app_key=app_key,
                                        per_app_cap=cap,
                                    )
                                if ok:
                                    added += 1
                                    ep_counts[ep] += 1
                            except LowDiskError:
                                raise
                            except Exception:
                                continue
                    finally:
                        del table
                        _release(pa)
                    logger.info("aitw: %d/%d", state.source_counts[source], target)
            _mark_done(state.out_dir, source, repo_path)
        except LowDiskError:
            raise
        except Exception as exc:
            logger.warning("AitW read error on %s: %s", repo_path, exc)


def run_app_stage(out_dir: Path, seed: int, scale: float = 1.0) -> None:
    total = round(sum(V3_APP_SPLIT.values()) * scale)
    state = AppState(out_dir, total_target=total)
    logger.info("app stage: resume with %d records (%s)", len(state.records), dict(state.source_counts))
    rng = random.Random(seed + 303)
    try:
        # interleave sources in rounds so a disk stop or crash leaves a balanced mix
        for frac in (0.34, 0.67, 1.0):
            harvest_android_control(state, round(V3_APP_SPLIT["android_control"] * scale * frac), rng)
            harvest_rico(state, round(V3_APP_SPLIT["rico_screen2words"] * scale * frac), rng)
            harvest_aitw(state, round(V3_APP_SPLIT["aitw"] * scale * frac), rng)
            logger.info("app stage round %.2f: %s", frac, dict(state.source_counts))
    except LowDiskError as exc:
        logger.error("STOP: %s", exc)
    logger.info("app stage done: %d records %s settings=%d heldout=%d", len(state.records), dict(state.source_counts), state.tag_counts["settings"], state.heldout)
