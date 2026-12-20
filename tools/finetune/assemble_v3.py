"""v3 `assemble` stage: merge parts, stratified val, invariants, manifest.jsonl, stats.md, sources.md."""

from __future__ import annotations

import json
import logging
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import build_dataset as bd
from config import HELDOUT_TAGS, REJECTED_SOURCES, is_heldout_tags
from config_v3 import V3_APP_SOURCE_METADATA, dark_mode_share, split_leakage
from v3_common import keep_existing, read_jsonl

logger = logging.getLogger("assemble_v3")

V3_REJECTED = [
    {
        "source": "AMEX (Yuxiang007/AMEX, Android multi-annotation expo)",
        "url": "https://huggingface.co/datasets/Yuxiang007/AMEX",
        "license_found": "CC BY 4.0 (HF card)",
        "reason": "Licence is permissive, but screenshots ship as a multi-part split zip archive (screenshot.z01..z0N, several GB) that cannot be streamed row-group by row-group; downloading it would break the disk limit. Not used in v3 (candidate for a later Kaggle-side pull).",
    },
    {
        "source": "Android in the Wild original tfrecords (gs://gresearch/android-in-the-wild)",
        "url": "https://github.com/google-research/google-research/tree/master/android_in_the_wild",
        "license_found": "CC BY 4.0 data / Apache-2.0 code",
        "reason": "Not rejected on licence: the original release is hundreds of GB of tfrecords. v3 uses the parquet mirror cjfcsjt/AITW_Single (card: cc-by-4.0) streamed one row group at a time instead.",
    },
]


def _human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def _dir_size(path: Path) -> int:
    try:
        out = subprocess.run(["du", "-sb", str(path)], capture_output=True, text=True, check=True).stdout.split()[0]
        return int(out)
    except Exception:
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def run_assemble(out_dir: Path, seed: int) -> None:
    recs: list[dict[str, Any]] = []
    for name in ("app", "real", "rendered"):
        part = keep_existing(read_jsonl(out_dir / "parts" / f"{name}.jsonl"), out_dir)
        logger.info("%s: %d records", name, len(part))
        recs += part
    # held-out safety net: anything with a held-out tag outside heldout is moved there (never train)
    for r in recs:
        if is_heldout_tags(r.get("tags", [])):
            r["split"] = "heldout"
    bd._stratify_val(recs, seed)
    recs.sort(key=lambda r: r["id"])

    # keep manifest tidy: internal helper fields are dropped
    for r in recs:
        r.pop("app_key", None)
    bd._write_manifest(out_dir, recs)

    bd.APP_SCREEN_SOURCE_METADATA.update(V3_APP_SOURCE_METADATA)
    bd.REJECTED_SOURCES.extend(x for x in V3_REJECTED if x not in bd.REJECTED_SOURCES)
    checks = bd._write_reports(out_dir, recs)
    _append_v3_stats(out_dir, recs)
    bd._validate_invariants(checks)
    leak = split_leakage(recs)
    if leak["heldout_in_train"] or leak["shared_photos"]:
        raise RuntimeError(f"split leakage: {leak['heldout_in_train'][:5]} {leak['shared_photos'][:5]}")
    meta = out_dir / "dataset-metadata.json"
    if not meta.exists():
        meta.write_text(json.dumps({
            "title": "sift-screenshot-dataset-v3",
            "id": "debojeetghosh/sift-screenshot-dataset-v3",
            "licenses": [{"name": "other"}],
            "description": "v3 training set for a screenshot encoder: phone-realistic rendered screens, public licence-checked photos and research app screenshots (flagged proprietary_content). See sources.md.",
        }, indent=2) + "\n")
    logger.info("assembled %d records; images %s", len(recs), _human(_dir_size(out_dir / "images")))


def _append_v3_stats(out_dir: Path, recs: list[dict[str, Any]]) -> None:
    total = len(recs)
    rend = [r for r in recs if r["kind"] == "rendered"]
    dark, n_theme = dark_mode_share(recs)
    lines = ["", "## v3 additions", ""]
    kinds = Counter(r["kind"] for r in recs)
    for k, tgt in (("app_screen", 0.40), ("rendered", 0.35), ("real", 0.25)):
        lines.append(f"- **{k} share:** {kinds[k]} ({100 * kinds[k] / max(1, total):.1f}%, target ~{tgt * 100:.0f}%)")
    lines.append(f"- **Dark-mode share of rendered:** {dark}/{n_theme} ({100 * dark / max(1, n_theme):.1f}%, target >= 40%)")
    heldout_in_train = sum(1 for r in recs if r["split"] == "train" and is_heldout_tags(r.get("tags", [])))
    lines.append(f"- **Held-out topics in train:** {heldout_in_train}")
    for fam in ("tweet", "chat", "meme"):
        fr = [r for r in rend if r.get("family") == fam]
        with_photo = sum(1 for r in fr if r.get("embedded"))
        lines.append(f"- **Rendered `{fam}` with an embedded photo:** {with_photo}/{len(fr)} ({100 * with_photo / max(1, len(fr)):.1f}%)")
    flags = Counter(f for r in rend for f in r.get("flags", []))
    lines.append(f"- **Rendered flags:** " + ", ".join(f"{k}={v} ({100 * v / max(1, len(rend)):.1f}%)" for k, v in sorted(flags.items())))
    chats = [r for r in rend if r.get("family") == "chat"]
    kb = sum(1 for r in chats if "keyboard" in r.get("flags", []))
    lines.append(f"- **Chats with keyboard open:** {kb}/{len(chats)} ({100 * kb / max(1, len(chats)):.1f}%)")
    lang = Counter()
    for r in chats:
        d = r.get("seed_description") or ""
        lang["hindi" if "Devanagari" in d else "hinglish" if "Hinglish" in d else "emoji" if "lots of emoji" in d else "english"] += 1
    lines.append("- **Chat languages:** " + ", ".join(f"{k}={v}" for k, v in lang.items()))
    vps = Counter(r.get("viewport", "?") for r in rend)
    lines.append("- **Rendered viewports (px):** " + ", ".join(f"{k}={v}" for k, v in vps.most_common()))
    fams = Counter(r.get("family", "?") for r in rend)
    lines += ["", "### Rendered families", "", "| Family | Count |", "|---|---|"] + [f"| `{k}` | {v} |" for k, v in fams.most_common()]
    lic = Counter((r["source"], r["license"]) for r in recs if r["kind"] != "rendered")
    lines += ["", "### Per-source licence summary (non-rendered)", "", "| Source | Licence | Count |", "|---|---|---|"]
    for (s, l), c in sorted(lic.items(), key=lambda x: (-x[1], x[0])):
        lines.append(f"| `{s}` | {l} | {c} |")
    rl = Counter(r["license"] for r in rend)
    lines += ["", "### Rendered licence strings (text/photo composition)", "", "| Licence string | Count |", "|---|---|"]
    for l, c in rl.most_common(12):
        lines.append(f"| {l} | {c} |")
    app = [r for r in recs if r["kind"] == "app_screen"]
    n_app = max(1, len(app))
    lines.append("")
    lines.append(f"- **App screens tagged `settings`:** {sum(1 for r in app if 'settings' in r['tags'])} ({100 * sum(1 for r in app if 'settings' in r['tags']) / n_app:.1f}% of app screens, cap 6%)")
    lines.append(f"- **Multi-tag by kind:** " + ", ".join(f"{k}={100 * sum(1 for r in recs if r['kind'] == k and len(r['tags']) >= 2) / max(1, kinds[k]):.0f}%" for k in kinds))
    img_bytes = _dir_size(out_dir / "images")
    lines.append(f"- **Images on disk:** {_human(img_bytes)} ({total} files)")
    with (out_dir / "stats.md").open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
