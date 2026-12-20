"""Shared helpers for the v3 dataset build (storage guard, image save profile, perceptual hash, parts files)."""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageOps

MIN_FREE_BYTES = int(1.5 * 1024**3)
JPEG_QUALITY = 88
MAX_SIDE = 1600


class LowDiskError(RuntimeError):
    """Raised (and handled cleanly by the stages) when /home has < 1.5 GB free."""


def free_bytes(path: str | Path = "/home") -> int:
    return shutil.disk_usage(str(path)).free


def check_disk(path: str | Path = "/home", minimum: int = MIN_FREE_BYTES) -> None:
    free = free_bytes(path)
    if free < minimum:
        raise LowDiskError(
            f"Only {free / 1024**3:.2f} GB free on {path} (< {minimum / 1024**3:.1f} GB). Stopping cleanly."
        )


def save_v3_jpeg(img: Image.Image, out_path: Path, max_side: int = MAX_SIDE, quality: int = JPEG_QUALITY) -> tuple[int, int]:
    """Aspect-preserving JPEG q88, long side <= 1600."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    if max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    img.save(out_path, format="JPEG", quality=quality, optimize=True)
    return img.size


def dhash64(img: Image.Image) -> int:
    """64-bit difference hash (8 rows x 8 diffs) on a 9x8 grayscale thumbnail."""
    g = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class HashIndex:
    """Linear-scan near-duplicate index (a few thousand entries is fast enough)."""

    def __init__(self, threshold: int = 4) -> None:
        self.threshold = threshold
        self.hashes: list[int] = []

    def is_dup(self, h: int) -> bool:
        return any(hamming(h, o) <= self.threshold for o in self.hashes)

    def add(self, h: int) -> None:
        self.hashes.append(h)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, recs: Iterable[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def keep_existing(recs: list[dict[str, Any]], out_dir: Path) -> list[dict[str, Any]]:
    kept = []
    for r in recs:
        p = out_dir / r.get("path", "")
        if p.exists() and p.stat().st_size > 0:
            kept.append(r)
    return kept
