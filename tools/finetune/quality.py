"""Low-information image filter (Round 3): drops blank / near-uniform images."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

GRAY_STD_MIN = 12.0
TOP3_MAX_FRAC = 0.90
# edge = fraction of thumbnail pixels with a visible gradient
EDGE_STRICT_MIN_FRAC = 0.0008  # essentially no structure at all
EDGE_LOW_FRAC = 0.03  # low std only counts as blank when edges are also sparse (dark text pages pass)
EDGE_TOP3_FRAC = 0.045
TOP3_STRICT_FRAC = 0.97  # near-total single-colour pages: allow a bit more edge (title bar only)
EDGE_TOP3_STRICT_FRAC = 0.05


DROPPED: Counter[str] = Counter()


def record_drop(source: str) -> None:
    DROPPED[source] += 1


def low_info_reason(img: Image.Image) -> str | None:
    """Return a short reason string if `img` is low-information, else None."""
    im = img.convert("RGB")
    im.thumbnail((256, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.uint8)
    gray = (arr[..., 0] * 0.299 + arr[..., 1] * 0.587 + arr[..., 2] * 0.114).astype(np.float32)
    std = float(gray.std())
    q = (arr >> 4).astype(np.uint16)
    codes = (q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2]
    top3 = sum(c for _, c in Counter(codes.ravel().tolist()).most_common(3)) / codes.size
    gx = np.abs(np.diff(gray, axis=1))[:-1, :]
    gy = np.abs(np.diff(gray, axis=0))[:, :-1]
    edge = float(((gx + gy) > 24).mean())
    if std < GRAY_STD_MIN and edge < EDGE_LOW_FRAC:
        return f"gray_std={std:.1f},edge={edge:.4f}"
    if edge < EDGE_STRICT_MIN_FRAC:
        return f"edge={edge:.4f}"
    if (top3 > TOP3_MAX_FRAC and edge < EDGE_TOP3_FRAC) or (
        top3 > TOP3_STRICT_FRAC and edge < EDGE_TOP3_STRICT_FRAC
    ):
        return f"top3={top3:.2f},edge={edge:.4f}"
    return None


def low_info_file(path: Path) -> str | None:
    try:
        with Image.open(path) as im:
            im.load()
            return low_info_reason(im)
    except Exception:
        return None
