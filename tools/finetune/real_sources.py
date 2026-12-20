"""Licence-verified real public dataset & API fetchers."""

from __future__ import annotations

import gc
import hashlib
import html
import io
import json
import logging
import os
import random
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
import requests
from PIL import Image, ImageOps

from quality import low_info_reason, record_drop

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

logger = logging.getLogger(__name__)
USER_AGENT = "SiftDatasetBuilder/1.0 (https://github.com/peexr/Sift)"

MAX_PHOTO_USES = 3

# v2 defaults; build_v3 sets force_jpeg=True, quality=88, max_side=1600.
SAVE_PROFILE: dict[str, Any] = {"force_jpeg": False, "quality": 92, "max_side": 2400}

_WM_ALLOWED_RE = re.compile(
    r"^(cc0(\s*1\.0)?|public\s+domain|pd[-\w\s]*|cc[-\s]by(\s*-\s*sa)?(\s+\d\.\d)?(\s+unported|\s+generic|\s+international)?)$",
    re.IGNORECASE,
)

_BAD_TITLE_WORDS = (
    "dead ",
    "corpse",
    "carcass",
    "funeral",
    "autopsy",
    "graveyard",
    "cemetery",
    "blood",
    "wound",
    "accident",
    "crash",
    "war ",
    "military",
    "soldier",
    "army",
    "marine corps",
    "battle group",
    "disorder",
    "street",
    "storefront",
    "painting",
    "engraving",
)

_CATEGORY_FALLBACK_TITLES: dict[str, str] = {
    "animal": "animal photograph",
    "food": "prepared food dish",
    "heldout_food": "prepared food dish",
    "nature": "outdoor natural landscape",
    "sports": "sports match action",
    "people": "person portrait",
    "reaction": "person facial expression",
    "objects": "everyday object",
    "space": "deep-space astronomy view",
    "shopping": "grocery product package",
    "handwritten_notes": "handwritten note",
    "charts": "chart diagram",
}


@dataclass
class FetchedItem:
    source: str
    source_url: str
    license: str
    tags: list[str]
    image_path: Path
    width: int
    height: int


def normalize_and_save(
    img: Image.Image,
    out_path: Path,
    as_png: bool = False,
    max_side: int = 2400,
) -> tuple[int, int]:
    """Preserve aspect ratio, cap longest edge at max_side, and write PNG or JPEG (q=92).

    v3 switches the module-level SAVE_PROFILE to force JPEG q88 / long side 1600; in that mode a
    requested PNG is written as a sibling .jpg file (callers fix up `image_path`).
    """
    if SAVE_PROFILE["force_jpeg"]:
        as_png = False
        max_side = min(max_side, SAVE_PROFILE["max_side"])
        if out_path.suffix.lower() != ".jpg":
            out_path = out_path.with_suffix(".jpg")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = ImageOps.exif_transpose(img)
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    elif img.mode == "L":
        img = img.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    if as_png:
        img.save(out_path, format="PNG")
    else:
        img.save(out_path, format="JPEG", quality=SAVE_PROFILE["quality"])
    return img.size


def _request_with_retry(
    url: str,
    params: dict[str, Any] | None = None,
    retries: int = 3,
    timeout: int = 20,
) -> requests.Response | None:
    for attempt in range(retries):
        try:
            resp = requests.get(
                url,
                params=params,
                headers={"User-Agent": USER_AGENT},
                timeout=timeout,
            )
            resp.raise_for_status()
            return resp
        except Exception as exc:
            if attempt == retries - 1:
                logger.warning("Request failed after %d tries (%s): %s", retries, url, exc)
                return None
            time.sleep(1.2 * (2**attempt))
    return None


def _is_wm_license_allowed(raw: str | None) -> str | None:
    if not raw:
        return None
    val = raw.strip()
    low = val.lower()
    if any(bad in low for bad in ("nc", "nd", "non-commercial", "copyrighted", "fair use", "gfdl")):
        # Allow dual CC BY-SA + GFDL only if CC BY-SA is explicit, otherwise reject pure GFDL
        if "cc" not in low:
            return None
    if _WM_ALLOWED_RE.match(val):
        return val
    # Handle common Wikimedia formats like "CC BY-SA 4.0" or "CC BY 3.0"
    if re.search(r"\bCC[\s-]BY(?:-SA)?\s*[234]\.\d\b", val, re.I) and "nc" not in low and "nd" not in low:
        return val
    if "cc0" in low or low == "public domain" or low.startswith("pd-"):
        return "Public Domain" if low.startswith("pd") else val
    return None


def _strip_html(raw: str | None) -> str:
    if not raw:
        return ""
    txt = re.sub(r"<[^>]+>", " ", raw)
    txt = html.unescape(txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _looks_noisy_title(title: str) -> bool:
    if not title or len(title) < 4:
        return True
    if re.match(r"^\d{6,}", title):
        return True
    if re.search(r"\b(DSC|IMG|P\d{3,}|DSCN|MG)[_\s-]?\d+\b", title, re.I):
        return True
    if sum(c.isalpha() for c in title) < 4:
        return True
    return False


def _clean_wm_title(page_title: str, em: dict[str, Any], pool_cat: str) -> str:
    """Extract a clean, human-readable subject title from Wikimedia metadata."""
    obj = _strip_html((em.get("ObjectName") or {}).get("value"))
    desc = _strip_html((em.get("ImageDescription") or {}).get("value"))

    fname = urllib.parse.unquote(page_title)
    fname = re.sub(r"^File:", "", fname, flags=re.I)
    fname = re.sub(r"\.(jpe?g|png|webp)$", "", fname, flags=re.I)
    fname = fname.replace("_", " ").strip()
    # Strip camera codes & leading date prefixes from filename
    fname_clean = re.sub(r"^[\d\-_. ]+", "", fname)
    fname_clean = re.sub(r"\b(DSC|IMG|DSCN|MG)[_\s-]?\d+\b", "", fname_clean, flags=re.I).strip(" -_")

    chosen = ""
    for cand in (obj, desc, fname_clean, fname):
        if not cand:
            continue
        # Remove leading/trailing quotes or URLs
        cand = re.sub(r"https?://\S+", "", cand).strip(" \"'.,;:-")
        if len(cand) > 80:
            # Cut at sentence or word boundary
            dot = cand.find(". ")
            if 10 < dot <= 75:
                cand = cand[:dot]
            else:
                cand = cand[:77].rsplit(" ", 1)[0]
                cand = re.sub(r"\s+(the|a|an|of|in|at|on|for|with|by|to|during|from)$", "", cand, flags=re.I)
        if cand and not _looks_noisy_title(cand):
            chosen = cand
            break

    if not chosen:
        chosen = _CATEGORY_FALLBACK_TITLES.get(pool_cat, "photograph")
    return chosen


def _clean_wm_attribution(em: dict[str, Any], lic: str, page_title: str) -> str:
    artist = _strip_html((em.get("Artist") or {}).get("value"))
    if not artist:
        artist = _strip_html((em.get("Credit") or {}).get("value"))
    artist = re.sub(r"^Own work\s*\(?|\)?$", "", artist, flags=re.I).strip()
    if len(artist) > 70:
        artist = artist[:67].rsplit(" ", 1)[0] + "..."
    short_file = urllib.parse.unquote(page_title).replace("File:", "")[:60]
    if artist:
        return f"{artist} (Wikimedia Commons, {short_file}, {lic})"
    return f"Wikimedia Commons contributor ({short_file}, {lic})"


def _is_unpleasant_title(text: str) -> bool:
    low = f" {text.lower()} "
    return any(w in low for w in _BAD_TITLE_WORDS)


def _classify_websight_html(html_text: str) -> list[str]:
    low = html_text.lower()
    if any(k in low for k in ("add to cart", "shopping cart", "checkout", "buy now", "shop now", "$19", "$29", "$49")):
        return ["shopping"]
    if any(k in low for k in ("ingredients", "preheat", "tablespoon", "teaspoon", "prep time", "recipe")):
        return ["recipe", "food"]
    if any(k in low for k in ("astronomy", "nebula", "exoplanet", "spacecraft", "telescope", "galaxy")):
        return ["space"]
    if any(k in low for k in ("sign in", "log in", "password", "create account", "username")):
        return ["form", "login"]
    if any(k in low for k in ("revenue", "dashboard", "analytics", "quarterly", "portfolio", "chart")):
        return ["charts", "finance"]
    if any(k in low for k in ("flight", "booking", "itinerary", "hotel", "travel", "destination")):
        return ["travel"]
    if any(k in low for k in ("playlist", "podcast", "album", "now playing", "audio")):
        return ["music"]
    if any(k in low for k in ("def ", "function ", "console.log", "import ", "<pre><code")):
        return ["code"]
    if any(k in low for k in ("scoreboard", "tournament", "championship", "league", "match")):
        return ["sports"]
    return ["article", "news"]


class RealSourceHarvester:
    """Streams and caches verified permissive images and split-exclusive template photo pools."""

    def __init__(self, cache_dir: Path, seed: int = 0) -> None:
        self.cache_dir = cache_dir
        self.pool_dir = cache_dir / "photo_pool"
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        self.rng = random.Random(seed)
        self.photo_pool: dict[str, list[Path]] = {}
        self.photo_meta: dict[str, dict[str, Any]] = {}
        self.seen_source_urls: set[str] = set()
        self.url_to_split: dict[str, str] = {}
        self.url_use_count: Counter[str] = Counter()
        self._cat_pool_only_counts: Counter[str] = Counter()
        self._load_existing_pool()

    def _meta_file(self) -> Path:
        return self.pool_dir / "photo_meta.json"

    def _save_meta(self) -> None:
        self._meta_file().write_text(
            json.dumps(self.photo_meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _load_existing_pool(self) -> None:
        if self._meta_file().exists():
            try:
                self.photo_meta = json.loads(self._meta_file().read_text(encoding="utf-8"))
            except Exception:
                self.photo_meta = {}
        for meta in self.photo_meta.values():
            url = meta.get("source_url")
            if url:
                self.seen_source_urls.add(url)
        for cat_dir in sorted(self.pool_dir.iterdir()):
            if cat_dir.is_dir():
                files = sorted(p for p in cat_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
                if files:
                    self.photo_pool[cat_dir.name] = files

    def register_existing_records(self, records: list[dict[str, Any]]) -> None:
        """Replay manifest records so split locks and reuse counts survive resumes."""
        for rec in records:
            split = rec.get("split")
            if not split:
                continue
            if rec.get("kind") in ("real", "app_screen"):
                url = rec.get("source_url")
                if url:
                    self.url_to_split[url] = split
                    self.url_use_count[url] += 1
            elif rec.get("kind") == "rendered":
                for emb in rec.get("embedded", []) or []:
                    url = emb.get("source_url")
                    if url:
                        self.url_to_split[url] = split
                        self.url_use_count[url] += 1

    def register_real_item(self, source_url: str, split: str) -> None:
        """Lock a standalone real photo to its assigned split and count its use."""
        if source_url:
            self.url_to_split[source_url] = split
            self.url_use_count[source_url] += 1

    def release_embedded_uses(self, embedded: list[dict[str, Any]], count: int = 1) -> None:
        """Roll back reserved use counts if a built RenderSpec is discarded before rendering."""
        for emb in embedded:
            url = emb.get("source_url")
            if url and self.url_use_count[url] > 0:
                self.url_use_count[url] = max(0, self.url_use_count[url] - count)

    def _add_to_pool(
        self,
        category: str,
        img_path: Path,
        meta: dict[str, Any],
        pool_only: bool = False,
    ) -> None:
        cat_dir = self.pool_dir / category
        cat_dir.mkdir(parents=True, exist_ok=True)
        dest = cat_dir / img_path.name
        if not dest.exists():
            try:
                with Image.open(img_path) as im:
                    if low_info_reason(im):
                        return  # standalone real items are counted/dropped by build_dataset
                    normalize_and_save(im, dest, as_png=False, max_side=1000)
            except Exception:
                return
        self.photo_pool.setdefault(category, [])
        if dest not in self.photo_pool[category]:
            self.photo_pool[category].append(dest)

        enriched = dict(meta)
        enriched["category"] = category
        enriched["pool_scope"] = "heldout" if category in ("space", "shopping", "heldout_food") else "general"
        if pool_only:
            if enriched["pool_scope"] == "heldout":
                enriched["reserved_split"] = "heldout"
            else:
                idx = self._cat_pool_only_counts[category]
                self._cat_pool_only_counts[category] += 1
                # Reserve ~15% (including index 1 when >=2 items arrive) for val split
                enriched["reserved_split"] = "val" if (idx % 7 == 1) else "train"
        else:
            enriched.setdefault("reserved_split", "heldout" if enriched["pool_scope"] == "heldout" else None)

        if enriched.get("source_url"):
            self.seen_source_urls.add(enriched["source_url"])
        self.photo_meta[str(dest.name)] = enriched
        self._save_meta()

    def _add_bytes_to_pool(
        self,
        category: str,
        filename: str,
        img: Image.Image,
        meta: dict[str, Any],
        pool_only: bool = True,
    ) -> bool:
        cat_dir = self.pool_dir / category
        cat_dir.mkdir(parents=True, exist_ok=True)
        dest = cat_dir / filename
        if not dest.exists():
            try:
                if low_info_reason(img):
                    record_drop(str(meta.get("source", "pool")) + "_pool")
                    return False
                normalize_and_save(img, dest, as_png=False, max_side=1000)
            except Exception:
                return False
        self.photo_pool.setdefault(category, [])
        if dest not in self.photo_pool[category]:
            self.photo_pool[category].append(dest)

        enriched = dict(meta)
        enriched["category"] = category
        enriched["pool_scope"] = "heldout" if category in ("space", "shopping", "heldout_food") else "general"
        if pool_only:
            if enriched["pool_scope"] == "heldout":
                enriched["reserved_split"] = "heldout"
            else:
                idx = self._cat_pool_only_counts[category]
                self._cat_pool_only_counts[category] += 1
                enriched["reserved_split"] = "val" if (idx % 7 == 1) else "train"
        if enriched.get("source_url"):
            self.seen_source_urls.add(enriched["source_url"])
        self.photo_meta[str(dest.name)] = enriched
        self._save_meta()
        return True

    def get_photo_meta(self, path: Path) -> dict[str, Any]:
        return self.photo_meta.get(path.name, {})

    def _pool_filename_for_url(self, source_url: str) -> str:
        digest = hashlib.sha1(source_url.encode("utf-8")).hexdigest()[:12]
        return f"p_{digest}.jpg"

    def pick_pool_photo(
        self,
        categories: list[str],
        target_split: str,
        rng: random.Random | None = None,
        max_uses: int = MAX_PHOTO_USES,
        reserve: int = 1,
        exclude_urls: set[str] | None = None,
        keyword_hints: list[str] | None = None,
    ) -> tuple[str, Path, dict[str, Any]] | None:
        """Select a split-exclusive photo within max_uses, preferring least-used and keyword-matched items."""
        r = rng or self.rng
        if target_split == "heldout":
            mapped_cats = ["heldout_food" if c == "food" else c for c in categories]
            allowed_cats = [c for c in mapped_cats if c in ("space", "shopping", "heldout_food")]
        else:
            allowed_cats = [c for c in categories if c not in ("space", "shopping", "heldout_food")]

        kw_lower = [k.lower() for k in (keyword_hints or []) if k]

        def collect_candidates(allow_unreserved_fallback: bool) -> list[tuple[int, int, str, Path, dict[str, Any]]]:
            found: list[tuple[int, int, str, Path, dict[str, Any]]] = []
            for cat in allowed_cats:
                for p in self.photo_pool.get(cat, []):
                    meta = self.get_photo_meta(p)
                    url = meta.get("source_url")
                    if not url:
                        continue
                    if exclude_urls and url in exclude_urls:
                        continue
                    scope = meta.get("pool_scope", "general")
                    if target_split == "heldout" and scope != "heldout":
                        continue
                    if target_split != "heldout" and scope != "general":
                        continue

                    locked = self.url_to_split.get(url)
                    if locked is not None and locked != target_split:
                        continue
                    if locked is None:
                        res = meta.get("reserved_split")
                        if target_split == "train" and res == "val":
                            continue
                        if target_split == "val":
                            if not allow_unreserved_fallback and res != "val":
                                continue
                            if allow_unreserved_fallback and res == "train" and self.url_use_count[url] > 0:
                                continue

                    uses = self.url_use_count[url]
                    if uses + reserve > max_uses:
                        continue

                    title_low = (meta.get("title") or "").lower()
                    kw_hits = sum(1 for k in kw_lower if k in title_low)
                    # Score tuple: prioritize keyword matches, then lowest use_count
                    found.append((-kw_hits, uses, cat, p, meta))
            return found

        candidates = collect_candidates(allow_unreserved_fallback=False)
        if not candidates and target_split == "val":
            candidates = collect_candidates(allow_unreserved_fallback=True)
        if not candidates:
            return None

        best_score = min((c[0], c[1]) for c in candidates)
        top_tier = [c for c in candidates if (c[0], c[1]) == best_score]
        _, _, cat, path, meta = r.choice(top_tier)

        url = meta["source_url"]
        self.url_to_split[url] = target_split
        self.url_use_count[url] += reserve
        return cat, path, meta

    def fetch_oxford_pet(
        self,
        images_dir: Path,
        limit: int,
        next_id_fn,
        pool_extra: int = 0,
    ) -> list[FetchedItem]:
        """Stream timm/oxford-iiit-pet (CC BY-SA 4.0) for real items plus optional pool-only pets."""
        from datasets import load_dataset

        items: list[FetchedItem] = []
        if limit <= 0 and pool_extra <= 0:
            return items
        pool_added = 0
        try:
            ds = load_dataset("timm/oxford-iiit-pet", split="train", streaming=True, trust_remote_code=False)
            it = iter(ds)
            for row in it:
                if len(items) >= limit and pool_added >= pool_extra:
                    break
                img = row.get("image")
                if img is None:
                    continue
                img_id = str(row.get("image_id") or "")
                breed = re.sub(r"_\d+$", "", img_id).replace("_", " ").strip() or "pet"
                species = "cat" if row.get("label_cat_dog") == 0 else "dog"
                title = f"{breed} {species}"
                src_url = f"https://huggingface.co/datasets/timm/oxford-iiit-pet#{img_id or len(items)}"
                if src_url in self.seen_source_urls:
                    continue
                meta = {
                    "source": "oxford_pet",
                    "source_url": src_url,
                    "license": "CC BY-SA 4.0",
                    "attribution": f"Parkhi et al., Oxford-IIIT Pet ({img_id}, CC BY-SA 4.0)",
                    "title": title,
                }
                if len(items) < limit:
                    item_id = next_id_fn()
                    out_path = images_dir / f"{item_id}.jpg"
                    w, h = normalize_and_save(img, out_path, as_png=False)
                    self._add_to_pool("animal", out_path, meta=meta, pool_only=False)
                    items.append(
                        FetchedItem(
                            source="oxford_pet",
                            source_url=src_url,
                            license="CC BY-SA 4.0",
                            tags=["animal"],
                            image_path=out_path,
                            width=w,
                            height=h,
                        )
                    )
                else:
                    fname = self._pool_filename_for_url(src_url)
                    if self._add_bytes_to_pool("animal", fname, img, meta=meta, pool_only=True):
                        pool_added += 1
            del it
            gc.collect()
        except Exception as exc:
            logger.warning("oxford_pet fetch error: %s", exc)
        return items

    def fetch_doclaynet(
        self,
        images_dir: Path,
        limit: int,
        next_id_fn,
    ) -> list[FetchedItem]:
        """Stream docling-project/DocLayNet-v1.2 (CDLA-Permissive-1.0)."""
        from datasets import load_dataset

        cat_to_tags = {
            "scientific_articles": ["paper", "study_notes"],
            "financial_reports": ["charts", "finance"],
            "laws_and_regulations": ["article", "study_notes"],
            "government_tenders": ["article", "form"],
            "manuals": ["study_notes", "article"],
            "patents": ["paper", "study_notes"],
        }
        items: list[FetchedItem] = []
        if limit <= 0:
            return items
        try:
            ds = load_dataset("docling-project/DocLayNet-v1.2", split="validation", streaming=True, trust_remote_code=False)
            it = iter(ds)
            seen_cats: dict[str, int] = {}
            per_cat_cap = max(1, (limit + 5) // 6)
            reserve: list[tuple[Any, dict[str, Any], list[str]]] = []
            for idx, row in enumerate(it):
                if len(items) >= limit or idx > max(200, limit * 40):
                    break
                img = row.get("image")
                meta = row.get("metadata") or {}
                doc_cat = meta.get("doc_category", "scientific_articles")
                if img is None:
                    continue
                tags = list(cat_to_tags.get(doc_cat, ["article"]))
                if seen_cats.get(doc_cat, 0) >= per_cat_cap:
                    if len(reserve) < limit:
                        reserve.append((img, meta, tags))
                    continue
                seen_cats[doc_cat] = seen_cats.get(doc_cat, 0) + 1
                item_id = next_id_fn()
                out_path = images_dir / f"{item_id}.png"
                w, h = normalize_and_save(img, out_path, as_png=True)
                items.append(
                    FetchedItem(
                        source="doclaynet",
                        source_url=f"https://huggingface.co/datasets/docling-project/DocLayNet-v1.2#{meta.get('page_hash', item_id)}",
                        license="CDLA-Permissive-1.0",
                        tags=tags,
                        image_path=out_path,
                        width=w,
                        height=h,
                    )
                )
            for img, meta, tags in reserve:
                if len(items) >= limit:
                    break
                item_id = next_id_fn()
                out_path = images_dir / f"{item_id}.png"
                w, h = normalize_and_save(img, out_path, as_png=True)
                items.append(
                    FetchedItem(
                        source="doclaynet",
                        source_url=f"https://huggingface.co/datasets/docling-project/DocLayNet-v1.2#{meta.get('page_hash', item_id)}",
                        license="CDLA-Permissive-1.0",
                        tags=tags,
                        image_path=out_path,
                        width=w,
                        height=h,
                    )
                )
            del it
            gc.collect()
        except Exception as exc:
            logger.warning("doclaynet fetch error: %s", exc)
        return items

    def fetch_websight(
        self,
        images_dir: Path,
        limit: int,
        next_id_fn,
        allow_heldout: bool = False,
    ) -> list[FetchedItem]:
        """Stream HuggingFaceM4/WebSight v0.1 (CC BY 4.0)."""
        from datasets import load_dataset

        items: list[FetchedItem] = []
        if limit <= 0:
            return items
        try:
            ds = load_dataset("HuggingFaceM4/WebSight", name="v0.1", split="train", streaming=True, trust_remote_code=False)
            it = iter(ds)
            for idx, row in enumerate(it):
                if len(items) >= limit or idx > limit * 10:
                    break
                img = row.get("image")
                html_text = row.get("text") or ""
                if img is None or len(html_text) < 550:
                    continue
                tags = _classify_websight_html(html_text)
                if not allow_heldout and any(t in ("shopping", "recipe", "space") for t in tags):
                    continue
                item_id = next_id_fn()
                out_path = images_dir / f"{item_id}.png"
                w, h = normalize_and_save(img, out_path, as_png=True)
                items.append(
                    FetchedItem(
                        source="websight",
                        source_url=f"https://huggingface.co/datasets/HuggingFaceM4/WebSight#v0.1_{idx}_{item_id}",
                        license="CC BY 4.0",
                        tags=tags,
                        image_path=out_path,
                        width=w,
                        height=h,
                    )
                )
            del it
            gc.collect()
        except Exception as exc:
            logger.warning("websight fetch error: %s", exc)
        return items

    def fetch_arxiv_ccby(
        self,
        images_dir: Path,
        limit: int,
        next_id_fn,
        space_mode: bool = False,
    ) -> list[FetchedItem]:
        """Fetch recent arXiv papers strictly verified as CC BY / CC BY-SA / CC0."""
        items: list[FetchedItem] = []
        if limit <= 0:
            return items

        cat_query = "cat:astro-ph" if space_mode else "cat:cs.LG+OR+cat:cs.CV+OR+cat:cs.CL+OR+cat:math.OC"
        api_url = (
            f"https://export.arxiv.org/api/query?search_query={cat_query}"
            f"&sortBy=submittedDate&sortOrder=descending&start=0&max_results={max(25, limit * 4)}"
        )
        resp = _request_with_retry(api_url, timeout=20)
        if not resp:
            return items

        try:
            root = ET.fromstring(resp.content)
        except Exception as exc:
            logger.warning("arXiv XML parse failed: %s", exc)
            return items

        ns = {"atom": "http://www.w3.org/2005/Atom"}
        entries = root.findall("atom:entry", ns)
        self.rng.shuffle(entries)

        for entry in entries:
            if len(items) >= limit:
                break
            id_el = entry.find("atom:id", ns)
            if id_el is None or not id_el.text:
                continue
            arxiv_id = id_el.text.split("/abs/")[-1].split("v")[0]

            abs_resp = _request_with_retry(f"https://arxiv.org/abs/{arxiv_id}", timeout=15)
            if not abs_resp:
                continue
            m = re.search(r'https?://creativecommons\.org/(?:licenses|publicdomain)/[^"\'<>]+', abs_resp.text)
            if not m:
                continue
            lic_url = m.group(0)
            if "/by/" in lic_url:
                lic_name = "CC BY 4.0"
            elif "/by-sa/" in lic_url:
                lic_name = "CC BY-SA 4.0"
            elif "/zero/" in lic_url:
                lic_name = "CC0 1.0"
            else:
                continue

            pdf_resp = _request_with_retry(f"https://arxiv.org/pdf/{arxiv_id}", timeout=30)
            if not pdf_resp or len(pdf_resp.content) < 2000:
                continue
            try:
                doc = pymupdf.open(stream=pdf_resp.content, filetype="pdf")
                if len(doc) == 0:
                    continue
                page_idx = 1 if (len(doc) > 1 and self.rng.random() < 0.5) else 0
                pix = doc[page_idx].get_pixmap(dpi=150, alpha=False)
                pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                doc.close()
            except Exception as exc:
                logger.warning("Failed rendering arXiv PDF %s: %s", arxiv_id, exc)
                continue

            item_id = next_id_fn()
            out_path = images_dir / f"{item_id}.png"
            w, h = normalize_and_save(pil_img, out_path, as_png=True)
            tags = ["space", "paper"] if space_mode else ["paper", "study_notes"]
            items.append(
                FetchedItem(
                    source="arxiv_ccby",
                    source_url=f"https://arxiv.org/abs/{arxiv_id}",
                    license=lic_name,
                    tags=tags,
                    image_path=out_path,
                    width=w,
                    height=h,
                )
            )
            time.sleep(0.3)
        return items

    def fetch_nasa_space(
        self,
        images_dir: Path,
        limit: int,
        next_id_fn,
        pool_extra: int = 0,
    ) -> list[FetchedItem]:
        """Fetch Public Domain space imagery from NASA Image Library API (real + heldout pool)."""
        items: list[FetchedItem] = []
        if limit <= 0 and pool_extra <= 0:
            return items

        queries = ["nebula", "galaxy", "mars rover", "saturn", "earth from space", "moon surface", "hubble", "jupiter"]
        self.rng.shuffle(queries)
        seen_ids: set[str] = set()
        pool_added = 0

        for page_num in (1, 2, 3):
            if len(items) >= limit and pool_added >= pool_extra:
                break
            for q in queries:
                if len(items) >= limit and pool_added >= pool_extra:
                    break
                resp = _request_with_retry(
                    "https://images-api.nasa.gov/search",
                    params={"q": q, "media_type": "image", "page": page_num},
                    timeout=15,
                )
                if not resp:
                    continue
                raw_items = resp.json().get("collection", {}).get("items", [])
                self.rng.shuffle(raw_items)
                for entry in raw_items:
                    if len(items) >= limit and pool_added >= pool_extra:
                        break
                    data_list = entry.get("data") or []
                    links = entry.get("links") or []
                    if not data_list or not links:
                        continue
                    meta_row = data_list[0]
                    nasa_id = meta_row.get("nasa_id", "")
                    if not nasa_id or nasa_id in seen_ids:
                        continue
                    src_url = f"https://images.nasa.gov/details/{nasa_id}"
                    if src_url in self.seen_source_urls:
                        continue
                    sec_creator = (meta_row.get("secondary_creator") or "").lower()
                    if "copyright" in sec_creator or "getty" in sec_creator or "esa/" in sec_creator:
                        continue
                    img_url = links[0].get("href")
                    if not img_url:
                        continue
                    img_resp = _request_with_retry(img_url, timeout=20)
                    if not img_resp:
                        continue

                    title = re.sub(r"\s+", " ", (meta_row.get("title") or "deep-space astronomy view")).strip()[:80]
                    if _is_unpleasant_title(title):
                        continue
                    pool_meta = {
                        "source": "nasa_images",
                        "source_url": src_url,
                        "license": "Public Domain",
                        "attribution": f"NASA ({nasa_id}, Public Domain)",
                        "title": title,
                    }

                    try:
                        with Image.open(io.BytesIO(img_resp.content)) as pil_img:
                            if min(pil_img.size) < 200:
                                continue
                            seen_ids.add(nasa_id)
                            if len(items) < limit:
                                item_id = next_id_fn()
                                out_path = images_dir / f"{item_id}.jpg"
                                w, h = normalize_and_save(pil_img, out_path, as_png=False)
                                self._add_to_pool("space", out_path, meta=pool_meta, pool_only=False)
                                tags = ["space", "nature"] if "earth" in q else ["space"]
                                items.append(
                                    FetchedItem(
                                        source="nasa_images",
                                        source_url=src_url,
                                        license="Public Domain",
                                        tags=tags,
                                        image_path=out_path,
                                        width=w,
                                        height=h,
                                    )
                                )
                            else:
                                fname = self._pool_filename_for_url(src_url)
                                if self._add_bytes_to_pool("space", fname, pil_img, meta=pool_meta, pool_only=True):
                                    pool_added += 1
                    except Exception:
                        continue
        return items

    def fetch_openfoodfacts(
        self,
        images_dir: Path,
        limit: int,
        next_id_fn,
        pool_extra: int = 0,
    ) -> list[FetchedItem]:
        """Fetch CC BY-SA 3.0 product photos from Open Food Facts (real + heldout shopping pool)."""
        items: list[FetchedItem] = []
        if limit <= 0 and pool_extra <= 0:
            return items

        seen_codes: set[str] = set()
        pool_added = 0
        for page in range(1, 12):
            if len(items) >= limit and pool_added >= pool_extra:
                break
            resp = _request_with_retry(
                "https://world.openfoodfacts.org/api/v2/search",
                params={
                    "fields": "code,product_name,image_front_url",
                    "page_size": 40,
                    "page": page,
                },
                timeout=20,
            )
            if not resp:
                continue
            products = resp.json().get("products", [])
            self.rng.shuffle(products)
            for prod in products:
                if len(items) >= limit and pool_added >= pool_extra:
                    break
                code = str(prod.get("code") or "")
                img_url = prod.get("image_front_url")
                prod_name = re.sub(r"\s+", " ", (prod.get("product_name") or "")).strip()[:80]
                if not code or not img_url or not prod_name or code in seen_codes:
                    continue
                src_url = f"https://world.openfoodfacts.org/product/{code}"
                if src_url in self.seen_source_urls:
                    continue
                img_resp = _request_with_retry(img_url, timeout=15)
                if not img_resp:
                    continue

                pool_meta = {
                    "source": "openfoodfacts",
                    "source_url": src_url,
                    "license": "CC BY-SA 3.0",
                    "attribution": f"Open Food Facts contributors ({prod_name}, CC BY-SA 3.0)",
                    "title": prod_name,
                    "product_name": prod_name,
                }
                try:
                    with Image.open(io.BytesIO(img_resp.content)) as pil_img:
                        if min(pil_img.size) < 180:
                            continue
                        seen_codes.add(code)
                        if len(items) < limit:
                            item_id = next_id_fn()
                            out_path = images_dir / f"{item_id}.jpg"
                            w, h = normalize_and_save(pil_img, out_path, as_png=False)
                            self._add_to_pool("shopping", out_path, meta=pool_meta, pool_only=False)
                            items.append(
                                FetchedItem(
                                    source="openfoodfacts",
                                    source_url=src_url,
                                    license="CC BY-SA 3.0",
                                    tags=["shopping", "food"],
                                    image_path=out_path,
                                    width=w,
                                    height=h,
                                )
                            )
                        else:
                            fname = self._pool_filename_for_url(src_url)
                            if self._add_bytes_to_pool("shopping", fname, pil_img, meta=pool_meta, pool_only=True):
                                pool_added += 1
                except Exception:
                    continue
        return items

    def fetch_wikimedia_commons(
        self,
        images_dir: Path | None,
        category_targets: list[tuple[str, list[str], str, int]],
        next_id_fn=None,
        pool_only: bool = False,
    ) -> list[FetchedItem]:
        """Fetch per-file license-verified images from Wikimedia Commons with pagination.

        category_targets: list of (wiki_category, tags, pool_category, limit)
        """
        items: list[FetchedItem] = []

        for wiki_cat, tags, pool_cat, limit in category_targets:
            if limit <= 0:
                continue
            got = 0
            gcmcontinue: str | None = None
            max_pages = max(2, (limit // 12) + 2)

            for _page_idx in range(max_pages):
                if got >= limit:
                    break
                params: dict[str, Any] = {
                    "action": "query",
                    "generator": "categorymembers",
                    "gcmtitle": wiki_cat,
                    "gcmtype": "file",
                    "gcmlimit": min(50, max(20, limit * 3)),
                    "prop": "imageinfo",
                    "iiprop": "url|extmetadata|mime|size",
                    "iiurlwidth": 1000,
                    "format": "json",
                }
                if gcmcontinue:
                    params["gcmcontinue"] = gcmcontinue

                resp = _request_with_retry(
                    "https://commons.wikimedia.org/w/api.php",
                    params=params,
                    timeout=20,
                )
                if not resp:
                    break
                payload = resp.json()
                pages = list((payload.get("query", {}).get("pages", {}) or {}).values())
                if not pages:
                    break
                self.rng.shuffle(pages)

                for page in pages:
                    if got >= limit:
                        break
                    title = page.get("title", "")
                    if not title:
                        continue
                    iinfo_list = page.get("imageinfo") or []
                    if not iinfo_list:
                        continue
                    ii = iinfo_list[0]
                    mime = ii.get("mime", "")
                    if mime not in ("image/jpeg", "image/png"):
                        continue
                    if ii.get("width", 0) < 300 or ii.get("height", 0) < 250:
                        continue

                    em = ii.get("extmetadata") or {}
                    raw_lic = (em.get("LicenseShortName") or {}).get("value")
                    verified_lic = _is_wm_license_allowed(raw_lic)
                    if not verified_lic:
                        continue

                    src_url = ii.get("descriptionurl") or f"https://commons.wikimedia.org/wiki/{title.replace(' ', '_')}"
                    if src_url in self.seen_source_urls:
                        continue

                    clean_title = _clean_wm_title(title, em, pool_cat)
                    if _is_unpleasant_title(clean_title) or _is_unpleasant_title(title):
                        continue
                    attribution = _clean_wm_attribution(em, verified_lic, title)

                    dl_url = ii.get("thumburl") or ii.get("url")
                    if not dl_url:
                        continue
                    img_resp = _request_with_retry(dl_url, timeout=20)
                    if not img_resp:
                        continue

                    pool_meta = {
                        "source": "wikimedia_commons",
                        "source_url": src_url,
                        "license": verified_lic,
                        "attribution": attribution,
                        "title": clean_title,
                    }

                    try:
                        with Image.open(io.BytesIO(img_resp.content)) as pil_img:
                            if min(pil_img.size) < 200:
                                continue
                            if pool_only or images_dir is None or next_id_fn is None:
                                fname = self._pool_filename_for_url(src_url)
                                if self._add_bytes_to_pool(pool_cat, fname, pil_img, meta=pool_meta, pool_only=True):
                                    got += 1
                            else:
                                item_id = next_id_fn()
                                ext = "png" if mime == "image/png" else "jpg"
                                out_path = images_dir / f"{item_id}.{ext}"
                                w, h = normalize_and_save(pil_img, out_path, as_png=(ext == "png"))
                                self._add_to_pool(pool_cat, out_path, meta=pool_meta, pool_only=False)
                                got += 1
                                items.append(
                                    FetchedItem(
                                        source="wikimedia_commons",
                                        source_url=src_url,
                                        license=verified_lic,
                                        tags=list(tags),
                                        image_path=out_path,
                                        width=w,
                                        height=h,
                                    )
                                )
                    except Exception:
                        continue
                    time.sleep(0.15)

                gcmcontinue = (payload.get("continue") or {}).get("gcmcontinue")
                if not gcmcontinue:
                    break
                time.sleep(0.25)

        return items
