"""v3 profile: composition targets, app-screen tag mapping, theme (dark mode) selection."""

from __future__ import annotations

import random
import re
from typing import Any

from config import ALL_TOPICS, _APP_KEYWORD_PATTERNS, RICO_CATEGORY_TAGS, is_heldout_tags

V3_TOTAL = 9600
V3_SHARES = {"app_screen": 0.42, "rendered": 0.34, "real": 0.24}
V3_APP_SPLIT = {"android_control": 1900, "rico_screen2words": 1840, "aitw": 260}
SETTINGS_SHARE_CAP = 0.06
DARK_MODE_MIN_SHARE = 0.40
DARK_MODE_P = 0.46  # target slightly above the 40% floor
HELDOUT_APP_CAP_SHARE = 0.045  # of app screens (shopping/recipe/space)

TOPICS_V3: tuple[str, ...] = ALL_TOPICS + ("social", "contacts", "photos", "link_card", "ad", "search", "files", "app_store")

V3_APP_SOURCE_METADATA = {
    "rico_screen2words": {
        "name": "RICO-Screen2Words (bevaya/RICO-Screen2Words)",
        "url": "https://huggingface.co/datasets/bevaya/RICO-Screen2Words",
        "license": "CC BY 4.0",
        "attribution": "Wang et al. (Screen2Words captions, CC BY 4.0) over UIUC RICO Android app screenshots (proprietary app UIs).",
    },
    "android_control": {
        "name": "AndroidControl (smolagents/android-control)",
        "url": "https://huggingface.co/datasets/smolagents/android-control",
        "license": "unspecified on HF card (original AndroidControl release: CC BY 4.0)",
        "attribution": "Li et al., On the Effects of Data Scale on UI Control Agents (AndroidControl); smolagents mirror. Proprietary app UIs.",
    },
    "aitw": {
        "name": "Android in the Wild (parquet mirror cjfcsjt/AITW_Single; Chrome web-browsing episodes)",
        "url": "https://huggingface.co/datasets/cjfcsjt/AITW_Single",
        "license": "CC BY 4.0 (AITW_Single HF card: cc-by-4.0; upstream google-research/android_in_the_wild data: CC BY 4.0, code Apache-2.0)",
        "attribution": "Rawles et al., Android in the Wild (Google Research). Proprietary app UIs.",
    },
}

# Package-name fragments -> (tags, readable app name). Matched in order, first hit wins for the app name.
PACKAGE_RULES: tuple[tuple[str, list[str], str], ...] = (
    ("com.android.chrome", ["article"], "Chrome"),
    ("org.mozilla", ["article"], "Firefox"),
    ("com.google.android.apps.maps", ["map", "travel"], "Google Maps"),
    ("com.google.android.gm", ["email"], "Gmail"),
    ("com.google.android.youtube", ["video"], "YouTube"),
    ("com.google.android.apps.youtube", ["video"], "YouTube"),
    ("com.netflix", ["video"], "Netflix"),
    ("com.amazon.mshop", ["shopping"], "Amazon Shopping"),
    ("com.amazon", ["shopping"], "Amazon"),
    ("com.ebay", ["shopping"], "eBay"),
    ("com.walmart", ["shopping"], "Walmart"),
    ("com.etsy", ["shopping"], "Etsy"),
    ("com.target", ["shopping"], "Target"),
    ("com.bestbuy", ["shopping"], "Best Buy"),
    ("com.android.settings", ["settings"], "Settings"),
    ("com.google.android.calendar", ["calendar"], "Google Calendar"),
    ("com.google.android.apps.messaging", ["chat"], "Messages"),
    ("com.whatsapp", ["chat"], "WhatsApp"),
    ("org.telegram", ["chat"], "Telegram"),
    ("com.facebook.orca", ["chat"], "Messenger"),
    ("com.instagram", ["social", "profile"], "Instagram"),
    ("com.facebook.katana", ["social"], "Facebook"),
    ("com.twitter", ["tweet", "social"], "X"),
    ("com.reddit", ["social"], "Reddit"),
    ("com.zhiliaoapp", ["video", "social"], "TikTok"),
    ("com.spotify", ["music"], "Spotify"),
    ("com.google.android.apps.photos", ["photos"], "Google Photos"),
    ("com.google.android.keep", ["study_notes"], "Google Keep"),
    ("com.google.android.apps.docs", ["study_notes"], "Google Docs"),
    ("com.google.android.apps.nexuslauncher", ["homescreen"], "Pixel Launcher"),
    ("com.google.android.googlequicksearchbox", ["search"], "Google"),
    ("com.google.android.deskclock", ["reminder"], "Clock"),
    ("com.android.deskclock", ["reminder"], "Clock"),
    ("com.google.android.contacts", ["contacts"], "Contacts"),
    ("com.android.contacts", ["contacts"], "Contacts"),
    ("com.google.android.dialer", ["contacts"], "Phone"),
    ("com.android.vending", ["app_store"], "Google Play Store"),
    ("com.google.android.documentsui", ["files"], "Files"),
    ("bbc.mobile.news", ["news", "article"], "BBC News"),
)

_V3_EXTRA_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("social", re.compile(r"\b(instagram|facebook|reddit|tiktok|snapchat|pinterest|linkedin|twitter|social\s+media|follow)\b", re.I)),
    ("contacts", re.compile(r"\b(contacts?|phone\s+call|dialer|dial)\b", re.I)),
    ("photos", re.compile(r"\b(photos?|gallery|camera|picture|album\s+of\s+photos)\b", re.I)),
)

# v3: only an explicit settings mention (or the system settings app) yields `settings`.
_SETTINGS_RE = re.compile(r"\b(settings?|preferences|options\s+(?:screen|menu|page))\b", re.I)


def package_info(package: str | None) -> tuple[list[str], str | None]:
    pk = (package or "").lower()
    if not pk:
        return [], None
    for frag, tags, name in PACKAGE_RULES:
        if pk.startswith(frag.lower()) or frag.lower() in pk:
            return list(tags), name
    last = pk.split("/")[0].split(".")[-1]
    return [], last.replace("_", " ").title() if last else None


def extract_app_tags_v3(
    category: str | None,
    text: str,
    app_name: str | None = None,
    package: str | None = None,
) -> list[str]:
    """Map Play category + caption/goal text + package/app name to the tag vocabulary.

    `login`/`form` triggers only come from the text; `settings` needs a literal mention
    or the system settings package. Order: package tags, category tags, keyword tags.
    """
    tags: list[str] = []

    def add(t: str) -> None:
        if t in TOPICS_V3 and t not in tags:
            tags.append(t)

    ptags, pname = package_info(package)
    for t in ptags:
        add(t)
    cat = (category or "").strip().lower()
    for t in RICO_CATEGORY_TAGS.get(cat, []):
        add(t)
    if cat.startswith("game"):
        add("game")
    combined = f"{app_name or ''} {pname or ''} {text or ''}"
    for tag, pat in _APP_KEYWORD_PATTERNS:
        if tag == "settings":
            continue
        if pat.search(combined):
            add(tag)
    for tag, pat in _V3_EXTRA_PATTERNS:
        if pat.search(combined):
            add(tag)
    if "settings" not in tags and (_SETTINGS_RE.search(text or "") or _SETTINGS_RE.search(app_name or "") or "settings" in ptags):
        add("settings")
    # a shopping package alone is too broad when the text clearly describes a different topic
    if len(tags) > 4:
        tags = tags[:4]
    return tags


def choose_dark_mode(rng: random.Random, p: float = DARK_MODE_P) -> bool:
    return rng.random() < p


def dark_mode_share(records: list[dict[str, Any]]) -> tuple[int, int]:
    """Return (dark, total) over rendered records that carry a `theme` field."""
    rend = [r for r in records if r.get("kind") == "rendered" and r.get("theme")]
    return sum(1 for r in rend if r["theme"] == "dark"), len(rend)


def split_leakage(records: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Report held-out topic leakage into train and photo URLs shared across splits."""
    leaks = [r["id"] for r in records if r.get("split") == "train" and is_heldout_tags(r.get("tags", []))]
    url_splits: dict[str, set[str]] = {}
    for r in records:
        urls: list[str] = []
        if r.get("kind") in ("real", "app_screen") and r.get("source_url"):
            urls.append(r["source_url"])
        for e in r.get("embedded", []) or []:
            if e.get("source_url"):
                urls.append(e["source_url"])
        for u in urls:
            url_splits.setdefault(u, set()).add(r["split"])
    shared = [u for u, s in url_splits.items() if len(s) > 1]
    return {"heldout_in_train": leaks, "shared_photos": shared}
