"""Template context, known_text, embedded attribution, and seed_description builders."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from config import is_heldout_tags
from real_sources import RealSourceHarvester
from renderer import image_to_data_uri
from text_corpus import (
    CODE_SNIPPETS,
    ENGLISH_CHATS,
    GENERIC_HANDLES,
    GENERIC_NAMES,
    HINGLISH_HINDI_CHATS,
    MEME_CAPTIONS,
    MULTI_PANEL_MEMES,
    RECIPES_DATA,
    SHOPPING_PRODUCTS,
    SPACE_TWEETS_AND_MEMES,
    STUDY_NOTES_DATA,
    TWEET_TEXTS,
    TWO_PANEL_MEMES,
    TextCorpus,
)

_CAT_TAG_MAP: dict[str, str] = {
    "animal": "animal",
    "food": "food",
    "heldout_food": "food",
    "nature": "nature",
    "sports": "sports",
    "people": "people",
    "reaction": "people",
    "space": "space",
    "shopping": "shopping",
}


@dataclass
class RenderSpec:
    template: str
    context: dict[str, Any]
    tags: list[str]
    known_text: str
    seed_description: str
    license: str
    split: str = "train"
    embedded: list[dict[str, str]] = field(default_factory=list)
    near_dup_pair: RenderSpec | None = None


def _initials(name: str) -> str:
    parts = [p for p in name.strip().split() if p]
    if not parts:
        return "A"
    if len(parts) == 1:
        return parts[0][0].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def _status_chrome(rng: random.Random) -> dict[str, Any]:
    hh = rng.randint(7, 22)
    mm = rng.randint(0, 59)
    return {
        "status_time": f"{hh:02d}:{mm:02d}",
        "battery_pct": rng.randint(18, 99),
        "dark_mode": rng.random() < 0.35,
    }


def _bump_time(hhmm: str) -> str:
    hh, mm = map(int, hhmm.split(":"))
    mm += 1
    if mm >= 60:
        mm = 0
        hh = (hh + 1) % 24
    return f"{hh:02d}:{mm:02d}"


def _choose_non_heldout_split(rng: random.Random) -> str:
    return "val" if rng.random() < 0.05 else "train"


def _combine_licenses(base_licenses: list[str], embedded: list[dict[str, str]]) -> str:
    seen: list[str] = []
    for lic in base_licenses + [e.get("license", "") for e in embedded]:
        clean = (lic or "").strip()
        if clean and clean not in seen:
            seen.append(clean)
    return " + ".join(seen) if seen else "CC0"


def _pick_photo_for_spec(
    harvester: RealSourceHarvester,
    categories: list[str],
    target_split: str,
    rng: random.Random,
    embedded_list: list[dict[str, str]],
    exclude_urls: set[str] | None = None,
    reserve: int = 1,
    keyword_hints: list[str] | None = None,
) -> tuple[str | None, str | None, dict[str, Any]]:
    cats = list(categories)
    picked = harvester.pick_pool_photo(
        cats,
        target_split=target_split,
        rng=rng,
        reserve=reserve,
        exclude_urls=exclude_urls,
        keyword_hints=keyword_hints,
    )
    if picked is None:
        return None, None, {}
    cat, path, meta = picked
    url = meta["source_url"]
    if exclude_urls is not None:
        exclude_urls.add(url)
    if not any(e["source_url"] == url for e in embedded_list):
        embedded_list.append(
            {
                "source_url": url,
                "license": meta.get("license", "Verified"),
                "attribution": meta.get("attribution", ""),
                "title": meta.get("title", cat),
            }
        )
    return cat, image_to_data_uri(path), meta


def _add_cat_tag(tags: list[str], cat: str | None) -> None:
    if not cat:
        return
    mapped = _CAT_TAG_MAP.get(cat)
    if mapped and mapped not in tags:
        tags.append(mapped)


def build_chat_spec(
    rng: random.Random,
    corpus: TextCorpus,
    harvester: RealSourceHarvester,
    heldout_space: bool = False,
    make_pair: bool = False,
    force_lang: str | None = None,
    force_share_meme: bool = False,
    target_split: str | None = None,
) -> RenderSpec:
    split = "heldout" if heldout_space else (target_split or _choose_non_heldout_split(rng))
    reserve = 2 if make_pair else 1
    chrome = _status_chrome(rng)
    use_hinglish = (not heldout_space) and (not force_share_meme) and (force_lang is not None or rng.random() < 0.30)
    use_oasst = (not heldout_space) and (not force_share_meme) and (not use_hinglish) and (rng.random() < 0.25)

    base_lic = "CC0"
    lang_desc = "English"
    if use_hinglish:
        pool = [c for c in HINGLISH_HINDI_CHATS if not force_lang or c["lang"] == force_lang] or HINGLISH_HINDI_CHATS
        convo = rng.choice(pool)
        title = convo["title"]
        msgs = [dict(m) for m in convo["messages"]]
        lang_desc = convo["lang"].capitalize()
    elif use_oasst:
        turns = corpus.pick_oasst_chat()
        title = rng.choice(GENERIC_NAMES)
        msgs = [
            {"me": (i % 2 == 1), "text": t, "time": f"1{i}:2{i}"}
            for i, t in enumerate(turns)
        ]
        base_lic = "Apache-2.0"
        lang_desc = ""
    else:
        convo = rng.choice(ENGLISH_CHATS)
        title = convo["title"]
        msgs = [dict(m) for m in convo["messages"]]

    tags = ["chat"]
    embedded: list[dict[str, str]] = []
    photo_desc = ""
    meme_known = ""

    if heldout_space:
        cat, uri, meta = _pick_photo_for_spec(
            harvester, ["space"], split, rng, embedded, reserve=reserve
        )
        title = "Stargazers Club"
        msgs = [
            {"me": False, "text": "Captured this astronomy image from the feed tonight!", "time": "21:14"},
            {"me": True, "text": "Whoa, the detail looks surreal.", "time": "21:15"},
        ]
        if uri:
            msgs[0]["image_uri"] = uri
            photo_desc = f" The first message contains an embedded space photo of {meta['title']}."
        tags.append("space")
    elif force_share_meme or ((not use_oasst) and (force_lang is None) and rng.random() < 0.25):
        mc = rng.choice(MEME_CAPTIONS)
        cats = ["animal", "reaction", "objects", "nature", "food"]
        rng.shuffle(cats)
        cat, uri, meta = _pick_photo_for_spec(
            harvester, cats, split, rng, embedded, reserve=reserve
        )
        if uri and cat:
            meme_style = rng.choice(["macro", "caption"])
            msgs.insert(
                1 if len(msgs) > 1 else 0,
                {
                    "me": False,
                    "text": "Saw this meme and immediately thought of this chat haha",
                    "time": msgs[0]["time"],
                    "meme_card": {
                        "style": meme_style,
                        "top_text": mc["top"],
                        "bottom_text": mc["bottom"],
                        "image_uri": uri,
                    },
                },
            )
            if "meme" not in tags:
                tags.append("meme")
            _add_cat_tag(tags, cat)
            meme_known = f"{mc['top']} {mc['bottom']}".strip()
            photo_desc = (
                f" One incoming message shares a {meme_style} meme reading '{meme_known}' "
                f"over an embedded photo of {meta['title']}."
            )
    elif (not use_oasst) and (force_lang is None) and rng.random() < 0.55:
        cats = ["animal", "food", "nature", "sports", "people"]
        rng.shuffle(cats)
        cat, uri, meta = _pick_photo_for_spec(
            harvester, cats, split, rng, embedded, reserve=reserve
        )
        if uri and cat:
            msgs.insert(
                1 if len(msgs) > 1 else 0,
                {"me": False, "text": "Sharing this photo I just found!", "time": msgs[0]["time"], "image_uri": uri},
            )
            _add_cat_tag(tags, cat)
            photo_desc = f" One incoming message displays an embedded photo of {meta['title']}."

    ctx = {
        **chrome,
        "title": title,
        "initials": _initials(title),
        "avatar_color": rng.choice(["#0ea5e9", "#8b5cf6", "#10b981", "#f59e0b"]),
        "messages": msgs,
        "subtitle": "online",
    }
    known_parts = [title] + [m["text"] for m in msgs if m.get("text")]
    if meme_known:
        known_parts.append(f"Meme: {meme_known}")
    known_text = " | ".join(known_parts)
    mode_str = "dark-mode" if chrome["dark_mode"] else "light-mode"
    lang_phrase = f" in {lang_desc}" if lang_desc else ""
    desc = (
        f"A {mode_str} mobile messaging app conversation titled '{title}'{lang_phrase} "
        f"with {len(msgs)} chat bubbles.{photo_desc}"
    )
    lic = _combine_licenses([base_lic], embedded)

    pair = None
    if make_pair:
        ctx2 = dict(ctx)
        ctx2["status_time"] = _bump_time(ctx["status_time"])
        msgs2 = [dict(m) for m in msgs]
        msgs2.append({"me": True, "text": "Sounds good!", "time": ctx2["status_time"]})
        ctx2["messages"] = msgs2
        pair = RenderSpec(
            template="chat.html",
            context=ctx2,
            tags=list(tags),
            known_text=known_text + " | Sounds good!",
            seed_description=desc + " Near-duplicate with one extra reply bubble.",
            license=lic,
            split=split,
            embedded=list(embedded),
        )

    return RenderSpec("chat.html", ctx, tags, known_text, desc, lic, split=split, embedded=embedded, near_dup_pair=pair)


def build_tweet_spec(
    rng: random.Random,
    corpus: TextCorpus,
    harvester: RealSourceHarvester,
    heldout_space: bool = False,
    make_pair: bool = False,
    force_share_meme: bool = False,
    target_split: str | None = None,
) -> RenderSpec:
    split = "heldout" if heldout_space else (target_split or _choose_non_heldout_split(rng))
    reserve = 2 if make_pair else 1
    chrome = _status_chrome(rng)
    author = rng.choice(GENERIC_NAMES)
    handle = rng.choice(GENERIC_HANDLES)
    tags = ["tweet"]
    embedded: list[dict[str, str]] = []
    quoted = None
    meme_media = None
    uri = None
    photo_desc = ""
    meme_known = ""

    if heldout_space:
        sp = rng.choice([x for x in SPACE_TWEETS_AND_MEMES if "tweet" in x])
        body = sp["tweet"]
        tags.append("space")
        _, uri, meta = _pick_photo_for_spec(
            harvester, ["space"], split, rng, embedded, reserve=reserve
        )
        if uri:
            photo_desc = f" Attached below the post is an embedded space photo of {meta['title']}."
    elif force_share_meme or rng.random() < 0.28:
        mc = rng.choice(MEME_CAPTIONS)
        cats = ["animal", "reaction", "objects", "nature", "food"]
        rng.shuffle(cats)
        cat, m_uri, meta = _pick_photo_for_spec(
            harvester, cats, split, rng, embedded, reserve=reserve
        )
        body = rng.choice([
            "Still thinking about this one today.",
            "Too accurate not to repost.",
            "Mood for the rest of the week:",
        ])
        if m_uri and cat:
            meme_style = rng.choice(["macro", "caption"])
            meme_media = {
                "style": meme_style,
                "top_text": mc["top"],
                "bottom_text": mc["bottom"],
                "image_uri": m_uri,
            }
            if "meme" not in tags:
                tags.append("meme")
            _add_cat_tag(tags, cat)
            meme_known = f"{mc['top']} {mc['bottom']}".strip()
            photo_desc = (
                f" Attached below the post is a {meme_style} meme reading '{meme_known}' "
                f"over an embedded photo of {meta['title']}."
            )
    else:
        item = rng.choice(TWEET_TEXTS)
        body = item["text"]
        for t in item["tags"]:
            if t not in tags:
                tags.append(t)
        if rng.random() < 0.65:
            pref_cat = item.get("photo_cat")
            cats = [pref_cat] if pref_cat else ["animal", "nature", "food", "people", "sports"]
            if not pref_cat:
                rng.shuffle(cats)
            cat, uri, meta = _pick_photo_for_spec(
                harvester, cats, split, rng, embedded, reserve=reserve
            )
            if uri and cat:
                _add_cat_tag(tags, cat)
                photo_desc = f" Attached below the post is an embedded photo of {meta['title']}."
        if rng.random() < 0.30:
            q_meme = rng.choice(MEME_CAPTIONS)
            q_cats = ["reaction", "animal", "objects"]
            rng.shuffle(q_cats)
            q_exclude = {e["source_url"] for e in embedded}
            q_cat, q_uri, q_meta = _pick_photo_for_spec(
                harvester, q_cats, split, rng, embedded, exclude_urls=q_exclude, reserve=reserve
            )
            quoted = {
                "author": rng.choice(GENERIC_NAMES),
                "handle": rng.choice(GENERIC_HANDLES),
                "text": f"{q_meme['top'].title()} — {q_meme['bottom'].lower()}.",
                "image_uri": q_uri,
            }
            if "meme" not in tags:
                tags.append("meme")
            _add_cat_tag(tags, q_cat)
            if q_uri:
                photo_desc += f" The quoted post includes an embedded photo of {q_meta['title']}."

    likes = rng.randint(42, 4800)
    replies = [
        {
            "author": rng.choice(GENERIC_NAMES),
            "handle": rng.choice(GENERIC_HANDLES),
            "initials": "RK",
            "color": "#10b981",
            "age": "12m",
            "text": rng.choice(["Totally agree with this!", "Wait this made my morning.", "Saving this for later."]),
        }
    ]
    ctx = {
        **chrome,
        "author": author,
        "handle": handle,
        "initials": _initials(author),
        "avatar_color": rng.choice(["#6366f1", "#ec4899", "#0ea5e9"]),
        "body": body,
        "image_uri": uri,
        "meme_media": meme_media,
        "quoted_post": quoted,
        "timestamp": f"{chrome['status_time']} · Dec 18, 2026",
        "views": f"{rng.randint(1, 95)}.{rng.randint(1, 9)}K",
        "replies_count": rng.randint(3, 90),
        "reposts_count": rng.randint(5, 320),
        "likes_count": likes,
        "bookmarks_count": rng.randint(2, 140),
        "liked": rng.random() < 0.4,
        "replies": replies,
    }
    known_text = f"{author} {handle}: {body}"
    if meme_known:
        known_text += f" | Meme: {meme_known}"
    if quoted:
        known_text += f" | Quoted: {quoted['text']}"
    mode_str = "dark-mode" if chrome["dark_mode"] else "light-mode"
    desc = f"A {mode_str} microblog post screen by {author} ({handle}) with engagement counts and a reply.{photo_desc}"
    lic = _combine_licenses(["CC0"], embedded)

    pair = None
    if make_pair:
        ctx2 = dict(ctx)
        ctx2["liked"] = not ctx["liked"]
        ctx2["likes_count"] = likes + 1
        pair = RenderSpec(
            template="tweet.html",
            context=ctx2,
            tags=list(tags),
            known_text=known_text,
            seed_description=desc + " Near-duplicate with toggled like heart.",
            license=lic,
            split=split,
            embedded=list(embedded),
        )
    return RenderSpec("tweet.html", ctx, tags, known_text, desc, lic, split=split, embedded=embedded, near_dup_pair=pair)


def build_meme_spec(
    rng: random.Random,
    harvester: RealSourceHarvester,
    heldout_space: bool = False,
    force_style: str | None = None,
    target_split: str | None = None,
) -> RenderSpec:
    split = "heldout" if heldout_space else (target_split or _choose_non_heldout_split(rng))
    chrome = _status_chrome(rng)
    tags = ["meme"]
    embedded: list[dict[str, str]] = []
    exclude_urls: set[str] = set()

    if heldout_space:
        style = force_style or rng.choice(["macro", "caption", "two_panel"])
        tags.append("space")
        meme_cats = ["space"]
    else:
        style = force_style or rng.choice(["macro", "caption", "two_panel", "multi_panel"])
        meme_cats = ["animal", "reaction", "objects", "nature", "people", "food"]

    def pick_panel_photo() -> tuple[str | None, str | None, dict[str, Any]]:
        cats = list(meme_cats)
        if not heldout_space:
            rng.shuffle(cats)
        return _pick_photo_for_spec(
            harvester, cats, split, rng, embedded, exclude_urls=exclude_urls
        )

    panels: list[dict[str, str]] = []
    header_text = ""
    top_text = ""
    bottom_text = ""
    uri = None

    if style == "multi_panel":
        mp = rng.choice(MULTI_PANEL_MEMES)
        if mp["topic"] != "general" and not heldout_space and mp["topic"] not in tags:
            tags.append(mp["topic"])
        picked_panels = []
        for cap in mp["panels"]:
            cat, p_uri, meta = pick_panel_photo()
            if not p_uri:
                break
            _add_cat_tag(tags, cat)
            picked_panels.append({"image_uri": p_uri, "caption": cap, "title": meta["title"]})
        if len(picked_panels) >= 3:
            if len(picked_panels) == 3:
                picked_panels = picked_panels[:2]
                style = "two_panel"
            else:
                header_text = mp["header"]
                panels = picked_panels
        elif len(picked_panels) == 2:
            header_text = mp["header"]
            panels = picked_panels
            style = "two_panel"
        elif len(picked_panels) == 1:
            style = "caption"
            uri = picked_panels[0]["image_uri"]
            top_text = mp["header"]
            bottom_text = picked_panels[0]["caption"]
        else:
            style = "caption"

    if style == "two_panel" and not panels:
        if heldout_space:
            sp = rng.choice([x for x in SPACE_TWEETS_AND_MEMES if "top" in x])
            header_text = "Cosmic Perspective"
            panel_caps = [sp["top"], sp["bottom"]]
        else:
            tp = rng.choice(TWO_PANEL_MEMES)
            header_text = tp["header"]
            panel_caps = tp["panels"]
            if tp["topic"] != "general" and tp["topic"] not in tags:
                tags.append(tp["topic"])
        picked_panels = []
        for cap in panel_caps:
            cat, p_uri, meta = pick_panel_photo()
            if not p_uri:
                break
            _add_cat_tag(tags, cat)
            picked_panels.append({"image_uri": p_uri, "caption": cap, "title": meta["title"]})
        if len(picked_panels) == 2:
            panels = picked_panels
        elif len(picked_panels) == 1:
            style = "caption"
            uri = picked_panels[0]["image_uri"]
            top_text = header_text
            bottom_text = picked_panels[0]["caption"]
        else:
            style = "caption"

    if style in ("macro", "caption") and uri is None:
        if heldout_space:
            sp = rng.choice([x for x in SPACE_TWEETS_AND_MEMES if "top" in x])
            top_text, bottom_text = sp["top"], sp["bottom"]
        else:
            mc = rng.choice(MEME_CAPTIONS)
            top_text, bottom_text = mc["top"], mc["bottom"]
            if mc["topic"] != "general" and mc["topic"] not in tags:
                tags.append(mc["topic"])
        cat, uri, meta = pick_panel_photo()
        if not uri:
            raise RuntimeError(f"No pool photo available for meme in split={split}")
        _add_cat_tag(tags, cat)

    ctx = {
        **chrome,
        "style": style,
        "header_text": header_text,
        "top_text": top_text,
        "bottom_text": bottom_text,
        "image_uri": uri,
        "panels": [{"image_uri": p["image_uri"], "caption": p["caption"]} for p in panels],
        "likes": f"{rng.randint(1, 19)}.{rng.randint(1, 9)}k",
        "comments": str(rng.randint(15, 420)),
    }

    mode_str = "dark-mode" if chrome["dark_mode"] else "light-mode"
    if style in ("two_panel", "multi_panel"):
        known_text = f"{header_text} | " + " | ".join(p["caption"] for p in panels)
        titles_str = ", ".join(f"{p['title']} ('{p['caption']}')" for p in panels)
        layout_label = "two-panel" if style == "two_panel" else f"{len(panels)}-panel comparison"
        desc = (
            f"A {mode_str} mobile {layout_label} meme titled '{header_text}' "
            f"using embedded photos of {titles_str}."
        )
    else:
        known_text = f"{top_text} {bottom_text}".strip()
        photo_title = embedded[0]["title"] if embedded else "photograph"
        style_label = "Impact-caption macro" if style == "macro" else "caption-above-photo reaction"
        desc = (
            f"A {mode_str} mobile meme ({style_label} style) featuring an embedded photo of "
            f"{photo_title}, reading '{known_text}'."
        )

    lic = _combine_licenses(["CC0"], embedded)
    return RenderSpec("meme.html", ctx, tags, known_text, desc, lic, split=split, embedded=embedded)


def build_notes_spec(
    rng: random.Random,
    corpus: TextCorpus,
    harvester: RealSourceHarvester,
    target_split: str | None = None,
) -> RenderSpec:
    split = target_split or _choose_non_heldout_split(rng)
    chrome = _status_chrome(rng)
    note = rng.choice(STUDY_NOTES_DATA)
    wiki = corpus.pick_wiki()
    handwritten = note["handwritten"] or (rng.random() < 0.45)
    tags = ["study_notes", "handwritten_notes"] if handwritten else ["study_notes"]
    extra = wiki["extract"][:180]
    embedded: list[dict[str, str]] = []
    uri = None
    photo_note = ""

    if rng.random() < 0.30:
        cats = ["nature", "animal", "objects"]
        rng.shuffle(cats)
        cat, uri, meta = _pick_photo_for_spec(harvester, cats, split, rng, embedded)
        if uri and cat:
            _add_cat_tag(tags, cat)
            photo_note = f" Includes an embedded photo of {meta['title']}."

    ctx = {
        **chrome,
        "handwritten": handwritten,
        "course": note["course"],
        "title": note["title"],
        "bullets": note["bullets"],
        "formula": note["formula"],
        "extra_paragraph": extra,
        "image_uri": uri,
    }
    known_text = f"{note['course']} | {note['title']} | " + " ".join(note["bullets"]) + f" | {note['formula']}"
    style_desc = "lined handwritten-style" if handwritten else "clean typed"
    desc = (
        f"A {style_desc} mobile study notes page titled '{note['title']}' with bullet points "
        f"and a highlighted formula.{photo_note}"
    )
    lic = _combine_licenses(["CC BY-SA 4.0"], embedded)
    return RenderSpec("notes.html", ctx, tags, known_text, desc, lic, split=split, embedded=embedded)


def build_article_spec(
    rng: random.Random,
    corpus: TextCorpus,
    harvester: RealSourceHarvester,
    heldout_space: bool = False,
    target_split: str | None = None,
) -> RenderSpec:
    split = "heldout" if heldout_space else (target_split or _choose_non_heldout_split(rng))
    chrome = _status_chrome(rng)
    embedded: list[dict[str, str]] = []

    if heldout_space:
        wiki = corpus.pick_wiki("astronomy", exclude_heldout=False)
        cat, uri, meta = _pick_photo_for_spec(harvester, ["space"], split, rng, embedded)
        tags = ["article", "space"]
        kicker = "Space & Astronomy"
    else:
        wiki = corpus.pick_wiki(exclude_heldout=True)
        wtopic = wiki.get("topic", "").lower()
        if wtopic in ("botany", "ecology", "oceanography"):
            pref = ["nature", "animal"]
        elif wtopic == "athletics":
            pref = ["sports"]
        else:
            pref = ["nature", "sports", "food", "animal", "people"]
            rng.shuffle(pref)
        cat, uri, meta = _pick_photo_for_spec(harvester, pref, split, rng, embedded)
        tags = ["article", "news"]
        _add_cat_tag(tags, cat)
        kicker = wiki.get("topic", "Science").title()

    ext = wiki["extract"]
    mid = max(80, len(ext) // 2)
    split_at = ext.find(". ", mid)
    if split_at == -1:
        paragraphs = [ext]
    else:
        paragraphs = [ext[: split_at + 1], ext[split_at + 2 :]]

    ctx = {
        **chrome,
        "kicker": kicker,
        "title": wiki["title"],
        "author": rng.choice(GENERIC_NAMES),
        "read_time": f"{rng.randint(3, 8)} min read",
        "image_uri": uri,
        "paragraphs": paragraphs,
    }
    known_text = f"{wiki['title']} | " + " ".join(paragraphs)
    photo_note = f" with an embedded header photo of {meta['title']}" if uri and meta else ""
    desc = f"A mobile article reader screen titled '{wiki['title']}' under {kicker}{photo_note}."
    lic = _combine_licenses(["CC BY-SA 4.0"], embedded)
    return RenderSpec("article.html", ctx, tags, known_text, desc, lic, split=split, embedded=embedded)


def build_recipe_spec(rng: random.Random, harvester: RealSourceHarvester) -> RenderSpec:
    split = "heldout"
    chrome = _status_chrome(rng)
    embedded: list[dict[str, str]] = []
    _, uri, meta = _pick_photo_for_spec(harvester, ["heldout_food"], split, rng, embedded)

    # Match recipe to the picked heldout food photo when keywords overlap
    title_low = (meta.get("title") or "").lower()
    scored: list[tuple[int, dict[str, Any]]] = []
    for r in RECIPES_DATA:
        hits = sum(1 for kw in r.get("keywords", []) if kw in title_low)
        scored.append((hits, r))
    best_hits = max(s[0] for s in scored)
    if best_hits > 0:
        rec = rng.choice([r for h, r in scored if h == best_hits])
    else:
        rec = rng.choice(RECIPES_DATA)

    ctx = {**chrome, **rec, "image_uri": uri}
    known_text = f"{rec['title']} | Ingredients: " + ", ".join(rec["ingredients"]) + " | Steps: " + " ".join(rec["steps"])
    photo_note = f" with an embedded photo of {meta['title']}," if uri and meta else ""
    desc = f"A mobile recipe page for '{rec['title']}'{photo_note} showing prep/cook badges, ingredients checklist, and numbered steps."
    lic = _combine_licenses(["CC0"], embedded)
    return RenderSpec("recipe.html", ctx, ["recipe", "food"], known_text, desc, lic, split=split, embedded=embedded)


def build_shop_spec(rng: random.Random, harvester: RealSourceHarvester) -> RenderSpec:
    split = "heldout"
    chrome = _status_chrome(rng)
    embedded: list[dict[str, str]] = []
    _, uri, meta = _pick_photo_for_spec(harvester, ["shopping"], split, rng, embedded)
    if uri and meta.get("product_name"):
        prod = {
            "name": meta["product_name"],
            "category": "Pantry & Grocery",
            "price": f"${rng.randint(2, 14)}.{rng.choice(['49', '90', '99'])}",
            "old_price": f"${rng.randint(15, 19)}.99",
            "rating": f"4.{rng.randint(4, 9)}",
            "reviews": str(rng.randint(120, 950)),
            "highlights": [
                "Verified pantry nutrition label",
                "Sustainably sourced ingredients",
                "Same-day grocery delivery available",
            ],
        }
        tags = ["shopping", "food"]
        photo_note = f" featuring an embedded product photo of {meta['title']},"
    else:
        prod = dict(rng.choice(SHOPPING_PRODUCTS))
        uri = None
        embedded.clear()
        tags = ["shopping"]
        photo_note = ""
    ctx = {**chrome, **prod, "image_uri": uri, "cart_count": rng.randint(1, 5)}
    known_text = f"{prod['name']} | {prod['price']} | " + " ".join(prod["highlights"])
    desc = (
        f"A mobile e-commerce product page for '{prod['name']}'{photo_note} "
        f"displaying price {prod['price']}, star rating, highlights, and Add to Cart button."
    )
    lic = _combine_licenses(["CC0"], embedded)
    return RenderSpec("shop.html", ctx, tags, known_text, desc, lic, split=split, embedded=embedded)


def build_receipt_spec(rng: random.Random, target_split: str | None = None) -> RenderSpec:
    split = target_split or _choose_non_heldout_split(rng)
    chrome = _status_chrome(rng)
    merchants = [
        ("GreenLeaf Roasters", [("Oat Latte", "$4.75"), ("Almond Croissant", "$3.95")], "$0.78", "$9.48"),
        ("Metro City Transit", [("Day Pass Zone 1-2", "$6.50"), ("Express Upgrade", "$2.00")], "$0.00", "$8.50"),
        ("Corner Bookshop", [("Pocket Notebook", "$7.20"), ("Gel Ink Pen Pack", "$4.80")], "$1.08", "$13.08"),
    ]
    merchant, raw_items, tax, total = rng.choice(merchants)
    items = [{"qty": 1, "name": n, "price": p} for n, p in raw_items]
    ref_id = f"TXN-{rng.randint(100000, 999999)}"
    method = rng.choice(["UPI •••• 4821", "Debit Card •• 9014", "Wallet Balance"])
    ctx = {
        **chrome,
        "merchant": merchant,
        "items": items,
        "tax": tax,
        "total": total,
        "timestamp": f"Dec 18, 2026 · {chrome['status_time']}",
        "ref_id": ref_id,
        "method": method,
    }
    known_text = f"Payment Successful {total} Paid to {merchant} | " + ", ".join(f"{i['name']} {i['price']}" for i in items)
    desc = f"A mobile payment confirmation and itemized receipt screen for {total} paid to {merchant}."
    return RenderSpec("receipt.html", ctx, ["receipt", "payment"], known_text, desc, "CC0", split=split)


def build_ticket_spec(rng: random.Random, target_split: str | None = None) -> RenderSpec:
    split = target_split or _choose_non_heldout_split(rng)
    chrome = _status_chrome(rng)
    routes = [
        ("Flight Boarding Pass", "SkyLine Air SL-412", "BLR", "Bengaluru", "DEL", "New Delhi", "2h 45m", "14A · Gate 9", "1,740 km"),
        ("Rail E-Ticket", "Northern Express 1204", "LON", "London", "EDI", "Edinburgh", "4h 22m", "Coach C · Seat 32", "645 km"),
        ("Intercity Bus Pass", "Valley Coach V-88", "SFO", "San Francisco", "LAX", "Los Angeles", "6h 15m", "Deck 1 · 08B", "615 km"),
    ]
    kind_label, carrier, oc, ocity, dc, dcity, dur, seat, dist = rng.choice(routes)
    ctx = {
        **chrome,
        "kind_label": kind_label,
        "carrier": carrier,
        "origin_code": oc,
        "origin_city": ocity,
        "dest_code": dc,
        "dest_city": dcity,
        "duration": dur,
        "date": "22 Dec 2026",
        "depart_time": chrome["status_time"],
        "seat": seat,
        "distance": dist,
    }
    known_text = f"{kind_label} {carrier} {oc} {ocity} to {dc} {dcity} Seat {seat}"
    desc = f"A mobile travel ticket and route map screen showing a {kind_label} from {ocity} ({oc}) to {dcity} ({dc})."
    return RenderSpec("ticket.html", ctx, ["travel", "ticket", "map"], known_text, desc, "CC0", split=split)


def build_code_spec(rng: random.Random, target_split: str | None = None) -> RenderSpec:
    split = target_split or _choose_non_heldout_split(rng)
    chrome = _status_chrome(rng)
    snip = rng.choice(CODE_SNIPPETS)
    ctx = {**chrome, **snip}
    known_text = f"{snip['filename']} ({snip['lang']}) | {snip['code']}"
    desc = f"A mobile code editor and terminal screen showing {snip['lang']} source code in {snip['filename']} and pytest output."
    return RenderSpec("code.html", ctx, ["code"], known_text, desc, "CC0", split=split)


def build_sports_spec(
    rng: random.Random,
    harvester: RealSourceHarvester,
    target_split: str | None = None,
) -> RenderSpec:
    split = target_split or _choose_non_heldout_split(rng)
    chrome = _status_chrome(rng)
    embedded: list[dict[str, str]] = []
    _, uri, meta = _pick_photo_for_spec(harvester, ["sports"], split, rng, embedded)
    ctx = {
        **chrome,
        "league": rng.choice(["Premier Cup · Matchday 18", "City Athletics League", "National Championship Finals"]),
        "match_clock": rng.choice(["74'", "Q3 04:12", "Final"]),
        "team_a": "United Club",
        "team_a_short": "UCL",
        "team_b": "Rovers",
        "team_b_short": "RVR",
        "score_a": rng.randint(0, 4),
        "score_b": rng.randint(0, 4),
        "stats": [
            {"a": "54%", "label": "Possession", "b": "46%"},
            {"a": "11", "label": "Attempts", "b": "8"},
            {"a": "412", "label": "Passes", "b": "358"},
        ],
        "image_uri": uri,
    }
    known_text = f"{ctx['league']} {ctx['team_a']} {ctx['score_a']} - {ctx['score_b']} {ctx['team_b']}"
    photo_note = f" and an embedded sports photo of {meta['title']}." if uri and meta else "."
    desc = f"A mobile live sports scoreboard screen showing match stats{photo_note}"
    lic = _combine_licenses(["CC0"], embedded)
    return RenderSpec("sports.html", ctx, ["sports"], known_text, desc, lic, split=split, embedded=embedded)


def build_music_spec(
    rng: random.Random,
    harvester: RealSourceHarvester,
    target_split: str | None = None,
) -> RenderSpec:
    split = target_split or _choose_non_heldout_split(rng)
    chrome = _status_chrome(rng)
    is_podcast = rng.random() < 0.4
    embedded: list[dict[str, str]] = []
    cats = ["nature", "people", "objects"]
    rng.shuffle(cats)
    _, uri, meta = _pick_photo_for_spec(harvester, cats, split, rng, embedded)
    if is_podcast:
        title = "Ep. 42: Inside Acoustic Concert Halls"
        artist = "Sound & Science Podcast"
        tags = ["music", "podcast"]
    else:
        title = rng.choice(["Midnight Rain on Rooftops", "Golden Hour Acoustic", "Subway Jazz Sessions"])
        artist = rng.choice(GENERIC_NAMES)
        tags = ["music"]
    ctx = {
        **chrome,
        "kind_label": "Podcast Player" if is_podcast else "SoundWave",
        "title": title,
        "artist": artist,
        "elapsed": "14:22" if is_podcast else "01:48",
        "total_time": "38:10" if is_podcast else "03:54",
        "image_uri": uri,
        "up_next": [
            {"title": "Dawn Over Alpine Lakes", "dur": "04:12"},
            {"title": "Coffeehouse Lo-Fi #9", "dur": "02:58"},
        ],
    }
    known_text = f"NOW PLAYING {title} - {artist}"
    art_note = f" Cover artwork displays an embedded photo of {meta['title']}." if uri and meta else ""
    desc = (
        f"A mobile {'podcast' if is_podcast else 'music'} player screen playing '{title}' by {artist} "
        f"with playback controls and Up Next queue.{art_note}"
    )
    lic = _combine_licenses(["CC0"], embedded)
    return RenderSpec("music.html", ctx, tags, known_text, desc, lic, split=split, embedded=embedded)


def build_game_spec(rng: random.Random, target_split: str | None = None) -> RenderSpec:
    split = target_split or _choose_non_heldout_split(rng)
    chrome = _status_chrome(rng)
    words = [("CRANE", "hit"), ("SLATE", "near"), ("AUDIO", "miss")]
    grid = []
    for word, bias in words:
        for i, ch in enumerate(word):
            state = "hit" if (bias == "hit" and i % 2 == 0) else ("near" if i == 2 else "miss")
            grid.append({"ch": ch, "state": state})
    players = [
        {"name": rng.choice(GENERIC_NAMES), "score": rng.randint(1400, 1900)},
        {"name": rng.choice(GENERIC_NAMES), "score": rng.randint(900, 1390)},
        {"name": rng.choice(GENERIC_NAMES), "score": rng.randint(500, 890)},
    ]
    ctx = {**chrome, "grid": grid, "streak": rng.randint(3, 28), "round_no": rng.randint(100, 999), "players": players}
    known_text = f"Daily Word Grid Streak {ctx['streak']} Leaderboard " + " ".join(p["name"] for p in players)
    desc = "A mobile word puzzle game screen with colored letter tiles, a score leaderboard, and an on-screen keyboard."
    return RenderSpec("game.html", ctx, ["game"], known_text, desc, "CC0", split=split)


def build_settings_spec(rng: random.Random, target_split: str | None = None) -> RenderSpec:
    split = target_split or _choose_non_heldout_split(rng)
    chrome = _status_chrome(rng)
    items = [
        {"icon": "📶", "color": "#2563eb", "title": "Wi-Fi", "subtitle": "Connected to HomeFiber_5G", "has_toggle": True, "on": True},
        {"icon": "ᛒ", "color": "#0ea5e9", "title": "Bluetooth", "subtitle": "On · 2 devices paired", "has_toggle": True, "on": True},
        {"icon": "🌙", "color": "#6366f1", "title": "Dark Theme", "subtitle": "Follow system schedule", "has_toggle": True, "on": chrome["dark_mode"]},
        {"icon": "🔔", "color": "#f59e0b", "title": "Notifications", "subtitle": "App alerts & Do Not Disturb", "has_toggle": False, "on": False},
        {"icon": "🔋", "color": "#16a34a", "title": "Battery", "subtitle": f"{chrome['battery_pct']}% · About 11 hr left", "has_toggle": False, "on": False},
        {"icon": "💾", "color": "#64748b", "title": "Storage", "subtitle": "64.2 GB used of 128 GB", "has_toggle": False, "on": False},
        {"icon": "🔒", "color": "#dc2626", "title": "Privacy & Security", "subtitle": "Screen lock, permissions", "has_toggle": False, "on": False},
    ]
    ctx = {**chrome, "items": items}
    known_text = "Settings | " + " | ".join(f"{i['title']} {i['subtitle']}" for i in items)
    desc = "A mobile system Settings screen listing Wi-Fi, Bluetooth, Dark Theme toggles, Battery, and Storage."
    return RenderSpec("settings.html", ctx, ["settings"], known_text, desc, "CC0", split=split)


def build_notification_spec(rng: random.Random, target_split: str | None = None) -> RenderSpec:
    split = target_split or _choose_non_heldout_split(rng)
    chrome = _status_chrome(rng)
    notifications = [
        {"app": "PulseChat", "age": "2m ago", "title": rng.choice(GENERIC_NAMES), "body": "Sent a photo: Are we still on for coffee at 5?"},
        {"app": "CloudMail", "age": "18m ago", "title": "Flight itinerary confirmed", "body": "Your boarding pass for Dec 22 is ready in TripPass."},
        {"app": "AgendaDay", "age": "35m ago", "title": "Reminder: Project Review", "body": "Starts in 25 minutes · Room 3B"},
    ]
    ctx = {**chrome, "date_label": "Friday, December 18", "notifications": notifications}
    known_text = f"{chrome['status_time']} Friday, December 18 | " + " | ".join(f"{n['app']}: {n['title']} {n['body']}" for n in notifications)
    desc = "A mobile lock screen and notification shade showing stacked chat, email, and calendar alerts above a 4-icon app dock."
    return RenderSpec("notification.html", ctx, ["notification", "homescreen", "chat"], known_text, desc, "CC0", split=split)


def build_form_spec(rng: random.Random, target_split: str | None = None) -> RenderSpec:
    split = target_split or _choose_non_heldout_split(rng)
    chrome = _status_chrome(rng)
    is_login = rng.random() < 0.55
    if is_login:
        ctx = {
            **chrome,
            "badge_char": "P",
            "title": "Welcome back",
            "subtitle": "Sign in to your account to continue syncing",
            "fields": [{"label": "Email address", "value": "alex.rivera@example.org"}, {"label": "Password", "value": "••••••••••••"}],
            "cta": "Sign In",
            "footer_text": "Forgot password? · Create a new account",
        }
        tags = ["form", "login"]
    else:
        ctx = {
            **chrome,
            "badge_char": "F",
            "title": "Workshop Registration",
            "subtitle": "Fill out your details to reserve a seat",
            "fields": [
                {"label": "Full Name", "value": rng.choice(GENERIC_NAMES)},
                {"label": "Email", "value": "participant@example.org"},
                {"label": "Track", "value": "Computer Vision & Mobile ML"},
            ],
            "cta": "Submit Registration",
            "footer_text": "Confirmation sent immediately upon submit",
        }
        tags = ["form"]
    known_text = f"{ctx['title']} | {ctx['subtitle']} | " + " | ".join(f"{f['label']}: {f['value']}" for f in ctx["fields"])
    desc = f"A mobile {'login' if is_login else 'registration'} form screen titled '{ctx['title']}' with input fields and a submit button."
    return RenderSpec("form.html", ctx, tags, known_text, desc, "CC0", split=split)


def build_video_spec(
    rng: random.Random,
    harvester: RealSourceHarvester,
    target_split: str | None = None,
) -> RenderSpec:
    split = target_split or _choose_non_heldout_split(rng)
    chrome = _status_chrome(rng)
    embedded: list[dict[str, str]] = []
    cats = ["nature", "animal", "sports", "food"]
    rng.shuffle(cats)
    cat, uri, meta = _pick_photo_for_spec(harvester, cats, split, rng, embedded)
    tags = ["video"]
    _add_cat_tag(tags, cat)

    cat_titles = {
        "nature": "Exploring Outdoor Scenic Landscapes (4K)",
        "food": "Street Food & Bakery Tour Through Old Town Markets",
        "sports": "Championship Highlights & Tactical Breakdown",
        "animal": "Animal Companions & Wildlife Moments (4K)",
    }
    title = cat_titles.get(cat or "", "Weekend Field Documentary (4K)")
    ctx = {
        **chrome,
        "title": title,
        "views": f"{rng.randint(12, 420)}K",
        "age": "3 days ago",
        "channel": rng.choice(GENERIC_NAMES) + " Studios",
        "subs": "184K subscribers",
        "image_uri": uri,
        "up_next": [
            {"title": "Behind the Lens: Field Audio Recording", "channel": "FieldNotes", "dur": "11:24"},
            {"title": "Weekend Camera Bag Essentials", "channel": "LightCraft", "dur": "08:05"},
        ],
    }
    known_text = f"{title} | {ctx['channel']} | UP NEXT " + " ".join(u["title"] for u in ctx["up_next"])
    thumb_note = f" The video player frame shows an embedded photo of {meta['title']}." if uri and meta else ""
    desc = (
        f"A mobile video streaming player screen playing '{title}' with channel subscribe row "
        f"and Up Next recommendations.{thumb_note}"
    )
    lic = _combine_licenses(["CC0"], embedded)
    return RenderSpec("video.html", ctx, tags, known_text, desc, lic, split=split, embedded=embedded)


def build_profile_spec(
    rng: random.Random,
    harvester: RealSourceHarvester,
    target_split: str | None = None,
) -> RenderSpec:
    split = target_split or _choose_non_heldout_split(rng)
    chrome = _status_chrome(rng)
    name = rng.choice(GENERIC_NAMES)
    handle = rng.choice(GENERIC_HANDLES)
    embedded: list[dict[str, str]] = []
    exclude_urls: set[str] = set()

    av_cats = ["people", "animal", "reaction"]
    rng.shuffle(av_cats)
    _, av_uri, av_meta = _pick_photo_for_spec(
        harvester, av_cats, split, rng, embedded, exclude_urls=exclude_urls
    )

    grid_uris: list[str] = []
    grid_titles: list[str] = []
    grid_cats: set[str] = set()
    for _ in range(6):
        g_cats = ["animal", "nature", "food", "sports", "objects"]
        rng.shuffle(g_cats)
        c, u, g_meta = _pick_photo_for_spec(
            harvester, g_cats, split, rng, embedded, exclude_urls=exclude_urls
        )
        if u and c:
            grid_uris.append(u)
            grid_titles.append(g_meta["title"])
            mapped = _CAT_TAG_MAP.get(c)
            if mapped:
                grid_cats.add(mapped)

    tags = ["profile"] + sorted(list(grid_cats))[:2]
    ctx = {
        **chrome,
        "handle": handle,
        "display_name": name,
        "initials": _initials(name),
        "avatar_uri": av_uri,
        "posts_count": rng.randint(24, 380),
        "followers": f"{rng.randint(1, 28)}.{rng.randint(1, 9)}K",
        "following": rng.randint(120, 640),
        "bio": "Field photographer, coffee enthusiast, and weekend hiker. Sharing everyday moments.",
        "grid_uris": grid_uris,
    }
    known_text = f"{name} {handle} | {ctx['bio']}"
    av_note = f" with an avatar photo of {av_meta['title']}," if av_uri and av_meta else ""
    grid_note = (
        f" and a 3-column photo grid displaying embedded photos of {', '.join(grid_titles)}."
        if grid_titles
        else " and a 3-column photo grid."
    )
    desc = f"A mobile social profile screen for {name} ({handle}) showing follower stats, bio,{av_note}{grid_note}"
    lic = _combine_licenses(["CC0"], embedded)
    return RenderSpec("profile.html", ctx, tags, known_text, desc, lic, split=split, embedded=embedded)


def build_charts_spec(rng: random.Random, target_split: str | None = None) -> RenderSpec:
    split = target_split or _choose_non_heldout_split(rng)
    chrome = _status_chrome(rng)
    is_expense = rng.random() < 0.45
    pts_y = [rng.randint(25, 110) for _ in range(8)]
    pts_str = " ".join(f"{15 + i * 44},{y}" for i, y in enumerate(pts_y))
    neg = rng.random() < 0.25
    if is_expense:
        ctx = {
            **chrome,
            "metric_label": "Monthly Budget Spent",
            "metric_value": "$1,482.50",
            "delta_text": "-8.4% vs last month",
            "negative": False,
            "chart_title": "Weekly Spending Trend",
            "svg_points": pts_str,
            "rows": [
                {"label": "Groceries & Markets", "value": "$462.10"},
                {"label": "Transit & Fuel", "value": "$184.00"},
                {"label": "Utilities & Internet", "value": "$215.40"},
            ],
        }
    else:
        ctx = {
            **chrome,
            "metric_label": "Index Portfolio Balance",
            "metric_value": "$24,910.40",
            "delta_text": "-1.24% today" if neg else "+2.86% this week",
            "negative": neg,
            "chart_title": "6-Month Performance",
            "svg_points": pts_str,
            "rows": [
                {"label": "Global Equity ETF", "value": "$14,200.00"},
                {"label": "Short-Term Bonds", "value": "$6,410.40"},
                {"label": "Cash Reserve", "value": "$4,300.00"},
            ],
        }
    known_text = f"{ctx['metric_label']} {ctx['metric_value']} {ctx['delta_text']} | " + " ".join(f"{r['label']} {r['value']}" for r in ctx["rows"])
    desc = f"A mobile finance and chart screen displaying '{ctx['metric_label']}' at {ctx['metric_value']}, a line chart, and category breakdown."
    return RenderSpec("charts.html", ctx, ["charts", "finance"], known_text, desc, "CC0", split=split)


def build_calendar_spec(rng: random.Random, target_split: str | None = None) -> RenderSpec:
    split = target_split or _choose_non_heldout_split(rng)
    chrome = _status_chrome(rng)
    dows = ["M", "T", "W", "T", "F", "S", "S"]
    days = [{"dow": d, "num": 14 + i, "active": i == 4} for i, d in enumerate(dows)]
    events = [
        {"time": "09:30 – 10:15", "title": "Team Standup & Sprint Triage", "location": "Video Call", "color": "#2563eb"},
        {"time": "13:00 – 14:00", "title": "Dentist Checkup Reminder", "location": "Oakwood Clinic", "color": "#16a34a"},
        {"time": "17:30 – 18:30", "title": "Evening Run + Stretch", "location": "Riverside Park", "color": "#f59e0b"},
        {"time": "20:00", "title": "Reminder: Submit Monthly Report", "location": "Task checklist", "color": "#ec4899"},
    ]
    ctx = {**chrome, "days": days, "events": events}
    known_text = "December 2026 AGENDA & REMINDERS | " + " | ".join(f"{e['time']} {e['title']}" for e in events)
    desc = "A mobile calendar and reminders screen showing a weekly date strip and color-coded daily schedule cards."
    return RenderSpec("calendar.html", ctx, ["calendar", "reminder"], known_text, desc, "CC0", split=split)


def build_email_spec(rng: random.Random, target_split: str | None = None) -> RenderSpec:
    split = target_split or _choose_non_heldout_split(rng)
    chrome = _status_chrome(rng)
    sender = rng.choice(GENERIC_NAMES)
    templates = [
        (
            "Updated Notes & Reading List for Friday",
            "Hi team,\n\nI've uploaded the annotated summary slides and the reading list for this week's seminar. Let me know if you want me to cover section 3.\n\nBest,\n" + sender,
            "seminar_notes_v2.pdf",
            ["email", "study_notes"],
        ),
        (
            "Order Receipt & Dispatch Confirmation #88412",
            "Hello,\n\nThank you for your payment of $38.50. Your courier tracking number has been generated and your itemized receipt is attached below.\n\nRegards,\nBilling Desk",
            "receipt_88412.pdf",
            ["email", "receipt"],
        ),
    ]
    subj, body, attach, tags = rng.choice(templates)
    ctx = {
        **chrome,
        "subject": subj,
        "sender_name": sender,
        "initials": _initials(sender),
        "sender_email": sender.lower().replace(" ", ".") + "@example.org",
        "age": "10:15 AM",
        "body": body,
        "attachment": attach,
    }
    known_text = f"{subj} | From: {sender} | {body}"
    desc = f"A mobile email reader screen showing a message from {sender} with subject '{subj}' and an attached PDF."
    return RenderSpec("email.html", ctx, tags, known_text, desc, "CC0", split=split)


def build_quote_spec(
    rng: random.Random,
    corpus: TextCorpus,
    harvester: RealSourceHarvester,
    target_split: str | None = None,
) -> RenderSpec:
    split = target_split or _choose_non_heldout_split(rng)
    chrome = _status_chrome(rng)
    q = corpus.pick_quote()
    embedded: list[dict[str, str]] = []
    uri = None
    meta: dict[str, Any] = {}
    tags = ["quote"]

    if rng.random() < 0.55:
        cats = ["nature", "people"]
        rng.shuffle(cats)
        cat, uri, meta = _pick_photo_for_spec(harvester, cats, split, rng, embedded)
        _add_cat_tag(tags, cat)

    grads = [
        "linear-gradient(155deg, #0f172a, #1e3a8a, #0d9488)",
        "linear-gradient(155deg, #3b0764, #7e22ce, #db2777)",
        "linear-gradient(155deg, #064e3b, #047857, #0284c7)",
    ]
    ctx = {
        **chrome,
        "quote": q["quote"],
        "author": q["author"],
        "gradient": rng.choice(grads),
        "image_uri": uri,
    }
    known_text = f"“{q['quote']}” — {q['author']}"
    bg_note = (
        f" over an embedded background photo of {meta['title']}."
        if uri and meta
        else " on a gradient background."
    )
    desc = f"A mobile quote card displaying '{q['quote']}' attributed to {q['author']}{bg_note}"
    lic = _combine_licenses(["Public Domain"], embedded)
    return RenderSpec("quote.html", ctx, tags, known_text, desc, lic, split=split, embedded=embedded)


def build_accidental_spec(rng: random.Random, target_split: str | None = None) -> RenderSpec:
    split = target_split or _choose_non_heldout_split(rng)
    chrome = _status_chrome(rng)
    mode = rng.choice(["keyboard", "loading", "blank", "error"])
    if mode == "keyboard":
        title = rng.choice(["wait let me check the", "where did we park|", "search notes..."])
        subtitle = ""
        known_text = f"Search or Draft | {title}"
        desc = "An accidental mobile screenshot showing a half-open soft keyboard covering the bottom half of a draft input box."
        tags = ["accidental", "chat"]
    elif mode == "loading":
        title = rng.choice(["Loading feed...", "Syncing photos...", "Connecting..."])
        subtitle = "Please wait a moment"
        known_text = f"{title} {subtitle}"
        desc = f"An accidental mobile screenshot caught on a loading spinner screen saying '{title}'."
        tags = ["accidental"]
    elif mode == "blank":
        title = rng.choice(["", "Nothing here yet"])
        subtitle = ""
        known_text = title
        desc = "An accidental mostly blank mobile screenshot with only the top status bar and an empty viewport."
        tags = ["accidental"]
    else:
        title = rng.choice(["Connection Error", "Request Timed Out", "Something went wrong"])
        subtitle = "Unable to reach the server right now. Check your connection and try again."
        known_text = f"{title} | {subtitle} | Cancel Retry"
        desc = f"A mobile error dialog popup reading '{title}' with Cancel and Retry buttons."
        tags = ["accidental"]

    ctx = {**chrome, "mode": mode, "title": title, "subtitle": subtitle}
    return RenderSpec("accidental.html", ctx, tags, known_text, desc, "CC0", split=split)
