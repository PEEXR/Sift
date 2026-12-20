"""v3 spec builders for rendered phone screenshots (realistic chrome, photos, quote posts, group chats, ...).

Every builder returns a V3Spec. `split` is provisional ("train"/"val"/"heldout"); the assemble stage re-draws
val deterministically while keeping photos split-exclusive (same rules as v2).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import rendered_specs as v2
import text_pool_v3 as tp
from config_v3 import DARK_MODE_P, choose_dark_mode
from real_sources import RealSourceHarvester
from renderer_v3 import pick_viewport
from text_corpus import (
    SPACE_TWEETS_AND_MEMES,
    TextCorpus,
)

_pick = v2._pick_photo_for_spec  # (harvester, cats, split, rng, embedded, exclude_urls=None, reserve=1, keyword_hints=None)
_add_cat_tag = v2._add_cat_tag
_lic = v2._combine_licenses


@dataclass
class V3Spec:
    template: str
    context: dict[str, Any]
    tags: list[str]
    known_text: str
    seed_description: str
    license: str
    split: str = "train"
    embedded: list[dict[str, str]] = field(default_factory=list)
    family: str = ""
    post: dict[str, Any] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)  # e.g. ["keyboard", "shade", "partial_scroll", "nested"]
    extra: dict[str, Any] = field(default_factory=dict)  # manifest extras (theme etc.)

    @property
    def dark(self) -> bool:
        return bool(self.context.get("dark_mode"))


# ------------------------------------------------------------------------------------ chrome
_SHADE_NOTIFS = [
    ("Messages", "Meera", "Are you coming tonight?"), ("Mail", "Weekly digest", "Your summary for this week is ready"),
    ("Calendar", "Team sync", "Starts in 15 minutes"), ("Delivery", "Parcel update", "Out for delivery, arriving today"),
    ("Bank", "Payment received", "A transfer of 1,200 was credited to your account"), ("Reminders", "Drink water", "Time for a glass of water"),
    ("Chat", "Rohan", "sent a photo"), ("Weather", "Rain expected", "Light rain from 5 pm, carry an umbrella"),
]
_TILES = ["Wi-Fi", "Bluetooth", "Flashlight", "Auto-rotate", "Battery Saver", "Airplane mode", "Do Not Disturb", "Hotspot"]


def chrome_v3(rng: random.Random, dark: bool | None = None, allow_shade: bool = True) -> dict[str, Any]:
    hh, mm = rng.randint(6, 23), rng.randint(0, 59)
    ctx: dict[str, Any] = {
        "dark_mode": choose_dark_mode(rng) if dark is None else dark,
        "status_time": f"{hh:02d}:{mm:02d}",
        "battery_pct": rng.randint(9, 100),
        "punch": rng.random() < 0.55,
        "nav_buttons": rng.random() < 0.2,
        "sb_notifs": rng.choice([[], [], [], ["M"], ["▶", "M"], ["f"], ["✉", "•"]]),
        "sb_5g": rng.random() < 0.3,
        "wifi_on": rng.random() < 0.85,
        "scroll_off": rng.choice([0, 0, 0, 40, 90, 150, 220, 300, 420]),
        "_viewport": pick_viewport(rng),
    }
    return ctx


def maybe_shade(rng: random.Random, spec: V3Spec, p: float = 0.05) -> None:
    if rng.random() >= p:
        return
    notifs = rng.sample(_SHADE_NOTIFS, 3)
    tiles = rng.sample(_TILES, 8)
    on = set(rng.sample(range(8), 3))
    ctx = spec.context
    ctx["shade"] = {
        "date": "Friday, December 18",
        "tiles": [{"label": t, "on": i in on} for i, t in enumerate(tiles)],
        "notifs": [{"app": a, "title": t, "body": b, "age": rng.choice(["now", "2m", "9m", "1h"])} for a, t, b in notifs],
    }
    spec.known_text += " | Notification shade: " + " | ".join(f"{a}: {t} {b}" for a, t, b in notifs)
    spec.seed_description += " A notification shade with quick-settings tiles and three notifications is pulled down over the top of the screen."
    if "notification" not in spec.tags:
        spec.tags.append("notification")
    spec.flags.append("shade")


def _mode(ctx: dict[str, Any]) -> str:
    return "dark-mode" if ctx.get("dark_mode") else "light-mode"


def _k(n: int) -> str:
    return f"{n / 1000:.1f}K" if n >= 1000 else str(n)


def _split(rng: random.Random, heldout: bool = False) -> str:
    return "heldout" if heldout else ("val" if rng.random() < 0.05 else "train")


def _cap_tags(tags: list[str], limit: int = 5) -> list[str]:
    out: list[str] = []
    for t in tags:
        if t not in out:
            out.append(t)
    return out[:limit]


# ------------------------------------------------------------------------------------ tweets
def _persona(rng: random.Random) -> dict[str, Any]:
    name, handle = tp.person(rng)
    return {
        "author": name, "handle": handle, "initials": tp.initials(name), "color": rng.choice(tp.AVATAR_COLORS),
        "verified": rng.random() < 0.18,
    }


def _post_counts(rng: random.Random) -> dict[str, Any]:
    likes = int(rng.choice([rng.randint(3, 90), rng.randint(40, 900), rng.randint(300, 20000)]))
    return {
        "replies": rng.randint(0, max(2, likes // 12)), "reposts": rng.randint(0, max(2, likes // 6)), "likes": likes,
        "views": _k(likes * rng.randint(8, 40)), "liked": rng.random() < 0.25, "age": rng.choice(["2m", "14m", "1h", "3h", "7h", "1d", "Dec 12"]),
        "quotes": rng.randint(0, 40), "bookmarks": rng.randint(0, max(2, likes // 9)),
    }


def build_tweet_v3(
    rng: random.Random,
    corpus: TextCorpus,
    harvester: RealSourceHarvester,
    heldout_space: bool = False,
    variant: str | None = None,
) -> V3Spec:
    split = _split(rng, heldout_space)
    ctx = chrome_v3(rng)
    variant = variant or rng.choice(["feed", "detail"])
    embedded: list[dict[str, str]] = []
    exclude: set[str] = set()
    tags = ["tweet"]
    descs: list[str] = []
    known: list[str] = []

    def photo(cats: list[str]) -> tuple[str | None, str | None, dict[str, Any]]:
        return _pick(harvester, cats, split, rng, embedded, exclude_urls=exclude)

    def make_post(main: bool) -> dict[str, Any]:
        nonlocal tags
        p = {**_persona(rng), **_post_counts(rng)}
        media: dict[str, Any] | None = None
        quote = None
        if heldout_space and main:
            sp = rng.choice([x for x in SPACE_TWEETS_AND_MEMES if "tweet" in x])
            p["body"] = sp["tweet"]
            cat, uri, meta = photo(["space"])
            tags += ["space"]
            if uri:
                media = {"type": "photo", "uri": uri}
                descs.append(f"The post by {p['author']} has an embedded space photo of {meta['title']}.")
            p["media"] = media
            known.append(f"{p['author']} {p['handle']}: {p['body']}")
            return p
        t = tp.tweet_text(rng)
        p["body"] = t["text"]
        for x in t["tags"]:
            if x not in tags:
                tags.append(x)
        roll = rng.random()
        pref = t.get("photo_cat")
        cats = [pref] if pref else ["animal", "nature", "food", "people", "sports"]
        if not pref:
            rng.shuffle(cats)
        if roll < 0.40:
            cat, uri, meta = photo(cats)
            if uri:
                if rng.random() < 0.15:
                    cat2, uri2, meta2 = photo(cats)
                    if uri2:
                        media = {"type": "photo2", "uris": [uri, uri2]}
                        descs.append(f"The post by {p['author']} has two embedded photos: {meta['title']} and {meta2['title']}.")
                        _add_cat_tag(tags, cat2)
                if media is None:
                    media = {"type": "photo", "uri": uri}
                    descs.append(f"The post by {p['author']} includes an embedded photo of {meta['title']}.")
                _add_cat_tag(tags, cat)
        elif roll < 0.53:
            mc = rng.choice(tp.MEME_CAPS)
            cat, uri, meta = photo(["animal", "reaction", "objects", "nature", "people", "food"])
            if uri:
                style = rng.choice(["macro", "caption"])
                media = {"type": "meme", "style": style, "top": mc["top"], "bottom": mc["bottom"], "uri": uri}
                p["body"] = rng.choice(["Too accurate not to repost.", "Mood for the rest of the week:", "Still thinking about this one.", "me, honestly", "this is so me"])
                if "meme" not in tags:
                    tags.append("meme")
                if mc["topic"] not in ("general",) and mc["topic"] not in tags:
                    tags.append(mc["topic"])
                _add_cat_tag(tags, cat)
                known.append(f"Meme: {mc['top']} {mc['bottom']}")
                descs.append(f"The post attaches a {style} meme reading '{mc['top']} {mc['bottom']}' over an embedded photo of {meta['title']}.")
        elif roll < 0.60:
            cat, uri, meta = photo(["nature", "animal", "sports", "people"])
            if uri:
                media = {"type": "video", "uri": uri, "dur": f"{rng.randint(0, 3)}:{rng.randint(5, 59):02d}"}
                if "video" not in tags:
                    tags.append("video")
                _add_cat_tag(tags, cat)
                descs.append(f"The post has a video thumbnail with a play button and duration, showing {meta['title']}.")
        elif roll < 0.70:
            lc = tp.link_card(rng)
            cat, uri, meta = photo(["nature", "people", "objects", "food", "sports"])
            media = {"type": "link", **lc, "uri": uri}
            for x in ("article", "news"):
                if x not in tags and x == "article":
                    tags.append(x)
            if uri:
                _add_cat_tag(tags, cat)
                descs.append(f"A link-preview card titled '{lc['title']}' ({lc['domain']}) with an embedded image of {meta['title']}.")
            else:
                descs.append(f"A link-preview card titled '{lc['title']}' ({lc['domain']}).")
            known.append(f"{lc['domain']} {lc['title']} {lc['desc']}")
        elif roll < 0.82:
            q = {**_persona(rng)}
            qt = tp.tweet_text(rng)
            q["body"] = qt["text"]
            qm = None
            qcat = qt.get("photo_cat")
            if qcat and rng.random() < 0.6:
                cat, uri, meta = photo([qcat])
                if uri:
                    qm = {"type": "photo", "uri": uri}
                    _add_cat_tag(tags, cat)
                    descs.append(f"The quoted post contains an embedded photo of {meta['title']}.")
            q["media"] = qm
            quote = q
            for x in qt["tags"]:
                if x not in tags and x != "tweet":
                    tags.append(x)
            known.append(f"Quoted {q['author']} {q['handle']}: {q['body']}")
            descs.append("It is a quote post with a boxed quoted post.")
        p["media"] = media
        p["quote"] = quote
        known.insert(0, f"{p['author']} {p['handle']}: {p['body']}")
        return p

    if variant == "feed":
        n = rng.randint(2, 4)
        posts = [make_post(i == 0) for i in range(n)]
        if rng.random() < 0.15 and not heldout_space:
            ad = tp.ad_item(rng)
            posts.insert(rng.randint(1, len(posts)), {
                **_persona(rng), **_post_counts(rng), "author": ad["brand"], "handle": "@" + ad["brand"].lower().replace(" ", "").replace("+", ""),
                "initials": tp.initials(ad["brand"]), "body": ad["text"], "media": None, "quote": None, "ad": ad, "verified": True,
            })
            tags.append("ad")
            descs.append(f"One entry in the feed is a promoted ad from {ad['brand']} with a '{ad['cta']}' button.")
            known.append(f"Ad {ad['brand']}: {ad['text']} {ad['cta']}")
        ctx.update({"variant": "feed", "posts": posts})
        what = "home timeline of a microblog app with several posts"
    else:
        main = make_post(True)
        main["timestamp"] = f"{ctx['status_time']} · Dec {rng.randint(1, 18)}, 2026"
        replies = []
        for _ in range(rng.randint(2, 4)):
            r = {**_persona(rng), **_post_counts(rng), "body": tp.reply_text(rng), "media": None, "quote": None, "reply_to": main["handle"]}
            replies.append(r)
            known.append(f"{r['author']} {r['handle']}: {r['body']}")
        ctx.update({"variant": "detail", "posts": [main] + replies})
        what = f"single post detail view with engagement counts and {len(replies)} replies"
    tags = _cap_tags(tags, 6)
    spec = V3Spec(
        "tweet.html", ctx, tags, " | ".join(known),
        f"A {_mode(ctx)} phone screenshot of a microblog {what}. " + " ".join(descs),
        _lic(["CC0"], embedded), split=split, embedded=embedded, family="tweet",
    )
    if variant == "feed" and ctx["scroll_off"]:
        spec.flags.append("partial_scroll")
    if rng.random() < 0.04:
        spec.post = {"crop": (rng.uniform(0.0, 0.05), rng.uniform(0.0, 0.08))}
    maybe_shade(rng, spec)
    return spec


# ------------------------------------------------------------------------------------ chats
_PALETTES = [
    None,
    {"light": "--bubble-out:#d9fdd3;--bubble-out-text:#111;--wall:#efeae2;--hdr-bg:#008069;--accent:#00a884;", "dark": "--bubble-out:#005c4b;--bubble-out-text:#e9edef;--wall:#0b141a;--hdr-bg:#1f2c34;--bubble-in:#202c33;--accent:#00a884;"},
    {"light": "--bubble-out:#7c3aed;--accent:#7c3aed;--wall:#f5f3ff;", "dark": "--bubble-out:#7c3aed;--accent:#a78bfa;--wall:#120a24;"},
    {"light": "--bubble-out:#2b7de9;--wall:#ffffff;--bubble-in:#e9eaee;", "dark": "--bubble-out:#2b7de9;--wall:#000000;--bubble-in:#262629;"},
]
_KB_WORDS = [["the", "I", "I'm"], ["okay", "ok", "on"], ["sure", "see", "so"], ["haha", "have", "hey"], ["tomorrow", "today", "tonight"], ["yes", "yeah", "yep"]]
_DRAFTS = ["ok see you at", "haha yes that was", "sending the photo in a", "can we move it to", "kya tu aa raha hai", "on my way, be there in"]


def _voice(rng: random.Random) -> dict[str, Any]:
    return {"dur": rng.choice(tp.VOICE_DURS), "bars": [rng.randint(4, 22) for _ in range(28)]}


def build_chat_v3(
    rng: random.Random,
    corpus: TextCorpus,
    harvester: RealSourceHarvester,
    heldout_space: bool = False,
    lang: str | None = None,
    force_meme: bool = False,
) -> V3Spec:
    split = _split(rng, heldout_space)
    ctx = chrome_v3(rng)
    embedded: list[dict[str, str]] = []
    exclude: set[str] = set()
    tags = ["chat"]
    descs: list[str] = []
    lang = lang or rng.choices(["english", "hinglish", "hindi", "emoji"], weights=[58, 18, 8, 16])[0]
    if heldout_space:
        lang = "english"
    group = (rng.random() < 0.32) and lang in ("english", "emoji", "hinglish")
    scen_name, lines = tp.pick_chat(rng, lang)
    me_name = "You"
    others = []
    for _ in range(2):
        nm, _h = tp.person(rng)
        others.append(nm.split()[0])
    colors = {"A": rng.choice(["#e11d48", "#0891b2", "#7c3aed", "#ea580c"]), "C": rng.choice(["#16a34a", "#db2777", "#2563eb", "#ca8a04"])}
    names = {"A": others[0], "C": others[1], "B": me_name}
    msgs: list[dict[str, Any]] = []
    hh, mm = rng.randint(8, 21), rng.randint(0, 50)
    if heldout_space:
        lines = [("A", "Captured this astronomy image from the feed tonight!"), ("B", "Whoa, the detail looks surreal."), ("A", "Right? Look at those colours"), ("B", "Sending it to the group")]
    msgs.append({"date": rng.choice(["Today", "Yesterday", "Mon, 15 Dec", "TODAY"])})
    # repeat a scenario so there are enough bubbles for a partially scrolled chat
    seq = list(lines)
    if rng.random() < 0.5 and len(seq) < 10:
        extra_scen = tp.pick_chat(rng, lang)[1]
        seq += [("C" if group and rng.random() < 0.4 else s, t) for s, t in extra_scen[:6]]
    image_slot = rng.random() < (0.50 if not heldout_space else 1.0)
    meme_slot = (not heldout_space) and (force_meme or rng.random() < 0.16)
    voice_n = 0 if heldout_space else (1 if rng.random() < 0.22 else 0) + (1 if rng.random() < 0.06 else 0)
    sticker_slot = (not heldout_space) and rng.random() < 0.10
    cat_pool = ["space"] if heldout_space else ["animal", "food", "nature", "people", "sports", "objects"]
    if not heldout_space:
        rng.shuffle(cat_pool)
    known_parts: list[str] = []
    for i, (spk, text) in enumerate(seq):
        mm += rng.randint(0, 3)
        if mm >= 60:
            hh, mm = (hh + 1) % 24, mm - 60
        spk2 = spk if group or spk != "C" else "A"
        m: dict[str, Any] = {"me": spk2 == "B", "text": tp.fill(text, rng), "time": f"{hh:02d}:{mm:02d}"}
        if group and spk2 != "B":
            m["sender"], m["color"] = names[spk2], colors[spk2]
        msgs.append(m)
        known_parts.append((m.get("sender", "") + " " if m.get("sender") else "") + m["text"])
    # decorate
    if image_slot:
        cat, uri, meta = _pick(harvester, cat_pool, split, rng, embedded, exclude_urls=exclude)
        if uri:
            idx = rng.randint(2, max(2, len(msgs) - 1))
            cap = rng.choice(["Look at this!", "Sharing this photo I just took", "see this", "", "", "found this today 😄", "kal ki photo"]) if lang != "hindi" else rng.choice(["देखो ये फोटो", ""])
            who_me = rng.random() < 0.4
            im = {"me": who_me, "text": cap, "time": msgs[idx]["time"], "image": uri}
            if group and not who_me:
                im["sender"], im["color"] = names["A"], colors["A"]
            msgs.insert(idx, im)
            _add_cat_tag(tags, cat)
            descs.append(f"One chat bubble shows an embedded photo of {meta['title']}" + (f" with the caption '{cap}'." if cap else "."))
            if cap:
                known_parts.append(cap)
    if meme_slot:
        mc = rng.choice(tp.HINGLISH_MEME if lang == "hinglish" and rng.random() < 0.5 else tp.MEME_CAPS)
        cat, uri, meta = _pick(harvester, ["animal", "reaction", "objects", "nature", "food"], split, rng, embedded, exclude_urls=exclude)
        if uri:
            style = rng.choice(["macro", "caption"])
            idx = rng.randint(2, max(2, len(msgs) - 1))
            msgs.insert(idx, {"me": rng.random() < 0.3, "text": rng.choice(["lol this is us", "saw this and thought of you", "mood 😂", "haha too real"]), "time": msgs[idx]["time"], "meme": {"style": style, "top": mc["top"], "bottom": mc["bottom"], "uri": uri}})
            if group and not msgs[idx]["me"]:
                msgs[idx]["sender"], msgs[idx]["color"] = names["A"], colors["A"]
            if "meme" not in tags:
                tags.append("meme")
            _add_cat_tag(tags, cat)
            known_parts.append(f"Meme: {mc['top']} {mc['bottom']}")
            descs.append(f"A bubble contains a {style} meme reading '{mc['top']} {mc['bottom']}' over an embedded photo of {meta['title']}.")
    for _ in range(voice_n):
        idx = rng.randint(2, max(2, len(msgs) - 1))
        me = rng.random() < 0.5
        v = {"me": me, "text": "", "time": msgs[min(idx, len(msgs) - 1)]["time"], "voice": _voice(rng)}
        if group and not me:
            v["sender"], v["color"] = names["A"], colors["A"]
        msgs.insert(idx, v)
        descs.append("A voice-note bubble with a waveform and duration is shown.")
        known_parts.append(v["voice"]["dur"])
    if sticker_slot:
        msgs.insert(rng.randint(2, len(msgs)), {"me": rng.random() < 0.5, "sticker": rng.choice(["😂", "🥰", "🎉", "😎", "🙈", "👍", "😭", "🐱"]), "time": ""})
        descs.append("One message is a large sticker emoji.")
    texts = [m for m in msgs if m.get("text") and not m.get("meme") and not m.get("image")]
    if len(texts) > 4 and rng.random() < 0.28:
        tgt = rng.choice(texts[:-2])
        pos = msgs.index(tgt)
        cand = [m for m in msgs[pos + 1:] if m.get("text") and not m.get("date")]
        if cand:
            r = rng.choice(cand)
            r["reply"] = {"who": "You" if tgt.get("me") else (tgt.get("sender") or names["A"]), "text": tgt["text"][:60]}
            descs.append("A reply bubble quotes an earlier message.")
    if group and rng.random() < 0.3:
        msgs.insert(1, {"system": f"{names['A']} added {names['C']}"})
    typing = rng.random() < 0.10
    flags: list[str] = []
    keyboard = None
    draft = ""
    if rng.random() < 0.25:
        keyboard = {"suggestions": rng.choice(_KB_WORDS)}
        draft = rng.choice(_DRAFTS)
        flags.append("keyboard")
    title = rng.choice(tp.GROUP_NAMES) if group else names["A"]
    pal = rng.choice(_PALETTES)
    ctx.update({
        "title": title if not heldout_space else "Stargazers Club", "initials": tp.initials(title) if not group else "👥",
        "avatar_color": rng.choice(tp.AVATAR_COLORS), "subtitle": (f"{names['A']}, {names['C']}, You" if group else rng.choice(["online", "last seen today at 18:02", "typing..." if typing else "online"])),
        "messages": msgs, "typing": typing, "draft": draft, "placeholder": {"hindi": "संदेश", "hinglish": "Message"}.get(lang, "Message"),
        "keyboard": keyboard, "theme_vars": pal,
    })
    if heldout_space:
        tags.append("space")
    lang_phrase = {"english": "", "hinglish": " in Hinglish (Hindi written in Latin script)", "hindi": " in Hindi (Devanagari script)", "emoji": " with lots of emoji"}[lang]
    kind = "group chat" if group else "one-to-one chat"
    desc = f"A {_mode(ctx)} phone screenshot of a messaging app {kind} titled '{ctx['title']}'{lang_phrase} with {len(msgs)} items." + (" The on-screen keyboard is open with a draft message." if keyboard else "") + " " + " ".join(descs)
    spec = V3Spec("chat.html", ctx, _cap_tags(tags, 6), " | ".join([ctx["title"]] + known_parts), desc, _lic(["CC0"], embedded), split=split, embedded=embedded, family="chat", flags=flags)
    maybe_shade(rng, spec)
    return spec


# ------------------------------------------------------------------------------------ memes
def _meme_content(rng: random.Random, harvester: RealSourceHarvester, split: str, embedded: list[dict[str, str]], heldout_space: bool, tags: list[str]) -> tuple[dict[str, Any], str, str] | None:
    exclude: set[str] = set()
    cats = ["space"] if heldout_space else ["animal", "reaction", "objects", "nature", "people", "food"]

    def pic() -> tuple[str | None, str | None, dict[str, Any]]:
        c = list(cats)
        if not heldout_space:
            rng.shuffle(c)
        return _pick(harvester, c, split, rng, embedded, exclude_urls=exclude)

    style = rng.choices(["macro", "caption", "text_above", "two_panel", "multi_panel"], weights=[26, 10, 22, 22, 20])[0]
    if heldout_space:
        style = rng.choice(["macro", "caption", "two_panel"])
        tags.append("space")
    known = ""
    desc = ""
    m: dict[str, Any] = {"style": style}
    if style in ("macro", "caption", "text_above"):
        cat, uri, meta = pic()
        if not uri:
            return None
        _add_cat_tag(tags, cat)
        m["uri"] = uri
        if heldout_space:
            sp = rng.choice([x for x in SPACE_TWEETS_AND_MEMES if "top" in x])
            m["top"], m["bottom"] = sp["top"], sp["bottom"]
            m["text"] = f"{sp['top'].capitalize()}\n{sp['bottom'].capitalize()}"
        elif style == "text_above":
            m["text"] = rng.choice(tp.TWITTER_MEME_TEXT)
        else:
            mc = rng.choice(tp.HINGLISH_MEME if rng.random() < 0.07 else tp.MEME_CAPS)
            m["top"], m["bottom"] = mc["top"], mc["bottom"]
            if mc["topic"] != "general" and mc["topic"] not in tags:
                tags.append(mc["topic"])
        if style == "text_above":
            known = m["text"].replace("\n", " ")
            desc = f"a text-above-image meme reading '{known}' over an embedded photo of {meta['title']}"
        else:
            known = f"{m['top']} {m['bottom']}"
            lab = "Impact-caption" if style == "macro" else "caption-above-photo"
            desc = f"a {lab} meme reading '{known}' over an embedded photo of {meta['title']}"
        return m, known, desc
    if style == "two_panel":
        panel_caps = None
        if heldout_space:
            sp = rng.choice([x for x in SPACE_TWEETS_AND_MEMES if "top" in x])
            m["header"] = "Cosmic Perspective"
            panel_caps = [sp["top"], sp["bottom"]]
        else:
            h, caps, topic = rng.choice(tp.MEME_PANEL_SETS)
            m["header"], panel_caps = h, caps
            if topic != "general" and topic not in tags:
                tags.append(topic)
    else:
        h, caps, topic = rng.choice(tp.MULTI_PANELS)
        m["header"], panel_caps = h, caps
        if topic != "general" and topic not in tags:
            tags.append(topic)
    panels = []
    titles = []
    for cap in panel_caps:
        cat, uri, meta = pic()
        if not uri:
            return None
        _add_cat_tag(tags, cat)
        panels.append({"uri": uri, "caption": cap})
        titles.append(f"{meta['title']} ('{cap}')")
    m["panels"] = panels
    known = m["header"] + " | " + " | ".join(p["caption"] for p in panels)
    desc = f"a {len(panels)}-panel meme titled '{m['header']}' using embedded photos of " + ", ".join(titles)
    return m, known, desc


def build_meme_v3(rng: random.Random, harvester: RealSourceHarvester, heldout_space: bool = False, variant: str | None = None) -> V3Spec:
    split = _split(rng, heldout_space)
    ctx = chrome_v3(rng)
    embedded: list[dict[str, str]] = []
    tags = ["meme"]
    res = _meme_content(rng, harvester, split, embedded, heldout_space, tags)
    if res is None:
        raise RuntimeError(f"no pool photos for meme split={split}")
    meme, known, desc_core = res
    variant = variant or rng.choices(["gallery", "insta", "reddit", "bare"], weights=[24, 18, 14, 34])[0]
    if meme["style"] in ("two_panel", "multi_panel") and variant == "bare":
        variant = "bare"
    name, handle = tp.person(rng)
    ctx.update({"variant": variant, "meme": meme})
    post: dict[str, Any] = {}
    if variant == "bare":
        ctx.update({"hide_status_bar": True, "hide_home_bar": True, "bare_bg": rng.choice(["#000", "#fff", "#111827"]), "_viewport": rng.choice([(360, 640, 3.0), (360, 780, 3.0), (412, 915, 2.625)])})
        if rng.random() < 0.65:
            post["degrade"] = True
        if rng.random() < 0.4:
            post["crop"] = (rng.uniform(0.0, 0.12), rng.uniform(0.0, 0.12))
        where = "a saved meme image with no app chrome"
    elif variant == "gallery":
        where = "a meme opened in a phone photo gallery viewer"
        if rng.random() < 0.3:
            post["degrade"] = True
    elif variant == "insta":
        ctx.update({"handle": handle.lstrip("@"), "initials": tp.initials(name), "color": rng.choice(tp.AVATAR_COLORS), "likes": f"{rng.randint(12, 9800):,}", "caption": " " + rng.choice(["mood 😂", "tag someone who needs this", "too real", "me every monday", "this is my personality now"]), "comments_n": rng.randint(8, 540), "ago": rng.choice(["2 HOURS AGO", "1 DAY AGO", "3 DAYS AGO"]), "stories": [{"c": rng.choice(tp.AVATAR_COLORS), "n": tp.initials(tp.person(rng)[0]), "h": tp.person(rng)[1].lstrip("@")[:9]} for _ in range(4)]})
        where = "a meme post in a photo-sharing feed with like and comment icons"
    else:
        sub = rng.choice(tp.MEME_SUBREDDIT)
        title = (meme.get("top") or meme.get("text") or meme.get("header") or "This is so relatable").capitalize()[:90]
        ctx.update({"subreddit": sub, "handle": handle.lstrip("@"), "age": rng.choice(["3h", "9h", "1d"]), "title": title, "likes": _k(rng.randint(120, 48000)), "comments": str(rng.randint(8, 2400)),
                    "comment_list": [{"who": tp.person(rng)[1].lstrip("@"), "age": rng.choice(["2h", "5h", "1d"]), "text": tp.reply_text(rng)} for _ in range(2)]})
        where = f"a meme post in a forum app ({sub}) with vote and comment buttons"
    chrome_note = "" if variant == "bare" else f" {_mode(ctx).capitalize()}."
    spec = V3Spec("meme.html", ctx, _cap_tags(tags, 5), known, f"A phone screenshot of {where}: {desc_core}.{chrome_note}", _lic(["CC0"], embedded), split=split, embedded=embedded, family="meme", post=post)
    if variant == "bare":
        spec.extra["bare"] = True
    else:
        maybe_shade(rng, spec, 0.04)
    return spec


# ------------------------------------------------------------------------------------ study
_TODOS = ["Re-read lecture slides", "Attempt problems 4-9", "Make flashcards for key terms", "Ask the TA about the proof", "Summarise in own words", "Revise before Friday's quiz", "Compare with textbook chapter", "Watch the recorded lecture"]


def build_study_v3(rng: random.Random, corpus: TextCorpus, harvester: RealSourceHarvester) -> V3Spec:
    split = _split(rng)
    ctx = chrome_v3(rng)
    embedded: list[dict[str, str]] = []
    variant = rng.choices(["typed", "hand", "slides", "pdf", "quiz", "flash", "whiteboard"], weights=[20, 18, 14, 15, 9, 6, 18])[0]
    s = rng.choice(tp.STUDY_SETS)
    tags = ["study_notes"] + [t for t in s["tags"] if t != "study_notes"]
    desc = ""
    known = ""
    template = "study.html"
    if variant == "whiteboard":
        cat, uri, meta = _pick(harvester, ["handwritten_notes"], split, rng, embedded)
        if uri:
            template = "gallery.html"
            ctx.update({"image_uri": uri, "date_label": rng.choice(["Dec 11, 2026", "Today", "Dec 3 · 14:22"]), "dark_mode": True})
            tags = ["study_notes", "handwritten_notes", "photos"]
            desc = f"A phone photo gallery viewer showing a photo of handwritten notes or a board: {meta['title']}."
            known = ""
        else:
            variant = "hand"
    if variant == "typed":
        ctx.update({"variant": "typed", "course": s["course"], "title": s["title"], "bullets": s["bullets"], "formula": s["formula"], "todo": rng.sample(_TODOS, 3), "hl_idx": rng.choice([0, 0, 2, 3]), "app_title": rng.choice(["Notes", "NotePad", "Study Notes"])})
        known = f"{s['course']} | {s['title']} | " + " ".join(s["bullets"]) + f" | {s['formula']}"
        desc = f"A typed study-notes page for {s['course']} titled '{s['title']}' with bullet points, a highlighted line and a formula box."
    elif variant == "hand":
        ink = rng.choice(["#1d3a8a", "#111827", "#14532d", "#4c1d95"])
        ctx.update({"variant": "hand", "course": s["course"], "title": s["title"], "bullets": s["bullets"][: rng.choice([3, 4])], "formula": s["formula"], "todo": rng.sample(_TODOS, 2), "hand_font": rng.choice(["Kalam", "Caveat", "Patrick Hand"]), "ink": ink, "margin_note": rng.choice(["important!", "exam", "revise", "see p.42", "?"])})
        tags = ["study_notes", "handwritten_notes"] + [t for t in s["tags"] if t != "study_notes"]
        known = f"{s['course']} | {s['title']} | " + " ".join(ctx["bullets"]) + f" | {s['formula']}"
        desc = f"A handwritten-style lined notebook page for {s['course']} titled '{s['title']}' with bullets and a boxed formula in a handwriting font."
    elif variant == "slides":
        deck, pts = rng.choice(tp.SLIDE_DECKS)
        is_title = rng.random() < 0.25
        palette = rng.choice([("#ffffff", "#14213d", "#2563eb"), ("#0f172a", "#f1f5f9", "#38bdf8"), ("#fef9c3", "#1f2937", "#ca8a04"), ("#ecfdf5", "#064e3b", "#10b981")])
        ctx.update({"variant": "slides", "deck_title": deck, "slide_kind": "title" if is_title else "content", "slide_title": rng.choice(["Overview", "Key ideas", "Summary", "Agenda"]), "bullets": pts, "presenter": tp.person(rng)[0], "course": s["course"], "slide_no": 1 if is_title else rng.randint(2, 18), "slide_total": rng.randint(18, 40), "slide_bg": palette[0], "slide_fg": palette[1], "slide_accent": palette[2]})
        known = deck + " | " + " ".join(pts)
        desc = f"A presentation viewer showing a {'title' if is_title else 'bullet-point'} lecture slide titled '{deck}' with a thumbnail strip and slide counter."
        tags = ["study_notes", "paper"]
    elif variant == "pdf":
        ch, text = rng.choice(tp.TEXTBOOK_PAGES)
        other = rng.choice([t for t in tp.TEXTBOOK_PAGES if t[0] != ch])[1]
        sents = [x.strip() + "." for x in text.split(".") if x.strip()]
        mid = max(1, len(sents) // 2)
        ctx.update({"variant": "pdf", "filename": rng.choice(tp.PDF_TITLES), "chapter": ch, "heading": ch.split("·")[-1].strip(), "paragraphs": [" ".join(sents[:mid]), " ".join(sents[mid:])], "next_paragraph": " ".join([x.strip() + "." for x in other.split(".") if x.strip()][:3]), "page_no": rng.randint(8, 240), "page_total": rng.randint(240, 420), "fig": [rng.randint(20, 90) for _ in range(6)], "fig_no": rng.randint(1, 12), "fig_caption": "Illustration of the main relationship discussed in this section"})
        known = f"{ctx['filename']} | {ch} | " + text
        desc = f"A PDF reader showing a textbook page from '{ch}' with a heading, two paragraphs, a bar-chart figure and a page indicator."
        tags = ["study_notes", "paper"]
    elif variant == "quiz":
        q = rng.choice(tp.QUIZ_QUESTIONS)
        sel = rng.randint(0, 3)
        reveal = rng.random() < 0.4
        opts = []
        for i, o in enumerate(q["opts"]):
            cls = "sel" if (i == sel and not reveal) else ("ok" if (reveal and i == q["ans"]) else ("bad" if (reveal and i == sel and sel != q["ans"]) else ""))
            opts.append({"text": o, "cls": cls})
        qn = rng.randint(1, 9)
        ctx.update({"variant": "quiz", "course": q["course"], "q_no": qn, "q_total": 10, "progress": qn * 10, "question": q["q"], "opts": opts, "cta": "Next" if reveal else "Submit"})
        known = f"{q['course']} | {q['q']} | " + " | ".join(q["opts"])
        desc = f"A course quiz screen from a learning app with a progress bar, the question '{q['q']}' and four multiple-choice options."
        tags = ["study_notes", "form"]
    elif variant == "flash":
        b = rng.choice(s["bullets"])
        term, _, definition = b.partition(":")
        front = rng.random() < 0.5
        ctx.update({"variant": "flash", "deck": s["subject"] + " deck", "card_no": rng.randint(1, 40), "card_total": rng.randint(40, 80), "side_label": "Question" if front else "Answer", "card_text": (s["title"] if front else b)})
        known = s["subject"] + " deck | " + ctx["card_text"]
        desc = f"A flashcard app card on the {'front (question)' if front else 'back (answer)'} for {s['subject']}: '{ctx['card_text']}'."
    spec = V3Spec(template, ctx, _cap_tags(tags, 5), known, f"A {_mode(ctx)} phone screenshot. " + desc if template != "gallery.html" else desc, _lic(["CC BY-SA 4.0" if variant == "typed" else "CC0"], embedded), split=split, embedded=embedded, family="study")
    if template == "study.html" and variant in ("typed", "pdf", "hand"):
        pass
    maybe_shade(rng, spec, 0.03)
    return spec


# ------------------------------------------------------------------------------------ gallery photo (pets etc.)
def build_gallery_photo_v3(rng: random.Random, harvester: RealSourceHarvester) -> V3Spec:
    split = _split(rng)
    ctx = chrome_v3(rng, dark=True)
    embedded: list[dict[str, str]] = []
    cats = ["animal", "animal", "food", "nature", "people", "sports"]
    rng.shuffle(cats)
    cat, uri, meta = _pick(harvester, cats, split, rng, embedded)
    if not uri:
        raise RuntimeError("no photo for gallery")
    tags = ["photos"]
    _add_cat_tag(tags, cat)
    ctx.update({"image_uri": uri, "date_label": rng.choice(["Today · 08:14", "Dec 9", "Nov 28, 19:40", "Yesterday"])})
    return V3Spec("gallery.html", ctx, tags, "", f"A phone gallery viewer showing a photo of {meta['title']} full screen with share, edit, lens and delete buttons.", _lic(["CC0"], embedded), split=split, embedded=embedded, family="gallery")


# ------------------------------------------------------------------------------------ maps
def build_maps_v3(rng: random.Random) -> V3Spec:
    split = _split(rng)
    ctx = chrome_v3(rng)
    dark = ctx["dark_mode"]
    roads = []
    road_col = "#39445a" if dark else "#ffffff"
    for _ in range(9):
        x1, y1, x2, y2 = rng.randint(-20, 380), rng.randint(-20, 540), rng.randint(-20, 380), rng.randint(-20, 540)
        cx, cy = (x1 + x2) // 2 + rng.randint(-60, 60), (y1 + y2) // 2 + rng.randint(-60, 60)
        roads.append({"d": f"M{x1} {y1} Q{cx} {cy} {x2} {y2}", "color": road_col, "w": rng.choice([5, 7, 10])})
    blocks = [{"x": rng.randint(0, 330), "y": rng.randint(0, 490), "w": rng.randint(20, 60), "h": rng.randint(16, 50), "color": rng.choice(["#2a3a33", "#303a4d"] if dark else ["#d6e4cf", "#dfe5ee", "#e7dfd0"])} for _ in range(14)]
    start = (rng.randint(40, 120), rng.randint(380, 470))
    end = (rng.randint(220, 320), rng.randint(60, 180))
    mid = (rng.randint(100, 260), rng.randint(220, 320))
    route = f"M{start[0]} {start[1]} L{mid[0]} {start[1]} L{mid[0]} {mid[1]} L{end[0]} {mid[1]} L{end[0]} {end[1]}"
    dest = rng.choice(["Riverside Park", "Central Station", "City Library", "Green Valley Mall", "Airport Terminal 2", "Lakeview Cafe"])
    mins = rng.randint(6, 55)
    dist = f"{rng.randint(2, 38)}.{rng.randint(0, 9)} km"
    labels = [{"x": rng.randint(10, 300), "y": rng.randint(30, 500), "t": rng.choice(["Main St", "Park Rd", "Ring Rd", "Old Town", "Market Sq", "Hill Ave"])} for _ in range(6)]
    ctx.update({"roads": roads, "blocks": blocks, "route": route, "start": start, "end": end, "destination": dest, "eta": f"{mins} min", "distance": dist, "via": f"Fastest route via {rng.choice(['Ring Rd', 'Main St', 'Hill Ave'])}", "labels": labels})
    known = f"{dest} Restaurants Fuel Coffee Groceries {mins} min ({dist}) Start"
    return V3Spec("maps.html", ctx, ["map", "travel"], known, f"A {_mode(ctx)} navigation map screen with a blue route to '{dest}', {mins} minutes ({dist}), search bar, category chips and a Start button.", "CC0", split=split, family="maps")


# ------------------------------------------------------------------------------------ v2 generic builders in the new chrome
def _from_v2(spec: v2.RenderSpec, rng: random.Random, family: str, keep_dark_ctx: bool = False) -> V3Spec:
    ctx = dict(spec.context)
    ch = chrome_v3(rng)
    ch.pop("scroll_off", None)
    ctx.update(ch)
    ctx["scroll_off"] = 0
    out = V3Spec(spec.template, ctx, list(spec.tags), spec.known_text, spec.seed_description.replace("A mobile ", "A phone screenshot of a ", 1) if spec.seed_description.startswith("A mobile ") else spec.seed_description, spec.license, split=spec.split, embedded=list(spec.embedded), family=family)
    if "dark-mode" not in out.seed_description and "light-mode" not in out.seed_description:
        out.seed_description += f" ({_mode(ctx)})"
    return out


def build_generic_v3(rng: random.Random, corpus: TextCorpus, harvester: RealSourceHarvester, kind: str) -> V3Spec:
    if kind == "article":
        sp = v2.build_article_spec(rng, corpus, harvester)
    elif kind == "receipt":
        sp = v2.build_receipt_spec(rng)
    elif kind == "ticket":
        sp = v2.build_ticket_spec(rng)
    elif kind == "code":
        sp = v2.build_code_spec(rng)
    elif kind == "sports":
        sp = v2.build_sports_spec(rng, harvester)
    elif kind == "music":
        sp = v2.build_music_spec(rng, harvester)
    elif kind == "game":
        sp = v2.build_game_spec(rng)
    elif kind == "settings":
        sp = v2.build_settings_spec(rng)
    elif kind == "notification":
        sp = v2.build_notification_spec(rng)
    elif kind == "form":
        sp = v2.build_form_spec(rng)
    elif kind == "video":
        sp = v2.build_video_spec(rng, harvester)
    elif kind == "profile":
        sp = v2.build_profile_spec(rng, harvester)
    elif kind == "charts":
        sp = v2.build_charts_spec(rng)
    elif kind == "calendar":
        sp = v2.build_calendar_spec(rng)
    elif kind == "email":
        sp = v2.build_email_spec(rng)
    elif kind == "quote":
        sp = v2.build_quote_spec(rng, corpus, harvester)
    elif kind == "accidental":
        sp = v2.build_accidental_spec(rng)
    else:
        raise ValueError(kind)
    return _from_v2(sp, rng, kind)


def build_heldout_v3(rng: random.Random, corpus: TextCorpus, harvester: RealSourceHarvester, kind: str) -> V3Spec:
    if kind == "recipe":
        return _from_v2(v2.build_recipe_spec(rng, harvester), rng, "recipe")
    if kind == "shopping":
        return _from_v2(v2.build_shop_spec(rng, harvester), rng, "shopping")
    pick = rng.choice(["tweet", "chat", "meme", "article"])
    if pick == "tweet":
        return build_tweet_v3(rng, corpus, harvester, heldout_space=True)
    if pick == "chat":
        return build_chat_v3(rng, corpus, harvester, heldout_space=True)
    if pick == "meme":
        return build_meme_v3(rng, harvester, heldout_space=True)
    return _from_v2(v2.build_article_spec(rng, corpus, harvester, heldout_space=True), rng, "article")
