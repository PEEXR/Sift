"""Configuration, tag taxonomy, split rules, and verified source metadata."""

from __future__ import annotations

import re

HELDOUT_TAGS: frozenset[str] = frozenset({"recipe", "space", "shopping"})

# Core five topics targeted at 30-40% combined share
CORE_FIVE_TAGS: frozenset[str] = frozenset(
    {"tweet", "chat", "meme", "animal", "study_notes", "paper", "handwritten_notes"}
)

ALL_TOPICS: tuple[str, ...] = (
    "tweet",
    "chat",
    "meme",
    "animal",
    "study_notes",
    "paper",
    "handwritten_notes",
    "recipe",
    "space",
    "shopping",
    "news",
    "article",
    "receipt",
    "payment",
    "travel",
    "ticket",
    "map",
    "code",
    "sports",
    "music",
    "podcast",
    "game",
    "settings",
    "notification",
    "homescreen",
    "form",
    "login",
    "video",
    "profile",
    "nature",
    "food",
    "people",
    "charts",
    "finance",
    "calendar",
    "reminder",
    "email",
    "quote",
    "accidental",
)

TOPIC_ALIASES: dict[str, str] = {
    "tweets": "tweet",
    "chats": "chat",
    "memes": "meme",
    "animals": "animal",
    "pets": "animal",
    "notes": "study_notes",
    "study": "study_notes",
    "study_note": "study_notes",
    "papers": "paper",
    "handwritten": "handwritten_notes",
    "recipes": "recipe",
    "astronomy": "space",
    "shop": "shopping",
    "product": "shopping",
    "products": "shopping",
    "articles": "article",
    "receipts": "receipt",
    "payments": "payment",
    "tickets": "ticket",
    "maps": "map",
    "podcasts": "podcast",
    "games": "game",
    "system": "settings",
    "notifications": "notification",
    "forms": "form",
    "streaming": "video",
    "profiles": "profile",
    "landscapes": "nature",
    "landscape": "nature",
    "selfie": "people",
    "portrait": "people",
    "chart": "charts",
    "reminders": "reminder",
    "emails": "email",
    "quotes": "quote",
}

ALLOWED_LICENSES: frozenset[str] = frozenset(
    {
        "CC0",
        "CC0 1.0",
        "Public Domain",
        "CC BY 2.0",
        "CC BY 3.0",
        "CC BY 4.0",
        "CC BY-SA 2.0",
        "CC BY-SA 3.0",
        "CC BY-SA 4.0",
        "Apache-2.0",
        "MIT",
        "CDLA-Permissive-1.0",
    }
)

SOURCE_METADATA: dict[str, dict[str, str]] = {
    "oxford_pet": {
        "name": "Oxford-IIIT Pet Dataset (timm/oxford-iiit-pet)",
        "url": "https://huggingface.co/datasets/timm/oxford-iiit-pet",
        "license": "CC BY-SA 4.0",
        "attribution": "Omkar M. Parkhi, Andrea Vedaldi, Andrew Zisserman, C. V. Jawahar (Oxford-IIIT Pet, CC BY-SA 4.0).",
    },
    "doclaynet": {
        "name": "DocLayNet (ds4sd/DocLayNet)",
        "url": "https://huggingface.co/datasets/ds4sd/DocLayNet",
        "license": "CDLA-Permissive-1.0",
        "attribution": "IBM Research Deep Search Team, DocLayNet (CDLA-Permissive-1.0).",
    },
    "websight": {
        "name": "WebSight v0.1 (HuggingFaceM4/WebSight)",
        "url": "https://huggingface.co/datasets/HuggingFaceM4/WebSight",
        "license": "CC BY 4.0",
        "attribution": "HuggingFaceM4 WebSight v0.1 synthetic HTML/CSS screenshots (CC BY 4.0).",
    },
    "arxiv_ccby": {
        "name": "arXiv CC-BY/CC0 Papers (verified per-paper license)",
        "url": "https://export.arxiv.org/",
        "license": "CC BY 4.0",
        "attribution": "Individual arXiv authors; only papers explicitly carrying CC BY / CC BY-SA / CC0 on arxiv.org/abs/<id>.",
    },
    "nasa_images": {
        "name": "NASA Image and Video Library",
        "url": "https://images-api.nasa.gov/",
        "license": "Public Domain",
        "attribution": "NASA (U.S. Government Public Domain imagery; third-party restricted credits excluded).",
    },
    "openfoodfacts": {
        "name": "Open Food Facts Product Images",
        "url": "https://world.openfoodfacts.org/",
        "license": "CC BY-SA 3.0",
        "attribution": "Open Food Facts contributors (product photos CC BY-SA 3.0).",
    },
    "wikimedia_commons": {
        "name": "Wikimedia Commons (per-file verified licenses)",
        "url": "https://commons.wikimedia.org/",
        "license": "CC0 / Public Domain / CC BY / CC BY-SA",
        "attribution": "Wikimedia Commons authors; per-file LicenseShortName verified before download.",
    },
    "rendered_playwright": {
        "name": "Synthetic Mobile UI Renders (Playwright + Chromium)",
        "url": "local://tools/finetune/templates/",
        "license": "CC0 / CC BY-SA 4.0 (when embedding Wikipedia or CC BY-SA photos)",
        "attribution": "Generated locally from generic HTML/CSS templates; text from Wikipedia (CC BY-SA 4.0), OpenAssistant oasst1 (Apache-2.0), and template generators.",
    },
}

APP_SCREEN_SOURCE_METADATA: dict[str, dict[str, str]] = {
    "rico_screen2words": {
        "name": "RICO-Screen2Words (bevaya/RICO-Screen2Words)",
        "url": "https://huggingface.co/datasets/bevaya/RICO-Screen2Words",
        "license": "CC BY 4.0",
        "attribution": "Wang et al. (Screen2Words captions, CC BY 4.0) over UIUC RICO Android app screenshots (proprietary app UIs; opt-in via --include-app-screens).",
    },
    "android_control": {
        "name": "AndroidControl (smolagents/android-control)",
        "url": "https://huggingface.co/datasets/smolagents/android-control",
        "license": "unspecified",
        "attribution": "Li et al. / smolagents AndroidControl mirror (license unspecified on dataset card; proprietary app UIs; opt-in via --include-app-screens).",
    },
}

# Google Play Store category -> Sift tag vocabulary (Round 2)
RICO_CATEGORY_TAGS: dict[str, list[str]] = {
    "communication": ["chat"],
    "social": ["profile"],
    "shopping": ["shopping"],
    "food & drink": ["recipe", "food"],
    "maps & navigation": ["map", "travel"],
    "finance": ["finance"],
    "music & audio": ["music"],
    "education": ["study_notes"],
    "books & reference": ["study_notes", "article"],
    "news & magazines": ["article", "news"],
    "weather": ["charts"],
    "sports": ["sports"],
    "travel & local": ["travel"],
    "health & fitness": ["sports"],
    "photography": [],
    "entertainment": ["video"],
    "video players & editors": ["video"],
    "video players": ["video"],
    "productivity": ["reminder"],
    "tools": [],
    "personalization": ["homescreen"],
    "games": ["game"],
    "game": ["game"],
    "dating": ["chat", "profile"],
    "lifestyle": [],
    "business": ["finance"],
    "medical": ["article"],
    "comics": ["article"],
    "auto & vehicles": ["travel"],
    "events": ["calendar", "ticket"],
    "parenting": ["article"],
    "art & design": ["article"],
    "beauty": [],
    "house & home": [],
    "libraries & demo": [],
}

_APP_KEYWORD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("form", re.compile(r"\b(log\s*in|login|sign\s*in|sign\s*up|signup|register|password|username|create\s+account|forgot\s+password|form|submit)\b", re.I)),
    ("login", re.compile(r"\b(log\s*in|login|sign\s*in|sign\s*up|signup|password|forgot\s+password|authenticate)\b", re.I)),
    ("chat", re.compile(r"\b(chat|chats|message|messages|messaging|conversation|sms|whatsapp|telegram|messenger|discord|slack|signal|reply)\b", re.I)),
    ("email", re.compile(r"\b(email|e-mail|gmail|outlook|compose\s+mail|inbox|subject\s+line)\b", re.I)),
    ("tweet", re.compile(r"\b(tweet|twitter|feed|timeline|retweet|status\s+update|post\s+comment|social\s+post)\b", re.I)),
    ("profile", re.compile(r"\b(profile|followers|following|bio|avatar|user\s+account)\b", re.I)),
    ("map", re.compile(r"\b(map|maps|navigation|navigate|directions|route|gps|nearby|street\s+view|google\s+maps|waze)\b", re.I)),
    ("travel", re.compile(r"\b(travel|flight|flights|hotel|hotels|booking|trip|itinerary|airport|train|bus|uber|lyft|airbnb|expedia)\b", re.I)),
    ("ticket", re.compile(r"\b(ticket|tickets|boarding\s+pass|reservation|seat\s+number)\b", re.I)),
    ("shopping", re.compile(r"\b(shopping|add\s+to\s+cart|shopping\s+cart|checkout|buy\s+now|wishlist|amazon|ebay|walmart|target|aliexpress|etsy|shein|flipkart|myntra|temu|adidas|nike|best\s+buy|price\s+of|order\s+online)\b", re.I)),
    ("recipe", re.compile(r"\b(recipe|recipes|ingredients|preheat|tablespoon|teaspoon|cooking|baking|allrecipes|yummly|tasty)\b", re.I)),
    ("space", re.compile(r"\b(astronomy|nasa|planet|planets|galaxy|galaxies|nebula|telescope|spacecraft|constellation|solar\s+system|outer\s+space|exoplanet|milky\s+way|cosmos|stellarium)\b", re.I)),
    ("food", re.compile(r"\b(food|restaurant|restaurants|menu|meal|dish|dinner|lunch|breakfast|coffee|pizza|doordash|ubereats|grubhub|yelp)\b", re.I)),
    ("finance", re.compile(r"\b(finance|bank|banking|budget|expense|expenses|stock|stocks|crypto|wallet|credit\s+card|balance|investment|loan|currency|tax)\b", re.I)),
    ("payment", re.compile(r"\b(payment|pay\s+bill|transfer\s+money|venmo|paypal|cash\s+app|transaction|billing)\b", re.I)),
    ("receipt", re.compile(r"\b(receipt|invoice|order\s+summary)\b", re.I)),
    ("charts", re.compile(r"\b(chart|charts|graph|graphs|analytics|statistics|dashboard|diagram|forecast|temperature)\b", re.I)),
    ("music", re.compile(r"\b(music|song|songs|playlist|album|artist|spotify|soundcloud|audio|now\s+playing|radio|equalizer)\b", re.I)),
    ("podcast", re.compile(r"\b(podcast|podcasts|episode|episodes)\b", re.I)),
    ("video", re.compile(r"\b(video|videos|youtube|netflix|stream|streaming|movie|movies|trailer|tiktok|vimeo|watch\s+video|video\s+player)\b", re.I)),
    ("news", re.compile(r"\b(news|headline|headlines|breaking|newspaper|bbc|cnn|reuters|nytimes)\b", re.I)),
    ("article", re.compile(r"\b(article|articles|blog|magazine|wikipedia|encyclopedia|chrome|browser|webpage|website|read\s+more)\b", re.I)),
    ("study_notes", re.compile(r"\b(study|notes|note|flashcard|quiz|course|lesson|homework|dictionary|translate|ebook|book|books|audiobook|audiobooks|chapter|keep\s+notes)\b", re.I)),
    ("calendar", re.compile(r"\b(calendar|schedule|appointment|appointments|meeting|date\s+picker|month\s+view)\b", re.I)),
    ("reminder", re.compile(r"\b(reminder|reminders|todo|to-do|alarm|alarms|timer|checklist|clock)\b", re.I)),
    ("settings", re.compile(r"\b(settings|preferences|options\s+(?:screen|menu|page))\b", re.I)),
    ("notification", re.compile(r"\b(notification|notifications|alert|alerts|popup|dialog)\b", re.I)),
    ("homescreen", re.compile(r"\b(home\s+screen|homescreen|launcher|app\s+drawer|widget)\b", re.I)),
    ("sports", re.compile(r"\b(sports|scoreboard|tournament|league|football|basketball|soccer|baseball|tennis|nba|nfl|fitness|workout|running|step\s+count)\b", re.I)),
    ("game", re.compile(r"\b(game|games|leaderboard|puzzle|arcade|chess|sudoku|level\s+\d+)\b", re.I)),
    ("code", re.compile(r"\b(code|programming|github|terminal|json|html|python|syntax)\b", re.I)),
    ("quote", re.compile(r"\b(quote|quotes|affirmation)\b", re.I)),
    ("animal", re.compile(r"\b(dog|cat|pet|pets|animal|animals|puppy|kitten)\b", re.I)),
)


def extract_app_screen_tags(
    category: str | None,
    text: str,
    app_name: str | None = None,
) -> list[str]:
    """Map Play Store category and caption/goal/app keywords to Sift's tag vocabulary."""
    tags: list[str] = []
    seen: set[str] = set()

    def add_tag(tag: str) -> None:
        if tag in ALL_TOPICS and tag not in seen:
            seen.add(tag)
            tags.append(tag)

    cat_norm = (category or "").strip().lower()
    if cat_norm:
        if cat_norm in RICO_CATEGORY_TAGS:
            for t in RICO_CATEGORY_TAGS[cat_norm]:
                add_tag(t)
        elif cat_norm.startswith("game"):
            add_tag("game")

    combined = f"{app_name or ''} {text or ''}"
    for tag, pattern in _APP_KEYWORD_PATTERNS:
        if pattern.search(combined):
            add_tag(tag)

    return tags

REJECTED_SOURCES: list[dict[str, str]] = [
    {
        "source": "RICO raw (UIUC) / Android in the Wild (AITW) / OS-Atlas-data",
        "url": "https://interactionmining.org/rico",
        "license_found": "Custom Content Copyright Policy / Proprietary third-party app UIs",
        "reason": "Excluded by default; opt-in Round 2 app-screen mode uses bevaya/RICO-Screen2Words and smolagents/android-control only when --include-app-screens is passed.",
    },
    {
        "source": "WaveUI-25k (agentsea/wave-ui-25k)",
        "url": "https://huggingface.co/datasets/agentsea/wave-ui-25k",
        "license_found": "None / Compound (includes AGPL-3.0 GroundUI-18K and custom WebUI terms)",
        "reason": "Missing blanket permissive license; bundles AGPL-3.0 and custom-licensed subsets.",
    },
    {
        "source": "Hateful Memes (Facebook / Meta)",
        "url": "https://ai.meta.com/datasets/hateful-memes/",
        "license_found": "Research-only / Scraped & Getty-sourced imagery",
        "reason": "Explicitly forbidden by task specification; contains hateful content and non-permissive image terms.",
    },
    {
        "source": "Memotion / MemeCap / Evalita DankMemes",
        "url": "https://github.com/eujhwang/meme-cap",
        "license_found": "Apache-2.0 (code/annotations) / Unclear scraped social media images",
        "reason": "Meme images are scraped from Reddit/Imgflip/social media without permissive licenses on the underlying images.",
    },
    {
        "source": "ChartQA (HuggingFaceM4/ChartQA, ahmed-masry/ChartQA)",
        "url": "https://huggingface.co/datasets/HuggingFaceM4/ChartQA",
        "license_found": "GPL-3.0",
        "reason": "GPL-3.0 is not in the allowed permissive license list, and charts are scraped from third-party sites (Statista/Pew/OECD).",
    },
    {
        "source": "Food-101 (ETH Zurich)",
        "url": "https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/",
        "license_found": "Scientific fair use only (Foodspotting scraped photos)",
        "reason": "ETH Zurich license restricts usage to academic/scientific fair use and requires negotiating with photo owners for other uses.",
    },
    {
        "source": "DVQA",
        "url": "https://github.com/kushalkafle/DVQA_dataset",
        "license_found": "Custom academic / research-only terms",
        "reason": "Not released under an approved permissive open license.",
    },
    {
        "source": "HuggingFaceM4/WebSight v0.2",
        "url": "https://huggingface.co/datasets/HuggingFaceM4/WebSight",
        "license_found": "CC BY 4.0 (code) + external real images of unlisted provenance",
        "reason": "v0.2 embeds real external images without per-image license metadata; we use v0.1 (100% synthetic HTML/CSS) instead.",
    },
]


def canonicalize_topic(raw: str) -> str:
    """Normalize a user-provided topic filter token to a canonical tag."""
    token = raw.strip().lower().replace("-", "_").replace(" ", "_")
    return TOPIC_ALIASES.get(token, token)


def is_heldout_tags(tags: list[str] | set[str]) -> bool:
    """Return True if any tag belongs to the held-out topics."""
    return any(t in HELDOUT_TAGS for t in tags)


def assign_split(tags: list[str], rng=None) -> str:
    """Provisional split: heldout for held-out tags, else train.

    Val is chosen later by build_dataset._stratify_val (deterministic ~5% per kind).
    """
    if is_heldout_tags(tags):
        return "heldout"
    return "train"


ACCIDENTAL_SHARE_CAP = 0.03

# Login / permission / dialog-type app screens are capped (Round 3).
APP_DIALOG_SHARE_CAP = 0.05
APP_DIALOG_PATTERN = re.compile(
    r"\b(log\s*in|login|sign\s*in|sign\s*up|signup|password|forgot\s+password|create\s+account|register|"
    r"permission|permissions|allow|dialog|popup|pop-up|consent|accept|terms\s+of\s+service|privacy\s+policy)\b",
    re.I,
)


def is_app_dialog_like(tags: list[str], text: str) -> bool:
    return "login" in tags or bool(APP_DIALOG_PATTERN.search(text or ""))
