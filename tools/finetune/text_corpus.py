"""Permissively licensed text & template data pools for mobile UI rendering."""

from __future__ import annotations

import json
import logging
import random
import re
import time
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

USER_AGENT = "SiftDatasetBuilder/1.0 (https://github.com/peexr/Sift)"


def _request_json(url: str, params: dict[str, Any] | None = None, retries: int = 3) -> Any:
    for attempt in range(retries):
        try:
            resp = requests.get(
                url,
                params=params,
                headers={"User-Agent": USER_AGENT},
                timeout=12,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            if attempt == retries - 1:
                logger.warning("Text API failed after %d tries (%s): %s", retries, url, exc)
                return None
            time.sleep(1.0 * (2**attempt))
    return None


class TextCorpus:
    """Loads and caches CC BY-SA Wikipedia/Wikiquote & Apache-2.0 oasst1 text."""

    def __init__(self, cache_dir: Path, seed: int = 0) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.rng = random.Random(seed)
        self.wiki_articles: list[dict[str, str]] = []
        self.oasst_chats: list[list[str]] = []
        self.quotes: list[dict[str, str]] = []
        self._loaded = False

    def ensure_loaded(self, dry_run: bool = False) -> None:
        if self._loaded:
            return
        self._load_wikipedia(target=15 if dry_run else 80)
        self._load_oasst(target=12 if dry_run else 80)
        self._load_quotes(target=12 if dry_run else 60)
        self._loaded = True

    def _load_wikipedia(self, target: int) -> None:
        cache_file = self.cache_dir / "wikipedia_ccbysa.json"
        if cache_file.exists():
            try:
                self.wiki_articles = json.loads(cache_file.read_text(encoding="utf-8"))
                if len(self.wiki_articles) >= min(target, 10):
                    return
            except Exception:
                pass

        topics = [
            "astronomy",
            "botany",
            "architecture",
            "computing",
            "culinary arts",
            "athletics",
            "ecology",
            "classical music",
            "oceanography",
            "mathematics",
        ]
        results: list[dict[str, str]] = list(self.wiki_articles)
        seen_titles = {a["title"] for a in results}
        for topic in topics:
            if len(results) >= target:
                break
            data = _request_json(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": topic,
                    "gsrlimit": 10,
                    "prop": "extracts",
                    "exintro": 1,
                    "explaintext": 1,
                    "format": "json",
                },
            )
            if not data:
                continue
            pages = data.get("query", {}).get("pages", {})
            for page in pages.values():
                title = (page.get("title") or "").strip()
                extract = re.sub(r"\s+", " ", (page.get("extract") or "")).strip()
                low_ext = extract.lower()
                if any(b in low_ext for b in ("menswear", "clothing brand", "fashion brand", "album by", "film directed by")):
                    continue
                if title and len(extract) > 120 and title not in seen_titles:
                    seen_titles.add(title)
                    results.append(
                        {
                            "title": title,
                            "extract": extract[:900],
                            "topic": topic,
                            "license": "CC BY-SA 4.0",
                        }
                    )
                if len(results) >= target:
                    break

        if not results:
            results = list(_FALLBACK_WIKI)
        self.wiki_articles = results
        cache_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_oasst(self, target: int) -> None:
        cache_file = self.cache_dir / "oasst1_apache2.json"
        if cache_file.exists():
            try:
                self.oasst_chats = json.loads(cache_file.read_text(encoding="utf-8"))
                if len(self.oasst_chats) >= min(target, 10):
                    return
            except Exception:
                pass

        chats: list[list[str]] = []
        try:
            from datasets import load_dataset

            ds = load_dataset(
                "OpenAssistant/oasst1",
                split="train",
                streaming=True,
                trust_remote_code=False,
            )
            by_parent: dict[str, list[dict[str, Any]]] = {}
            roots: list[dict[str, Any]] = []
            for idx, row in enumerate(ds):
                if idx > 1200 or len(chats) >= target:
                    break
                if row.get("deleted") or row.get("lang") not in ("en", "es", "fr", "hi"):
                    continue
                txt = (row.get("text") or "").strip()
                if not txt or len(txt) > 220 or len(txt) < 8:
                    continue
                pid = row.get("parent_id")
                if pid is None:
                    roots.append(row)
                else:
                    by_parent.setdefault(pid, []).append(row)
            for root in roots:
                children = by_parent.get(root["message_id"], [])
                if children:
                    reply = children[0]
                    r_txt = root["text"].strip()
                    c_txt = reply["text"].strip()
                    combined = (r_txt + " " + c_txt).lower()
                    if any(b in combined for b in ("jeff bezos", "elon musk", "google", "amazon", "apple", "microsoft", "chatgpt")):
                        continue
                    pair = [r_txt, c_txt]
                    grandchildren = by_parent.get(reply["message_id"], [])
                    if grandchildren:
                        g_txt = grandchildren[0]["text"].strip()
                        if len(g_txt) <= 180:
                            pair.append(g_txt)
                    chats.append(pair)
                if len(chats) >= target:
                    break
        except Exception as exc:
            logger.warning("Failed streaming OpenAssistant/oasst1 (using fallback chats): %s", exc)

        if not chats:
            chats = list(_FALLBACK_OASST_CHATS)
        self.oasst_chats = chats
        cache_file.write_text(json.dumps(chats, ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_quotes(self, target: int) -> None:
        cache_file = self.cache_dir / "quotes_pd.json"
        if cache_file.exists():
            try:
                self.quotes = json.loads(cache_file.read_text(encoding="utf-8"))
                if self.quotes:
                    return
            except Exception:
                pass

        # Public-domain classic literary/scientific quotes
        self.quotes = list(_PUBLIC_DOMAIN_QUOTES)
        cache_file.write_text(json.dumps(self.quotes, ensure_ascii=False, indent=2), encoding="utf-8")

    def pick_wiki(self, topic_hint: str | None = None, exclude_heldout: bool = True) -> dict[str, str]:
        pool = self.wiki_articles or _FALLBACK_WIKI
        if exclude_heldout and not topic_hint:
            safe = [
                a for a in pool
                if a.get("topic", "").lower() not in ("astronomy", "culinary arts")
                and not any(k in (a.get("title", "") + " " + a.get("extract", "")).lower() for k in ("astronomy", "galaxy", "nebula", "telescope", "planet", "recipe", "voyager"))
            ]
            if safe:
                pool = safe
        if topic_hint:
            filtered = [a for a in pool if topic_hint in a.get("topic", "").lower()]
            if filtered:
                return self.rng.choice(filtered)
        return self.rng.choice(pool)

    def pick_oasst_chat(self) -> list[str]:
        return self.rng.choice(self.oasst_chats or _FALLBACK_OASST_CHATS)

    def pick_quote(self) -> dict[str, str]:
        return self.rng.choice(self.quotes or _PUBLIC_DOMAIN_QUOTES)


# ---------------------------------------------------------------------------
# Curated fallback & domain-specific text generators (CC0 / Public Domain)
# ---------------------------------------------------------------------------

GENERIC_NAMES: tuple[str, ...] = (
    "Aarav Mehta",
    "Priya Sharma",
    "Rohan Verma",
    "Ananya Iyer",
    "Maya Lin",
    "Lucas Alvarez",
    "Samira Hassan",
    "Noah Brooks",
    "Elena Novak",
    "Kabir Nair",
    "Devon Carter",
    "Zoya Khan",
    "Liam Patel",
    "Nadia Kim",
    "Tariq Mensah",
    "Clara Rossi",
)

GENERIC_HANDLES: tuple[str, ...] = (
    "@aarav_codes",
    "@priya_sketches",
    "@rohan_runs",
    "@ananya_notes",
    "@mayalin_dev",
    "@lucas_writes",
    "@samira_reads",
    "@noah_frames",
    "@elena_labs",
    "@kabir_builds",
    "@devon_daily",
    "@zoya_garden",
)

HINGLISH_HINDI_CHATS: list[dict[str, Any]] = [
    {
        "lang": "hinglish",
        "title": "Weekend Plans",
        "messages": [
            {"me": False, "text": "Bro kal subah 7 baje cycling chalna hai kya?", "time": "09:14"},
            {"me": True, "text": "Haan done! Par pehle chai peena padega warna neend nahi khulegi.", "time": "09:15"},
            {"me": False, "text": "Haha classic. Corner wale stall pe milte hain 6:50 ko.", "time": "09:16"},
            {"me": True, "text": "Perfect, alarm laga raha hoon abhi.", "time": "09:17"},
        ],
    },
    {
        "lang": "hindi",
        "title": "परिवार ग्रुप",
        "messages": [
            {"me": False, "text": "आज शाम को सब लोग घर पर समय से आ जाना, माँ ने गरम समोसे बनाए हैं।", "time": "16:20"},
            {"me": True, "text": "वाह! मैं बस मेट्रो से निकल ही रहा हूँ, 20 मिनट में पहुँच जाऊँगा।", "time": "16:22"},
            {"me": False, "text": "अदरक वाली चाय भी बन रही है, जल्दी आओ।", "time": "16:23"},
        ],
    },
    {
        "lang": "hinglish",
        "title": "Exam Prep Squad",
        "messages": [
            {"me": False, "text": "Yaar Operating Systems ke deadlock notes bhejna please.", "time": "22:04"},
            {"me": True, "text": "Bhej raha hoon, BankER's algorithm wala part revise kar lena zaroor.", "time": "22:05"},
            {"me": False, "text": "Shukriya bhai, kal subah library mein milte hain 9 AM.", "time": "22:06"},
        ],
    },
    {
        "lang": "hindi",
        "title": "अध्ययन समूह",
        "messages": [
            {"me": False, "text": "कल गणित की कक्षा सुबह 10 बजे के बजाय 11 बजे होगी।", "time": "19:40"},
            {"me": True, "text": "धन्यवाद बताने के लिए! क्या आज का असाइनमेंट जमा कर दिया?", "time": "19:42"},
            {"me": False, "text": "हाँ, बस आखिरी दो प्रश्न बाकी हैं।", "time": "19:44"},
        ],
    },
    {
        "lang": "spanish",
        "title": "Café del Viernes",
        "messages": [
            {"me": False, "text": "¿Nos vemos a las cinco en la plaza para tomar un café?", "time": "14:10"},
            {"me": True, "text": "¡Claro! Llevo la cámara nueva para probarla en el parque.", "time": "14:12"},
            {"me": False, "text": "Genial, allá te espero.", "time": "14:13"},
        ],
    },
]

ENGLISH_CHATS: list[dict[str, Any]] = [
    {
        "lang": "en",
        "title": "Design Sync",
        "messages": [
            {"me": False, "text": "Did you get a chance to check the updated color contrast?", "time": "10:05"},
            {"me": True, "text": "Yes, looks much cleaner in dark mode now. Ship it!", "time": "10:07"},
            {"me": False, "text": "Awesome, merging the PR right after lunch.", "time": "10:08"},
        ],
    },
    {
        "lang": "en",
        "title": "Housemates",
        "messages": [
            {"me": False, "text": "Heading to the market—do we need coffee beans or oat milk?", "time": "17:31"},
            {"me": True, "text": "Both! Also grab sourdough if the bakery still has any.", "time": "17:32"},
            {"me": False, "text": "Gotcha, back in 25 mins.", "time": "17:33"},
        ],
    },
    {
        "lang": "en",
        "title": "Trail Walkers",
        "messages": [
            {"me": False, "text": "Look who followed us along the ridge trail today!", "time": "11:42"},
            {"me": True, "text": "No way, such a photogenic buddy!", "time": "11:43"},
        ],
    },
]

TWEET_TEXTS: list[dict[str, Any]] = [
    {
        "text": "Spent 45 minutes debugging a failing test only to realize I forgot to save the config file. Happy Tuesday everyone.",
        "tags": ["tweet", "code"],
    },
    {
        "text": "Morning walk rule: if you spot a friendly cat or dog basking in a warm sunbeam, you are legally required to pause and say hello.",
        "tags": ["tweet", "animal"],
        "photo_cat": "animal",
    },
    {
        "text": "Tiny daily reminder: hydrate, stretch your shoulders, and check on your favorite four-legged friend.",
        "tags": ["tweet", "animal"],
        "photo_cat": "animal",
    },
    {
        "text": "Hot take: well-structured study notes with small hand-drawn diagrams beat 60-slide lecture decks every single time.",
        "tags": ["tweet", "study_notes"],
    },
    {
        "text": "Nothing prepares you for how quiet an outdoor landscape gets five minutes after sunrise.",
        "tags": ["tweet", "nature"],
        "photo_cat": "nature",
    },
    {
        "text": "Final whistle in stoppage time! What an unforgettable match from start to finish.",
        "tags": ["tweet", "sports"],
        "photo_cat": "sports",
    },
    {
        "text": "Tried something new from the kitchen today—homemade comfort food always hits the spot.",
        "tags": ["tweet", "food"],
        "photo_cat": "food",
    },
]

MEME_CAPTIONS: list[dict[str, str]] = [
    {"top": "WHEN YOUR CODE COMPILES", "bottom": "ON THE VERY FIRST TRY", "topic": "code"},
    {"top": "ME: JUST ONE MORE EPISODE", "bottom": "MY ALARM AT 6:00 AM", "topic": "general"},
    {"top": "NO THOUGHTS", "bottom": "JUST VIBES AND SNACKS", "topic": "animal"},
    {"top": "WHO NEEDS SLEEP", "bottom": "WHEN YOU HAVE THREE EXAMS TOMORROW", "topic": "study_notes"},
    {"top": "EXPECTATION: PRODUCTIVE SUNDAY", "bottom": "REALITY: STARING AT CEILING", "topic": "general"},
    {"top": "WHEN SOMEONE SAYS", "bottom": "THE BUG CANNOT BE REPRODUCED", "topic": "code"},
    {"top": "ME PRETENDING TO UNDERSTAND", "bottom": "THE LINEAR ALGEBRA LECTURE", "topic": "study_notes"},
    {"top": "LOOK AT THIS DISTINGUISHED", "bottom": "FELLOW WAITING FOR TREATS", "topic": "animal"},
    {"top": "ME AFTER ONE CUP OF COFFEE", "bottom": "READY TO REFACTOR EVERYTHING", "topic": "general"},
    {"top": "NOBODY:", "bottom": "ME AT 2 AM CHECKING THE FRIDGE:", "topic": "food"},
]

TWO_PANEL_MEMES: list[dict[str, Any]] = [
    {
        "header": "Weekend Plans vs Reality",
        "panels": ["Friday evening energy: let's conquer the world", "Sunday evening energy: staring into the void"],
        "topic": "general",
    },
    {
        "header": "Code Review Moods",
        "panels": ["Writing clever one-liners at midnight", "Reading them again on Monday morning"],
        "topic": "code",
    },
    {
        "header": "Group Project Roles",
        "panels": ["Says 'I'll handle the slides tonight'", "Actually opens the doc 20 minutes before class"],
        "topic": "study_notes",
    },
    {
        "header": "Morning Routine",
        "panels": ["Before first sip of coffee", "Five minutes after coffee kicks in"],
        "topic": "food",
    },
]

MULTI_PANEL_MEMES: list[dict[str, Any]] = [
    {
        "header": "Stages of Debugging a Race Condition",
        "panels": ["1. Looks fine", "2. Wait why", "3. Still broken", "4. Fixed by accident"],
        "topic": "code",
    },
    {
        "header": "My Mood Through the Workweek",
        "panels": ["Monday 9 AM", "Wednesday noon", "Friday 4 PM", "Saturday morning"],
        "topic": "general",
    },
    {
        "header": "Exam Prep Timeline",
        "panels": ["Week 1: Relaxed", "Week 6: Taking notes", "Night before: Panic", "After exam: Free"],
        "topic": "study_notes",
    },
]

SPACE_TWEETS_AND_MEMES: list[dict[str, str]] = [
    {"top": "HUMANS: ARGUING ABOUT TRAFFIC", "bottom": "JUPITER: BEING 1,300 EARTHS WIDE"},
    {"top": "LOOKING AT NEBULA PHOTOS", "bottom": "REALIZING MY DEADLINE IS TINY"},
    {"tweet": "Every new deep-field telescope mosaic makes our whole planet look like a single speck of dust floating in velvet."},
    {"tweet": "Fun astronomy fact: a day on Venus lasts longer than a Venusian year around the Sun."},
]

RECIPES_DATA: list[dict[str, Any]] = [
    {
        "title": "Roasted Garlic & Herb Tomato Soup",
        "keywords": ["soup", "tomato", "broth", "stew", "bowl"],
        "prep": "15 min",
        "cook": "30 min",
        "servings": "4 servings",
        "ingredients": [
            "800g ripe plum tomatoes, halved",
            "1 whole head of garlic, top trimmed",
            "2 tbsp extra-virgin olive oil",
            "1 medium yellow onion, quartered",
            "500ml vegetable broth",
            "Handful of fresh basil leaves, salt, black pepper",
        ],
        "steps": [
            "Roast tomatoes, onion, and garlic drizzled with olive oil at 200°C for 25 minutes.",
            "Squeeze roasted garlic cloves into a pot with the roasted vegetables and broth.",
            "Blend until velvety smooth, simmer 5 minutes with torn basil, and serve warm.",
        ],
    },
    {
        "title": "Spiced Chickpea & Spinach Skillet",
        "keywords": ["chickpea", "curry", "skillet", "spinach", "pan", "bowl"],
        "prep": "10 min",
        "cook": "20 min",
        "servings": "3 servings",
        "ingredients": [
            "2 cans chickpeas, drained and rinsed",
            "150g baby spinach",
            "1 tsp cumin seeds, 1 tsp smoked paprika",
            "3 cloves garlic, minced",
            "1 lemon, juiced",
            "2 tbsp olive oil, flaky sea salt",
        ],
        "steps": [
            "Toast cumin seeds in warm olive oil for 30 seconds, then sauté garlic.",
            "Toss in chickpeas and paprika; cook 8 minutes until lightly crisped.",
            "Fold in baby spinach until wilted, finish with fresh lemon juice.",
        ],
    },
    {
        "title": "Cardamom Spiced Bakery Buns & Pastries",
        "keywords": ["bun", "pastry", "pastries", "bread", "croissant", "cake", "bake", "sweet", "tart"],
        "prep": "20 min",
        "cook": "18 min",
        "servings": "8 buns",
        "ingredients": [
            "350g bread flour, 7g instant yeast",
            "180ml warm milk, 60g melted butter",
            "50g sugar, 1.5 tsp freshly ground cardamom",
            "1/2 tsp fine salt, pearl sugar for topping",
        ],
        "steps": [
            "Knead flour, warm milk, yeast, butter, sugar, cardamom, and salt into a smooth dough.",
            "Let rise 45 minutes, twist into knots, and proof on a parchment-lined tray.",
            "Bake at 200°C for 16–18 minutes until golden and fragrant.",
        ],
    },
    {
        "title": "Garlic Herb Olive Oil Pasta",
        "keywords": ["pasta", "noodle", "spaghetti", "penne", "macaroni", "lasagna"],
        "prep": "10 min",
        "cook": "15 min",
        "servings": "2 servings",
        "ingredients": [
            "250g dry pasta (spaghetti or penne)",
            "3 tbsp extra-virgin olive oil",
            "4 cloves garlic, thinly sliced",
            "1/2 tsp chili flakes, fresh parsley, grated cheese",
        ],
        "steps": [
            "Boil pasta in salted water until al dente, reserving half a cup of cooking water.",
            "Gently warm sliced garlic and chili flakes in olive oil until fragrant.",
            "Toss pasta with the infused oil, splash of pasta water, and chopped parsley.",
        ],
    },
    {
        "title": "Cardamom Banana Oat Pancakes",
        "keywords": ["pancake", "breakfast", "oat", "banana", "berry"],
        "prep": "8 min",
        "cook": "12 min",
        "servings": "2 servings",
        "ingredients": [
            "2 ripe bananas, mashed",
            "1 cup rolled oats, blended into flour",
            "1/2 cup milk or almond milk",
            "1/2 tsp ground cardamom",
            "1 tsp baking powder, pinch of salt",
        ],
        "steps": [
            "Whisk mashed bananas, milk, oat flour, cardamom, and baking powder into a thick batter.",
            "Pour ladlefuls onto a lightly oiled skillet over medium heat until bubbles form.",
            "Flip and cook 2 minutes more; top with sliced fruit and honey.",
        ],
    },
]

SHOPPING_PRODUCTS: list[dict[str, Any]] = [
    {
        "name": "Matte Insulated Steel Flask 750ml",
        "category": "Kitchen & Travel",
        "price": "$24.90",
        "old_price": "$32.00",
        "rating": "4.7",
        "reviews": "1,284",
        "highlights": ["24h cold / 12h hot vacuum wall", "Leak-proof loop cap", "BPA-free 18/8 stainless steel"],
    },
    {
        "name": "Wireless Mechanical Compact Keyboard 75%",
        "category": "Electronics",
        "price": "$79.00",
        "old_price": "$99.00",
        "rating": "4.8",
        "reviews": "642",
        "highlights": ["Hot-swappable tactile switches", "Tri-mode Bluetooth + USB-C", "4000mAh rechargeable battery"],
    },
    {
        "name": "Organic Stone-Ground Dark Chocolate 70%",
        "category": "Pantry & Snacks",
        "price": "$5.49",
        "old_price": "$6.99",
        "rating": "4.6",
        "reviews": "419",
        "highlights": ["Single-origin cocoa", "Zero refined palm oil", "Net weight 100g"],
    },
]

CODE_SNIPPETS: list[dict[str, str]] = [
    {
        "filename": "embed_index.py",
        "lang": "Python",
        "code": (
            "def cosine_similarity(a: list[float], b: list[float]) -> float:\n"
            "    dot = sum(x * y for x, y in zip(a, b))\n"
            "    na = sum(x * x for x in a) ** 0.5\n"
            "    nb = sum(y * y for y in b) ** 0.5\n"
            "    return dot / (na * nb + 1e-8)\n\n"
            "scores = sorted(items, key=lambda x: cosine_similarity(q, x.vec), reverse=True)\n"
            "print(f'Top match: {scores[0].title}')"
        ),
    },
    {
        "filename": "ClusterRepository.kt",
        "lang": "Kotlin",
        "code": (
            "suspend fun assignCluster(\n"
            "    embedding: FloatArray,\n"
            "    centroids: List<Centroid>\n"
            "): Centroid? = withContext(Dispatchers.Default) {\n"
            "    centroids.maxByOrNull { cosine(embedding, it.vector) }\n"
            "        ?.takeIf { cosine(embedding, it.vector) >= 0.42f }\n"
            "}"
        ),
    },
    {
        "filename": "query_metrics.sql",
        "lang": "SQL",
        "code": (
            "SELECT tag,\n"
            "       COUNT(*) AS total_screens,\n"
            "       ROUND(AVG(multi_label) * 100, 1) AS pct_multi\n"
            "FROM dataset_manifest\n"
            "WHERE split = 'train'\n"
            "GROUP BY tag\n"
            "ORDER BY total_screens DESC;"
        ),
    },
]

STUDY_NOTES_DATA: list[dict[str, Any]] = [
    {
        "title": "Linear Algebra — Eigenvalues & Spectral Theorem",
        "course": "MATH 204 · Lecture 11",
        "bullets": [
            "A vector v ≠ 0 is an eigenvector of A if Av = λv for scalar λ.",
            "Characteristic polynomial: det(A - λI) = 0 yields the spectrum.",
            "Every real symmetric matrix (A = Aᵀ) has real eigenvalues and orthogonal eigenvectors.",
            "Principal Component Analysis (PCA) projects data onto top-k eigenvectors of Σ.",
        ],
        "formula": "A = Q Λ Qᵀ   where   QᵀQ = I",
        "handwritten": False,
    },
    {
        "title": "Cellular Respiration Summary",
        "course": "BIO 102 · Exam Review",
        "bullets": [
            "Glycolysis (cytosol): Glucose → 2 Pyruvate + 2 ATP + 2 NADH",
            "Krebs Cycle (mitochondrial matrix): produces NADH, FADH₂, and CO₂",
            "Oxidative Phosphorylation: ~28–32 ATP via ATP synthase proton gradient",
        ],
        "formula": "C₆H₁₂O₆ + 6O₂ → 6CO₂ + 6H₂O + Energy",
        "handwritten": True,
    },
    {
        "title": "Contrastive Learning — InfoNCE Loss",
        "course": "CS 329 · Multimodal Notes",
        "bullets": [
            "Pull positive (image, text) pairs closer on the unit hypersphere.",
            "Push mismatched pairs in the batch apart using temperature τ.",
            "Hard negatives with overlapping tags improve fine-grained separation.",
        ],
        "formula": "L = -log( exp(sim(u, v⁺)/τ) / Σ exp(sim(u, vⱼ)/τ) )",
        "handwritten": True,
    },
]

_FALLBACK_WIKI: list[dict[str, str]] = [
    {
        "title": "Photosynthesis",
        "extract": "Photosynthesis is a system of biological processes by which photosynthetic organisms convert light energy into chemical energy, storing it in carbohydrate molecules synthesized from carbon dioxide and water.",
        "topic": "botany",
        "license": "CC BY-SA 4.0",
    },
    {
        "title": "Voyager program",
        "extract": "The Voyager program is an American scientific program that employs two robotic interstellar probes, Voyager 1 and Voyager 2, launched in 1977 to study the outer Solar System and interstellar space.",
        "topic": "astronomy",
        "license": "CC BY-SA 4.0",
    },
    {
        "title": "Alpine climate",
        "extract": "Alpine climate is the average weather for regions above the tree line, characterized by cold winters, short growing seasons, high solar radiation, and rapid temperature shifts between day and night.",
        "topic": "ecology",
        "license": "CC BY-SA 4.0",
    },
]

_FALLBACK_OASST_CHATS: list[list[str]] = [
    [
        "How do I keep sourdough starter active if I only bake once a week?",
        "Store it in the fridge after feeding, then take it out the night before baking and give it one warm refresh.",
        "Got it, thanks! Should I discard half before the refresh?",
    ],
    [
        "Explain the difference between TCP and UDP in two sentences.",
        "TCP establishes a reliable ordered connection with retransmissions, while UDP sends lightweight datagrams without delivery guarantees for lower latency.",
    ],
]

_PUBLIC_DOMAIN_QUOTES: list[dict[str, str]] = [
    {
        "quote": "Nothing in life is to be feared, it is only to be understood. Now is the time to understand more, so that we may fear less.",
        "author": "Marie Curie",
        "license": "Public Domain",
    },
    {
        "quote": "To live is the rarest thing in the world. Most people exist, that is all.",
        "author": "Oscar Wilde",
        "license": "Public Domain",
    },
    {
        "quote": "Look deep into nature, and then you will understand everything better.",
        "author": "Albert Einstein",
        "license": "Public Domain",
    },
    {
        "quote": "The happiness of your life depends upon the quality of your thoughts.",
        "author": "Marcus Aurelius",
        "license": "Public Domain",
    },
    {
        "quote": "Imagination is the discovering faculty, pre-eminently. It is that which penetrates into the unseen worlds around us.",
        "author": "Ada Lovelace",
        "license": "Public Domain",
    },
    {
        "quote": "The secret of getting ahead is getting started.",
        "author": "Mark Twain",
        "license": "Public Domain",
    },
]
