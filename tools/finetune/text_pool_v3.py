"""Large original (CC0) text pools and small generators for v3 rendered screens.

All strings are written for this project (no scraped social-media text). Names are common given names,
handles are derived from them, brands are fictional (`.example` domains).
"""

from __future__ import annotations

import random
import re
from typing import Any

FIRST_NAMES = [
    "Aarav", "Ananya", "Rohan", "Priya", "Kabir", "Meera", "Arjun", "Ishita", "Vikram", "Sneha", "Neha", "Rahul",
    "Zoya", "Imran", "Diya", "Karan", "Tara", "Aditya", "Riya", "Siddharth", "Maya", "Nikhil", "Pooja", "Dev",
    "Emma", "Liam", "Olivia", "Noah", "Sofia", "Lucas", "Mia", "Ethan", "Ava", "Mateo", "Chloe", "Jack", "Zara",
    "Omar", "Leila", "Yuki", "Hana", "Chen", "Lena", "Tomas", "Elena", "Samir", "Nadia", "Felix", "Ines", "Kofi",
    "Amara", "Jamal", "Sana", "Theo", "Ruth", "Marco", "Ayesha", "Ben", "Cleo", "Dani",
]
LAST_NAMES = [
    "Sharma", "Verma", "Iyer", "Khan", "Patel", "Rao", "Mehta", "Gupta", "Nair", "Singh", "Das", "Bose",
    "Smith", "Garcia", "Kim", "Silva", "Rossi", "Novak", "Ali", "Okafor", "Tanaka", "Cohen", "Weber", "Costa",
]
HANDLE_SUFFIX = ["", "_", "dev", "hq", "official", "xx", "22", "07", "daily", "writes", "codes", "snaps", "irl", "123"]


def person(rng: random.Random) -> tuple[str, str]:
    first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
    base = (first + rng.choice(["", "_", "."]) + last).lower().replace(".", "_") if rng.random() < 0.5 else first.lower()
    handle = "@" + base + rng.choice(HANDLE_SUFFIX)
    return f"{first} {last}", handle[:20]


def initials(name: str) -> str:
    parts = [p for p in name.split() if p]
    return (parts[0][0] + (parts[-1][0] if len(parts) > 1 else "")).upper()


AVATAR_COLORS = ["#6366f1", "#ec4899", "#0ea5e9", "#10b981", "#f59e0b", "#8b5cf6", "#ef4444", "#14b8a6", "#f97316", "#64748b"]

# ----------------------------------------------------------------------------- tweets
_PETS = ["my cat", "our dog", "this tiny kitten", "the neighbour's puppy", "my rabbit", "my old golden retriever", "our rescue beagle", "my parrot", "the stray outside my office", "my grandma's cat"]
_PET_DOES = [
    "just walked across my keyboard and deleted an hour of work", "has decided the laundry basket is a throne now",
    "stared at me for ten minutes until I gave up the sofa", "learned how to open the fridge", "waits at the door at exactly 6:30 every evening",
    "ignores the 40 dollar bed and sleeps in the cardboard box", "brought me a sock as a gift", "chased a leaf for twenty minutes and lost",
    "sneezed and then looked offended", "does the zoomies at 3 a.m. like it's a job", "refuses to eat unless I watch",
    "met the vacuum cleaner and chose violence",
]
_PET_END = ["10/10 would be judged again.", "Send help (and treats).", "Zero regrets.", "This is my life now.", "Anyone else?", "I love them so much.", "Monday mood.", "", ""]
_FOODS = ["masala dosa", "a burnt grilled cheese", "homemade ramen", "street tacos", "paneer tikka", "a giant slice of cake", "leftover biryani", "fresh sourdough", "a very questionable salad", "mango lassi"]
_FOOD_T = [
    "Nothing fixes a bad day like {f}.", "Tried making {f} from scratch. Result: edible. Progress.", "Hot take: {f} at midnight hits different.",
    "Will trade one of my personality traits for {f} right now.", "Lunch update: {f}. No notes.", "Day 12 of eating {f} because I can't cook anything else.",
]
_TECH_T = [
    "Spent two hours debugging only to find a missing comma. Software engineering is a lifestyle.",
    "git commit -m 'fix stuff' is not documentation and I will keep doing it.", "It works on my machine. Shipping my machine to the client.",
    "Reminder to back up your files. Future you says thanks.", "The best code I wrote this week was the code I deleted.",
    "Dark mode on, notifications off, coffee on. Let's ship.", "Wrote a 200 line function. Refactored it into 12. Nobody will ever know why.",
    "Standup would have been an email, but here we are.", "Learning Rust today. The compiler is yelling at me but kindly.",
    "My phone says screen time is up 30% this week. Rude but fair.",
]
_SPORT_T = [
    "What a finish!! Did not expect that in the last minute.", "Our captain just scored again. Unreal season.", "Match day. Blue scarf on, phone on silent, nerves on max.",
    "Five sets, three hours, zero fingernails left.", "That third quarter comeback was pure chaos. I love this sport.", "Finally ran my first 10k today. Legs are gone, heart is full.",
    "Ref, we need to talk.", "Morning ride done. 42 km before the city woke up.", "Cricket in the park hits different when the sun is setting.",
]
_HUMOR_T = [
    "Me: I'll sleep early tonight.\nAlso me at 2 a.m.: *reads about octopus biology*", "Adulthood is just deciding what to ignore in your inbox.",
    "My brain: remember that embarrassing thing from 2014?\nMe: no thanks\nMy brain: *plays it in 4K*", "Weekend plans: be a houseplant. Water me and leave me alone.",
    "Every group chat has one person who replies to a message from three days ago.", "I don't need an alarm. I need a polite ghost that says it's okay to wake up.",
    "Plot twist: the tea was the friends we made on the way.", "If I had a rupee for every unread email I'd finally afford a bigger inbox.",
    "Monday should come with a loading screen.", "Wifi has two speeds: 'works' and 'works when I'm not on a call'.",
    "The 'one more episode' rule is a scam and I fall for it every night.", "Cleaned my desk. Found three chargers and zero of the ones I need.",
]
_NATURE_T = [
    "Sunrise over the hills this morning. Worth the 5 a.m. alarm.", "Rain on the roof, chai in hand. Cannot recommend this enough.", "Found a hidden waterfall on today's hike. Pinning the spot.",
    "The sky behind the office just did this.", "Golden hour is the only thing I'm punctual for.", "Snow finally arrived and the whole street went quiet.", "Beach cleanup done. Two hours, 14 bags. Small things add up.",
]
_NEWS_T = [
    "New study suggests short daily walks improve focus more than coffee. Worth a read.", "City council approves plan for 20 new kilometres of protected bike lanes.",
    "Thread: five things the new phone update quietly changed.", "Local library extends opening hours to midnight during exam season.", "Researchers map the quietest places in the city. Spoiler: libraries and one cemetery.",
    "Breaking: the train strike is over. Services resume tomorrow morning.", "Open-source project reaches 10,000 stars, maintainers thank the community.",
]
_STUDY_T = [
    "Finals week energy: 3 notebooks, 2 highlighters, 0 sleep.", "Made flashcards for organic chemistry. They made me cry. Good sign?",
    "Pomodoro technique works until the 25 minutes include a snack run.", "Study group at the library, 6 pm. Bring notes, snacks and mercy.", "Finally understood eigenvectors. Took 3 videos and one existential crisis.",
]
_FITNESS_T = ["Gym at 6 a.m. Nobody is here and I feel invincible.", "Day 30 of stretching every morning. My back sends thanks.", "Rest day, which means walking 12,000 steps instead of 15,000."]
_MUSIC_T = ["This album on repeat since Friday. No skips.", "Live gig tonight. Ears will be ringing till Tuesday and I'm fine with it.", "Found a playlist called 'rainy library' and now I'm productive."]

_REPLY_T = [
    "Same here honestly.", "This made my morning.", "Saving this for later.", "Okay but why is this so accurate?", "Needed this today.", "Wait, what? Source?",
    "I'm screaming", "Bookmarked.", "100% agree.", "Not me reading this at 2 a.m.", "Lmao same", "This is the way.", "Underrated take.", "Can confirm.", "Sending this to my group chat",
    "Ha! Literally me", "Thanks for sharing!", "The last line got me.", "Big mood.", "Ok this deserves more likes.",
]
_REPLY_HI = ["Yaar ekdum sahi baat hai", "Ye toh meri kahani hai 😂", "Bhai kya baat hai", "Sahi pakde hain", "Mujhe bhi yehi lag raha tha"]

_LINK_CARDS = [
    ("Why short walks beat long meetings", "dailydigest.example", "A look at how movement breaks change focus, mood and meeting quality."),
    ("10 tiny habits that changed my mornings", "lifenotes.example", "Small changes with big effects: from water first thing to a ten minute tidy."),
    ("The quiet rise of open-source hardware", "techledger.example", "Community-built boards are showing up in classrooms, labs and kitchen tables."),
    ("Complete guide to budgeting on a student income", "moneymap.example", "Track, cut and save without giving up the things that matter to you."),
    ("City guide: 48 hours in the old town", "wanderpost.example", "Where to eat, what to skip, and the best light for photos."),
    ("How sourdough starters actually work", "kitchenlab.example", "The science of wild yeast and bacteria, explained without jargon."),
    ("Understanding battery health on modern phones", "gadgetwire.example", "What charging limits really do and when to ignore them."),
    ("A beginner's map of the night sky", "skywatch.example", "Constellations, planets and apps worth installing this winter."),
    ("What a decade of pet adoption data shows", "pawsandfacts.example", "Shelters, seasons and the surprising popularity of senior dogs."),
    ("The case for boring technology", "engblog.example", "Why the most reliable systems are built from well understood parts."),
    ("Interview prep: the questions nobody tells you about", "careerhub.example", "Salary, growth and what to ask the team on your final round."),
    ("Weekend trek: a 12 km loop with a view", "trailnotes.example", "Route, gear list and a short list of mistakes we made so you don't."),
]

_AD_ITEMS = [
    ("Ad", "Nimbus Notes", "Capture ideas, sync everywhere. Try 30 days free.", "Install"),
    ("Ad", "BrightBank", "Zero fee transfers across 40 countries. Open in minutes.", "Learn more"),
    ("Ad", "FreshCart", "Groceries to your door in 20 minutes. First order free delivery.", "Shop now"),
    ("Ad", "StudyBuddy+", "Flashcards that adapt to what you forget. 50% off this week.", "Get offer"),
    ("Ad", "Trailmix Shoes", "Lightweight daily trainers. Free returns for 60 days.", "Shop now"),
]


def tweet_text(rng: random.Random, topic: str | None = None) -> dict[str, Any]:
    """Return {text, tags, photo_cat} for a plain (non-held-out) post."""
    topic = topic or rng.choices(
        ["animal", "food", "tech", "sports", "humor", "nature", "news", "study", "fitness", "music"],
        weights=[17, 9, 10, 8, 20, 10, 8, 6, 4, 4],
    )[0]
    if topic == "animal":
        t = f"{rng.choice(_PETS).capitalize()} {rng.choice(_PET_DOES)}. {rng.choice(_PET_END)}".strip()
        return {"text": t, "tags": ["tweet", "animal"], "photo_cat": "animal"}
    if topic == "food":
        return {"text": rng.choice(_FOOD_T).format(f=rng.choice(_FOODS)), "tags": ["tweet", "food"], "photo_cat": "food"}
    if topic == "tech":
        return {"text": rng.choice(_TECH_T), "tags": ["tweet", "code"], "photo_cat": rng.choice(["objects", "objects", None])}
    if topic == "sports":
        return {"text": rng.choice(_SPORT_T), "tags": ["tweet", "sports"], "photo_cat": "sports"}
    if topic == "nature":
        return {"text": rng.choice(_NATURE_T), "tags": ["tweet", "nature"], "photo_cat": "nature"}
    if topic == "news":
        return {"text": rng.choice(_NEWS_T), "tags": ["tweet", "news"], "photo_cat": rng.choice(["people", "nature", None])}
    if topic == "study":
        return {"text": rng.choice(_STUDY_T), "tags": ["tweet", "study_notes"], "photo_cat": rng.choice(["handwritten_notes", "objects"])}
    if topic == "fitness":
        return {"text": rng.choice(_FITNESS_T), "tags": ["tweet", "sports"], "photo_cat": "sports"}
    if topic == "music":
        return {"text": rng.choice(_MUSIC_T), "tags": ["tweet", "music"], "photo_cat": rng.choice(["objects", "people"])}
    return {"text": rng.choice(_HUMOR_T), "tags": ["tweet"], "photo_cat": rng.choice(["reaction", "animal", "objects", "people"])}


def reply_text(rng: random.Random) -> str:
    return rng.choice(_REPLY_HI) if rng.random() < 0.12 else rng.choice(_REPLY_T)


def link_card(rng: random.Random) -> dict[str, str]:
    t, d, desc = rng.choice(_LINK_CARDS)
    return {"title": t, "domain": d, "desc": desc}


def ad_item(rng: random.Random) -> dict[str, str]:
    lab, brand, text, cta = rng.choice(_AD_ITEMS)
    return {"label": lab, "brand": brand, "text": text, "cta": cta}


# ----------------------------------------------------------------------------- chats
# Each scenario is a list of lines; "A"/"B"/"C" are speakers (B is the phone owner). {n} slots filled at build time.
CHAT_EN: list[tuple[str, list[tuple[str, str]]]] = [
    ("dinner", [("A", "Are we still on for dinner tonight?"), ("B", "Yes! What time works?"), ("A", "7:30? That new place near the station"), ("B", "Perfect, I'll book a table for {n}"), ("A", "Great, I'll be a bit late though, stuck at work"), ("B", "No worries, I'll order starters 😄"), ("A", "You're the best"), ("B", "See you there")]),
    ("project", [("A", "Did you push the latest changes?"), ("B", "Yes, branch is up to date"), ("A", "Tests are failing on the login screen though"), ("B", "Ugh. Checking now."), ("B", "Found it, an old fixture. Fixing"), ("A", "Thanks! Review in 10 mins?"), ("B", "Deal"), ("A", "Ship it after lunch 🚀")]),
    ("trip", [("A", "Flights for March are cheaper on Tuesday"), ("B", "Seriously? Send me the link"), ("A", "Sent. Window seats are going fast"), ("B", "Booked! Now we need a place to stay"), ("A", "I found a cabin near the lake, 4 beds"), ("B", "Looks amazing, adding it to our list"), ("A", "Should I make a packing doc?"), ("B", "Yes please, and a snacks section")]),
    ("study", [("A", "Do you have the notes from yesterday's lecture?"), ("B", "Yes, taking a photo of the whiteboard"), ("A", "Life saver. The proof on the last slide lost me"), ("B", "Same. Let's go through it at the library tomorrow"), ("A", "10 am? I'll bring coffee"), ("B", "10 is good. Chapter 4 too?"), ("A", "Chapter 4 too")]),
    ("family", [("A", "Dinner at Nani's on Sunday, everyone coming?"), ("B", "Yes, I'll bring dessert"), ("C", "Count me in 🙌"), ("A", "Please don't bring another cake"), ("B", "I make no promises"), ("C", "Mom says come early to help"), ("B", "Ok, 5 pm then"), ("A", "❤️")]),
    ("pet", [("A", "Look at this, he fell asleep in the shoe"), ("B", "Stop it, so cute 😭"), ("A", "He's been like that for an hour"), ("B", "Take a video before he wakes up"), ("A", "Already did"), ("B", "Send send send")]),
    ("delivery", [("A", "Your parcel is out for delivery"), ("B", "Thanks! Will someone be home between 4 and 6?"), ("A", "The driver will call 15 minutes before"), ("B", "Okay, I'll keep my phone nearby"), ("A", "Delivered. Please confirm."), ("B", "Got it, thank you!")]),
    ("gym", [("A", "Leg day tomorrow?"), ("B", "Only if you promise not to skip warmups"), ("A", "I never skip warmups"), ("B", "You skipped them last week 😅"), ("A", "Fine. 6:30 at the gym?"), ("B", "See you at 6:30")]),
    ("movie", [("A", "Which movie are we watching on Friday?"), ("B", "Something with a good soundtrack"), ("A", "The one about the astronauts?"), ("C", "Seen it, it's great"), ("B", "Okay that's decided, I'll get snacks"), ("A", "Popcorn, nothing else")]),
    ("work", [("A", "Can we move the 3 pm to tomorrow?"), ("B", "Sure, 11 am works for me"), ("A", "Sending an updated invite"), ("B", "Got it. Do you need the slides today?"), ("A", "If you can, yes, by 6"), ("B", "On it")]),
    ("birthday", [("A", "Happy birthday!! 🎂🎉"), ("B", "Thank you!! You remembered"), ("A", "Of course. Dinner on me this weekend"), ("B", "You don't have to do that"), ("A", "I insist. Pick a place"), ("B", "The ramen one?"), ("A", "Done 🍜")]),
    ("rent", [("A", "Rent is due on the 5th, did you transfer?"), ("B", "Sending right now"), ("A", "Thanks. The landlord also wants the meter reading"), ("B", "Will send a photo tonight"), ("A", "Perfect")]),
    ("lost", [("A", "Did I leave my charger at your place?"), ("B", "Checking... yes, black cable on the desk"), ("A", "Phew. I'll pick it up tomorrow"), ("B", "I'll leave it with the guard if I'm out"), ("A", "You're a hero")]),
    ("cricket", [("A", "Did you see that last over?"), ("B", "Unreal. I was shouting at the TV"), ("A", "My neighbour thought something was wrong"), ("B", "Final on Sunday, my place?"), ("A", "Bringing the snacks")]),
]
CHAT_HINGLISH: list[tuple[str, list[tuple[str, str]]]] = [
    ("plan", [("A", "Bro kal subah 7 baje cycling chalna hai kya?"), ("B", "Haan done! Par pehle chai peena padega"), ("A", "Haha classic. Corner wale stall pe milte hain"), ("B", "Perfect, alarm laga raha hoon abhi")]),
    ("exam", [("A", "Yaar kal ka paper kaisa tha?"), ("B", "Thoda tough tha, par theek gaya"), ("A", "Notes bhej dena na please"), ("B", "Ruk, photo kheench ke bhejta hoon"), ("A", "Thanks bhai, tu legend hai"), ("B", "Bas treat de dena 😂")]),
    ("food", [("A", "Aaj lunch me kya plan hai?"), ("B", "Biryani mangwate hain, bahut din ho gaye"), ("A", "Done, main order kar deta hoon"), ("B", "Extra raita bolna mat bhoolna"), ("A", "Pakka")]),
    ("travel", [("A", "Goa ka plan final hai na?"), ("B", "Haan bhai, tickets ho gaye"), ("A", "Hotel ka bhi dekh liya? Beach ke paas wala"), ("B", "Haan, 3 raat ke liye book hai"), ("A", "Mast, ab bas chhutti approve ho jaye")]),
    ("office", [("A", "Meeting kitne baje hai aaj?"), ("B", "4 baje, par shayad late hogi"), ("A", "Theek hai, tab tak ye report khatam kar leta hoon"), ("B", "Ek baar mujhe bhej dena, main check kar lunga"), ("A", "Ok, bhej raha hoon")]),
    ("friends", [("A", "Bhai Sunday ko match dekhne aa raha hai?"), ("B", "Obviously! Snacks kaun la raha hai?"), ("A", "Main chips, tu cold drink"), ("B", "Deal. Aur sab ko bol de 7 baje tak aa jaye"), ("A", "Group me daal diya")]),
]
CHAT_HINDI: list[tuple[str, list[tuple[str, str]]]] = [
    ("namaste", [("A", "नमस्ते! आज शाम को क्या कर रहे हो?"), ("B", "कुछ खास नहीं, घर पर ही हूँ"), ("A", "तो चाय पर आ जाओ, बहुत दिन हो गए"), ("B", "ठीक है, 6 बजे तक पहुँच जाऊँगा"), ("A", "बढ़िया, मैं इंतज़ार करूँगा")]),
    ("pariksha", [("A", "कल की परीक्षा की तैयारी कैसी चल रही है?"), ("B", "थोड़ी बाकी है, पर हो जाएगी"), ("A", "नोट्स चाहिए तो बताना"), ("B", "हाँ, ज़रूर भेज देना, धन्यवाद!")]),
    ("parivar", [("A", "रविवार को खाने पर सब आ रहे हैं न?"), ("B", "हाँ माँ, मैं मिठाई लेकर आऊँगा"), ("A", "ठीक है, समय पर आ जाना"), ("B", "जी, पक्का 😊")]),
    ("yatra", [("A", "छुट्टियों में कहाँ घूमने चलें?"), ("B", "पहाड़ों पर चलते हैं, मौसम अच्छा रहेगा"), ("A", "मुझे भी यही ठीक लगता है"), ("B", "तो मैं टिकट देखता हूँ")]),
]
CHAT_EMOJI: list[list[tuple[str, str]]] = [
    [("A", "😂😂😂"), ("B", "stoppp 🤣🤣"), ("A", "did you see his face 💀"), ("B", "I can't breathe 😭😭"), ("A", "send the video 🙏")],
    [("A", "good morning ☀️☕️"), ("B", "morning!! 🌸 slept like a rock 😴"), ("A", "lucky 😩 I'm running on 3 hours"), ("B", "coffee is on me ☕️💪")],
    [("A", "I got the job!!! 🎉🎉🥳"), ("B", "NO WAY 😭❤️"), ("A", "starting 1st of next month 🙌"), ("B", "party this weekend?? 🍕🎈"), ("A", "obviously 😎")],
    [("A", "omw 🏃‍♂️💨"), ("B", "ok 👍 we're at the usual table 🍔"), ("A", "order me fries 🍟🙏"), ("B", "done 😘")],
]
GROUP_NAMES = ["Weekend Gang 🎉", "Family ❤️", "Project Team", "Study Group 📚", "Cricket Crew 🏏", "Roomies", "College Friends", "Office Lunch Club 🍛", "Trip Planning ✈️", "Book Club"]
VOICE_DURS = ["0:07", "0:12", "0:23", "0:41", "1:05", "0:18", "0:09", "2:14"]
REPLY_QUOTE_PREFIX = ["", ""]

# ----------------------------------------------------------------------------- memes
MEME_CAPS: list[dict[str, str]] = [
    {"top": "WHEN YOUR CODE COMPILES", "bottom": "ON THE FIRST TRY", "topic": "code"},
    {"top": "ME: JUST ONE MORE EPISODE", "bottom": "MY ALARM AT 6 AM", "topic": "general"},
    {"top": "NO THOUGHTS", "bottom": "JUST VIBES AND SNACKS", "topic": "animal"},
    {"top": "MONDAY MORNING", "bottom": "ME AFTER ONE COFFEE", "topic": "general"},
    {"top": "WHEN THE TEACHER SAYS", "bottom": "OPEN BOOK TEST", "topic": "study"},
    {"top": "ME EXPLAINING MY PLAN", "bottom": "TO MY CAT AT 2 AM", "topic": "animal"},
    {"top": "NOBODY:", "bottom": "ME AT 3 AM: WHAT IF FISH HAVE FEELINGS", "topic": "general"},
    {"top": "TRYING TO STUDY", "bottom": "MY BRAIN: SNACKS", "topic": "study"},
    {"top": "WHEN THE WIFI RETURNS", "bottom": "AFTER 3 MINUTES", "topic": "general"},
    {"top": "WHEN THEY SAY 'QUICK CALL'", "bottom": "FORTY MINUTES LATER", "topic": "general"},
    {"top": "ME: I'LL START DIETING TOMORROW", "bottom": "TOMORROW: PIZZA", "topic": "food"},
    {"top": "WHEN IT'S FRIDAY", "bottom": "AND YOU HAVE NO PLANS", "topic": "general"},
    {"top": "MY SAVINGS ACCOUNT", "bottom": "WHEN I SEE A SALE", "topic": "general"},
    {"top": "ME AFTER SAYING 'LET ME CHECK MY CALENDAR'", "bottom": "I DON'T HAVE ONE", "topic": "general"},
    {"top": "TEACHER: ANY QUESTIONS?", "bottom": "ENTIRE CLASS: NO", "topic": "study"},
    {"top": "PETS WHEN YOU COME HOME", "bottom": "BEST DAY OF MY LIFE (AGAIN)", "topic": "animal"},
    {"top": "WHEN YOU HEAR THE SNACK DRAWER OPEN", "bottom": "ALL PETS ARRIVE INSTANTLY", "topic": "animal"},
    {"top": "ONE DOES NOT SIMPLY", "bottom": "UNSUBSCRIBE FROM NEWSLETTERS", "topic": "general"},
    {"top": "WHEN THE CODE WORKS", "bottom": "BUT YOU DON'T KNOW WHY", "topic": "code"},
    {"top": "SLEEP SCHEDULE", "bottom": "A SUGGESTION", "topic": "general"},
    {"top": "ME ACTING CALM", "bottom": "DURING THE EXAM", "topic": "study"},
    {"top": "GYM AT 6 AM", "bottom": "THE BED AT 5:59 AM", "topic": "sports"},
    {"top": "THE LAST SLICE OF PIZZA", "bottom": "EVERYONE: SO ANYWAY", "topic": "food"},
    {"top": "ME WHEN MY PHONE IS AT 1%", "bottom": "AND THE CHARGER IS ACROSS THE ROOM", "topic": "general"},
    {"top": "DEADLINE: TOMORROW", "bottom": "ME STARTING TONIGHT AT 11 PM", "topic": "study"},
    {"top": "I HAVE ABSOLUTELY NO IDEA", "bottom": "BUT I SAID IT CONFIDENTLY", "topic": "general"},
    {"top": "MY PLAN FOR THE WEEKEND", "bottom": "REALITY: NAP", "topic": "general"},
    {"top": "WHEN YOU FIND A LOST SOCK", "bottom": "BUT NOT ITS PAIR", "topic": "general"},
    {"top": "SOMEBODY: DO YOU WANT TO GO OUT?", "bottom": "ME: I HAVE PLANS (PAJAMAS)", "topic": "general"},
    {"top": "BREAKING NEWS", "bottom": "LOCAL MAN DRINKS WATER, FEELS GREAT", "topic": "general"},
]
HINGLISH_MEME = [
    {"top": "JAB DOST BOLE", "bottom": "5 MINUTE MEIN AA RAHA HOON", "topic": "general"},
    {"top": "EXAM SE EK RAAT PEHLE", "bottom": "SYLLABUS: ARRE YE BHI HAI?", "topic": "study"},
    {"top": "MAA: KHANA KHAYA?", "bottom": "ME: HAAN (CHIPS KHAYE THE)", "topic": "general"},
    {"top": "MONDAY KO", "bottom": "MERA MOOD: RESIGNATION LETTER", "topic": "general"},
]
TWITTER_MEME_TEXT = [
    "me: I should drink more water\nmy body: absolutely not",
    "no one:\nabsolutely no one:\nmy phone at 1%: we need to talk",
    "how it started vs how it's going",
    "the group chat when someone says 'let's plan something'",
    "my brain at 3 am vs my brain during the exam",
    "me explaining to my cat why I need my keyboard back",
    "pov: you said 'five more minutes' and it's been two hours",
    "it's not procrastination if I'm making a very detailed schedule",
    "when the code works on the first try and I don't trust it",
    "expectation vs reality: weekend edition",
    "this is fine (it is not fine)",
    "me pretending to understand the meeting",
    "when you have 14 tabs open and none of them are the one you need",
    "being an adult is just googling things with confidence",
]
MEME_PANEL_SETS: list[tuple[str, list[str], str]] = [
    ("Expectation vs Reality", ["Expectation: I will study all day", "Reality: I reorganised my desk"], "study"),
    ("Monday vs Friday", ["Monday me", "Friday me"], "general"),
    ("Before coffee / After coffee", ["Before coffee", "After coffee"], "general"),
    ("How I think I look / How I look", ["How I think I look at the gym", "How I actually look"], "sports"),
    ("Cats vs Dogs", ["Cat: I own this house", "Dog: I love this house"], "animal"),
    ("Plan vs What happened", ["The plan", "What actually happened"], "general"),
    ("Me in the morning / at night", ["Me at 8 am", "Me at 11 pm"], "general"),
    ("Dieting", ["Me ordering a salad", "Me eyeing the fries"], "food"),
]
MULTI_PANELS: list[tuple[str, list[str], str]] = [
    ("Stages of Debugging", ["Denial", "Anger", "Bargaining", "It was a typo"], "code"),
    ("Sunday evening", ["4 pm: plenty of time", "6 pm: still okay", "8 pm: panic", "11 pm: 'what homework'"], "study"),
    ("Pet logic", ["I want in", "I want out", "I want in", "Why is the door closed"], "animal"),
    ("Cooking show vs me", ["The recipe", "Step 1", "Step 3", "My kitchen"], "food"),
]
MEME_SUBREDDIT = ["r/memes", "r/relatable", "r/aww", "r/mildlyinteresting", "r/ProgrammerHumor", "r/StudyTips", "r/funny", "r/Eyebleach"]

# ----------------------------------------------------------------------------- study material
STUDY_SETS: list[dict[str, Any]] = [
    {"subject": "Physics", "course": "PHY 101 · Lecture 6", "title": "Newton's Laws and Free Body Diagrams", "bullets": ["First law: an object keeps its velocity unless a net force acts.", "Second law: F = m a (net force equals mass times acceleration).", "Third law: forces come in equal and opposite pairs.", "Draw FBD: isolate the body, mark gravity, normal, friction, tension."], "formula": "ΣF = m·a      W = m·g", "tags": ["study_notes"]},
    {"subject": "Chemistry", "course": "CHM 210 · Week 4", "title": "Le Chatelier's Principle", "bullets": ["A system at equilibrium shifts to oppose an imposed change.", "Adding reactant shifts equilibrium toward products.", "Raising temperature favours the endothermic direction.", "Catalysts change rate, not the position of equilibrium."], "formula": "K = [C]^c [D]^d / [A]^a [B]^b", "tags": ["study_notes"]},
    {"subject": "Biology", "course": "BIO 120 · Lecture 9", "title": "Cell Respiration: Glycolysis to ATP", "bullets": ["Glycolysis (cytoplasm): glucose → 2 pyruvate, net 2 ATP.", "Krebs cycle (matrix): produces NADH, FADH2 and CO2.", "Electron transport chain makes ~26-28 ATP.", "Oxygen is the final electron acceptor."], "formula": "C6H12O6 + 6 O2 → 6 CO2 + 6 H2O + ATP", "tags": ["study_notes"]},
    {"subject": "Economics", "course": "ECO 101 · Chapter 3", "title": "Supply, Demand and Elasticity", "bullets": ["Demand curve slopes down: higher price, lower quantity.", "Equilibrium where quantity supplied equals quantity demanded.", "Elastic goods: % change in Q larger than % change in P.", "Price ceilings below equilibrium create shortages."], "formula": "Ed = (%ΔQd) / (%ΔP)", "tags": ["study_notes", "charts"]},
    {"subject": "Computer Science", "course": "CS 201 · Lecture 12", "title": "Big-O and Recursion", "bullets": ["Big-O gives an upper bound on growth as n grows.", "Binary search is O(log n); merge sort is O(n log n).", "Recursion needs a base case and a smaller subproblem.", "Memoization trades memory for time."], "formula": "T(n) = 2T(n/2) + O(n) ⇒ O(n log n)", "tags": ["study_notes", "code"]},
    {"subject": "Mathematics", "course": "MATH 204 · Lecture 11", "title": "Eigenvalues and Spectral Theorem", "bullets": ["Av = λv for a nonzero vector v.", "Characteristic polynomial: det(A − λI) = 0.", "Symmetric matrices have real eigenvalues.", "PCA projects data onto top eigenvectors."], "formula": "A = QΛQᵀ,  QᵀQ = I", "tags": ["study_notes"]},
    {"subject": "History", "course": "HIS 150 · Week 7", "title": "Causes of the First World War", "bullets": ["Alliance system: Triple Entente vs Triple Alliance.", "Rising nationalism in the Balkans.", "Naval and colonial rivalry between great powers.", "Assassination in Sarajevo triggered mobilisation."], "formula": "Key dates: 1914 · 1917 · 1918", "tags": ["study_notes"]},
    {"subject": "Statistics", "course": "STA 130 · Lecture 5", "title": "Hypothesis Testing Basics", "bullets": ["H0: no effect. H1: there is an effect.", "p-value: probability of data this extreme if H0 is true.", "Type I error: rejecting a true H0 (alpha).", "Confidence interval: range consistent with the data."], "formula": "z = (x̄ − μ) / (σ / √n)", "tags": ["study_notes", "charts"]},
    {"subject": "Psychology", "course": "PSY 100 · Lecture 3", "title": "Memory: Encoding, Storage, Retrieval", "bullets": ["Sensory memory lasts milliseconds to seconds.", "Short-term memory holds about 7 ± 2 items.", "Spaced repetition beats cramming for long-term recall.", "Retrieval cues improve recall."], "formula": "Ebbinghaus: R = e^(−t/S)", "tags": ["study_notes"]},
    {"subject": "Organic Chemistry", "course": "CHM 301 · Lecture 8", "title": "SN1 vs SN2 Reactions", "bullets": ["SN2: one step, backside attack, inversion of configuration.", "SN1: carbocation intermediate, racemisation.", "Tertiary favours SN1; primary favours SN2.", "Polar aprotic solvents speed up SN2."], "formula": "rate(SN2) = k [RX][Nu⁻]", "tags": ["study_notes"]},
    {"subject": "Geography", "course": "GEO 110 · Week 2", "title": "Plate Tectonics", "bullets": ["Lithosphere is split into tectonic plates.", "Divergent, convergent and transform boundaries.", "Subduction zones produce volcanoes and deep trenches.", "Earthquakes concentrate along plate boundaries."], "formula": "Ring of Fire: 75% of volcanoes", "tags": ["study_notes", "nature"]},
    {"subject": "English", "course": "ENG 202 · Seminar 4", "title": "Narrative Voice in Modern Fiction", "bullets": ["First person: limited but intimate.", "Unreliable narrator creates tension and irony.", "Free indirect speech blends narrator and character.", "Setting reflects the character's inner state."], "formula": "Thesis = claim + reason + evidence", "tags": ["study_notes"]},
]
QUIZ_QUESTIONS: list[dict[str, Any]] = [
    {"q": "Which data structure uses LIFO ordering?", "opts": ["Queue", "Stack", "Heap", "Graph"], "ans": 1, "course": "CS 201 · Quiz 3"},
    {"q": "What is the powerhouse of the cell?", "opts": ["Nucleus", "Ribosome", "Mitochondrion", "Golgi body"], "ans": 2, "course": "BIO 120 · Quiz 2"},
    {"q": "Which law states that F = m a?", "opts": ["First law", "Second law", "Third law", "Law of gravitation"], "ans": 1, "course": "PHY 101 · Quiz 1"},
    {"q": "What is the derivative of sin(x)?", "opts": ["cos(x)", "−sin(x)", "tan(x)", "−cos(x)"], "ans": 0, "course": "MATH 101 · Quiz 5"},
    {"q": "Which of these is a noble gas?", "opts": ["Nitrogen", "Oxygen", "Argon", "Chlorine"], "ans": 2, "course": "CHM 210 · Quiz 1"},
    {"q": "A price ceiling below equilibrium causes:", "opts": ["Surplus", "Shortage", "No change", "Deflation"], "ans": 1, "course": "ECO 101 · Quiz 4"},
    {"q": "Time complexity of binary search?", "opts": ["O(n)", "O(n log n)", "O(log n)", "O(1)"], "ans": 2, "course": "CS 201 · Quiz 6"},
]
TEXTBOOK_PAGES = [
    ("Chapter 3 · Energy and Work", "Work is done when a force moves an object through a distance. The unit of work is the joule, defined as one newton acting through one metre. When the force is not parallel to the motion, only the component along the displacement contributes. Kinetic energy depends on mass and the square of speed, so doubling the speed quadruples the energy. Potential energy depends on position, such as height in a gravitational field."),
    ("Chapter 7 · The Cell Cycle", "The cell cycle consists of interphase and the mitotic phase. During interphase the cell grows, copies its DNA and prepares for division. Mitosis separates the duplicated chromosomes into two nuclei, followed by cytokinesis, which divides the cytoplasm. Checkpoints monitor DNA damage and chromosome attachment, and failures at these checkpoints can lead to uncontrolled growth."),
    ("Chapter 2 · Supply and Demand", "A market brings together buyers and sellers. The quantity demanded of a good falls as its price rises, holding other factors constant. The quantity supplied rises with price. Where the two curves intersect, the market clears. Shifts of either curve, caused by income, tastes, input costs or technology, move the equilibrium price and quantity."),
    ("Chapter 5 · Sorting Algorithms", "Sorting arranges elements in order. Simple algorithms such as insertion sort take quadratic time in the worst case, while merge sort and heap sort guarantee n log n. Stability matters when records with equal keys must keep their original order. In practice, library sorts combine several strategies to be fast on partially sorted data."),
]
SLIDE_DECKS = [
    ("Introduction to Machine Learning", ["Supervised vs unsupervised learning", "Features, labels and loss functions", "Train / validation / test splits", "Overfitting and regularisation"]),
    ("Renewable Energy Overview", ["Solar, wind, hydro, geothermal", "Capacity factor and storage", "Grid integration challenges", "Cost trends over the last decade"]),
    ("Project Management Basics", ["Scope, time and cost triangle", "Gantt charts and milestones", "Risk register and mitigation", "Retrospectives that actually help"]),
    ("Human Digestive System", ["Mouth, oesophagus and stomach", "Small intestine: absorption", "Large intestine: water balance", "Accessory organs: liver, pancreas"]),
]
PDF_TITLES = ["Lecture_Notes_Week6.pdf", "Chapter4_Summary.pdf", "Exam_Revision_Sheet.pdf", "Lab_Report_Template.pdf", "Reading_List_Fall.pdf", "Formula_Sheet.pdf"]


def pick_chat(rng: random.Random, lang: str) -> tuple[str, list[tuple[str, str]]]:
    if lang == "hindi":
        return rng.choice(CHAT_HINDI)
    if lang == "hinglish":
        return rng.choice(CHAT_HINGLISH)
    if lang == "emoji":
        return "emoji", rng.choice(CHAT_EMOJI)
    return rng.choice(CHAT_EN)


_NUM_RE = re.compile(r"\{n\}")


def fill(line: str, rng: random.Random) -> str:
    return _NUM_RE.sub(str(rng.choice([2, 3, 4, 6])), line)
