"""v3 diversified builders for generic screens (receipt, ticket, settings, notification, calendar, email,
charts, form). They reuse the v2 templates (rendered inside the v3 phone chrome) but draw their text from
much larger pools so renders are not near-identical."""

from __future__ import annotations

import random
from typing import Any

import text_pool_v3 as tp
from rendered_v3 import V3Spec, _mode, chrome_v3

_CUR = [("$", 1.0), ("₹", 83.0), ("€", 0.92), ("£", 0.79)]
_MERCHANTS = [
    ("GreenLeaf Roasters", [("Oat Latte", 4.75), ("Almond Croissant", 3.95), ("Cold Brew", 4.25), ("Blueberry Muffin", 3.4), ("Flat White", 4.1)]),
    ("Corner Bookshop", [("Pocket Notebook", 7.2), ("Gel Ink Pen Pack", 4.8), ("Paperback Novel", 12.5), ("Bookmark Set", 3.0), ("Sticky Notes", 2.5)]),
    ("Metro City Transit", [("Day Pass Zone 1-2", 6.5), ("Express Upgrade", 2.0), ("Single Ride", 2.4)]),
    ("FreshMart Grocery", [("Bananas 1kg", 1.9), ("Whole Milk 1L", 1.6), ("Brown Bread", 2.2), ("Free-range Eggs 12", 3.8), ("Basmati Rice 5kg", 9.5), ("Tomatoes 500g", 1.7)]),
    ("Sunrise Pharmacy", [("Vitamin C 60 tabs", 8.9), ("Hand Sanitizer", 3.2), ("Cough Syrup", 6.4), ("Bandage Pack", 2.8)]),
    ("Pixel Print Studio", [("Poster A2 Print", 14.0), ("Business Cards x100", 18.5), ("Photo Print 6x4", 0.9)]),
    ("Hungry Panda Noodles", [("Spicy Ramen", 9.5), ("Gyoza (6)", 5.9), ("Iced Green Tea", 2.8), ("Mochi Ice Cream", 4.5)]),
    ("Peak Fitness Club", [("Monthly Membership", 29.0), ("Yoga Class", 12.0), ("Protein Shake", 4.9)]),
    ("QuickFuel Station", [("Fuel 18.2 L", 24.6), ("Car Wash", 6.0), ("Water Bottle", 1.2)]),
    ("Bright Electronics", [("USB-C Cable", 9.9), ("Wireless Mouse", 19.5), ("Phone Case", 12.9), ("Screen Protector", 7.5)]),
]
_METHODS = ["UPI •••• 4821", "Debit Card •• 9014", "Wallet Balance", "Credit Card •• 3377", "Cash", "Net Banking"]


def build_receipt_v3(rng: random.Random) -> V3Spec:
    ctx = chrome_v3(rng)
    merchant, pool = rng.choice(_MERCHANTS)
    sym, mult = rng.choice(_CUR)
    items_raw = rng.sample(pool, k=min(len(pool), rng.randint(2, 4)))
    items = [{"qty": rng.choice([1, 1, 1, 2]), "name": n, "price": f"{sym}{p * mult:,.2f}"} for n, p in items_raw]
    sub = sum(it["qty"] * p * mult for it, (_, p) in zip(items, items_raw))
    tax = sub * rng.choice([0.0, 0.05, 0.08, 0.18])
    total = f"{sym}{sub + tax:,.2f}"
    ctx.update({"merchant": merchant, "items": items, "tax": f"{sym}{tax:,.2f}", "total": total, "timestamp": f"Dec {rng.randint(1, 18)}, 2026 · {ctx['status_time']}", "ref_id": f"TXN-{rng.randint(100000, 999999)}", "method": rng.choice(_METHODS)})
    known = f"Payment Successful {total} Paid to {merchant} | " + ", ".join(f"{i['name']} {i['price']}" for i in items)
    return V3Spec("receipt.html", ctx, ["receipt", "payment"], known, f"A {_mode(ctx)} phone screenshot of a payment confirmation and itemized receipt for {total} paid to {merchant}.", "CC0", family="receipt")


_ROUTES = [
    ("Flight Boarding Pass", "SkyLine Air SL-{n}", "BLR", "Bengaluru", "DEL", "New Delhi", "2h 45m", "1,740 km"),
    ("Flight Boarding Pass", "Aero Connect AC-{n}", "BOM", "Mumbai", "GOI", "Goa", "1h 10m", "440 km"),
    ("Flight Boarding Pass", "Nordic Wings NW-{n}", "LHR", "London", "AMS", "Amsterdam", "1h 15m", "360 km"),
    ("Rail E-Ticket", "Northern Express {n}", "LON", "London", "EDI", "Edinburgh", "4h 22m", "645 km"),
    ("Rail E-Ticket", "Coastline Rail {n}", "MAA", "Chennai", "CBE", "Coimbatore", "6h 05m", "500 km"),
    ("Rail E-Ticket", "Alpine Link {n}", "ZRH", "Zurich", "MUC", "Munich", "3h 30m", "310 km"),
    ("Intercity Bus Pass", "Valley Coach V-{n}", "SFO", "San Francisco", "LAX", "Los Angeles", "6h 15m", "615 km"),
    ("Intercity Bus Pass", "GreenLine G-{n}", "PNQ", "Pune", "BOM", "Mumbai", "3h 20m", "150 km"),
    ("Concert Ticket", "Harbour Hall Live", "ENT", "Main Entrance", "SEC", "Section B", "Doors 18:30", "Row 14"),
]


def build_ticket_v3(rng: random.Random) -> V3Spec:
    ctx = chrome_v3(rng)
    kind, carrier, oc, ocity, dc, dcity, dur, dist = rng.choice(_ROUTES)
    carrier = carrier.format(n=rng.randint(100, 999))
    seat = rng.choice(["14A · Gate 9", "22C · Gate 4", "Coach C · Seat 32", "Deck 1 · 08B", "Coach B · Seat 11", "31F · Gate 12"])
    ctx.update({"kind_label": kind, "carrier": carrier, "origin_code": oc, "origin_city": ocity, "dest_code": dc, "dest_city": dcity, "duration": dur, "date": f"{rng.randint(19, 31)} Dec 2026", "depart_time": f"{rng.randint(5, 22):02d}:{rng.choice(['00', '15', '30', '45'])}", "seat": seat, "distance": dist})
    known = f"{kind} {carrier} {oc} {ocity} to {dc} {dcity} Seat {seat}"
    return V3Spec("ticket.html", ctx, ["travel", "ticket", "map"], known, f"A {_mode(ctx)} phone screenshot of a {kind} from {ocity} ({oc}) to {dcity} ({dc}) with barcode and route graphic.", "CC0", family="ticket")


_SETTINGS_ROWS = [
    ("📶", "#2563eb", "Wi-Fi", "Connected to HomeFiber_5G", True), ("ᛒ", "#0ea5e9", "Bluetooth", "On · 2 devices paired", True),
    ("🌙", "#6366f1", "Dark Theme", "Follow system schedule", True), ("🔔", "#f59e0b", "Notifications", "App alerts & Do Not Disturb", False),
    ("🔋", "#16a34a", "Battery", "About 11 hr left", False), ("💾", "#64748b", "Storage", "64.2 GB used of 128 GB", False),
    ("🔒", "#dc2626", "Privacy & Security", "Screen lock, permissions", False), ("🔊", "#8b5cf6", "Sound & vibration", "Ring volume 70%", False),
    ("🖥", "#0891b2", "Display", "Brightness, font size", False), ("🌐", "#0d9488", "Language & region", "English (India)", False),
    ("🔄", "#475569", "System update", "Up to date · Dec 2026 patch", False), ("📍", "#e11d48", "Location", "On · High accuracy", True),
    ("👤", "#7c3aed", "Accounts", "2 accounts synced", False), ("✈", "#0369a1", "Airplane mode", "Off", True), ("🕶", "#9333ea", "Wallpaper & style", "Colors, icon shapes", False),
]


def build_settings_v3(rng: random.Random) -> V3Spec:
    ctx = chrome_v3(rng)
    rows = rng.sample(_SETTINGS_ROWS, rng.randint(6, 9))
    items = [{"icon": i, "color": c, "title": t, "subtitle": s, "has_toggle": tg, "on": (rng.random() < 0.65 if tg else False)} for i, c, t, s, tg in rows]
    ctx["items"] = items
    known = "Settings | " + " | ".join(f"{i['title']} {i['subtitle']}" for i in items)
    return V3Spec("settings.html", ctx, ["settings"], known, f"A {_mode(ctx)} phone screenshot of a system Settings list showing {', '.join(i['title'] for i in items[:5])} and more.", "CC0", family="settings")


_NOTIF = [
    ("PulseChat", "{n}", "Sent a photo: Are we still on for coffee at 5?"), ("CloudMail", "Flight itinerary confirmed", "Your boarding pass for Dec 22 is ready in TripPass."),
    ("AgendaDay", "Reminder: Project Review", "Starts in 25 minutes · Room 3B"), ("QuickPay", "Payment received", "You received 1,200 from {n}"),
    ("NewsNow", "Breaking: transit strike ends", "Services will resume from tomorrow morning."), ("FitTrack", "Goal reached", "You walked 10,000 steps today. Nice work!"),
    ("DeliverIt", "Your order is arriving", "Courier is 3 stops away · ETA 12 min"), ("PulseChat", "Family 🏠", "Mom: Dinner at 8, don't be late"),
    ("StudyBuddy", "Streak at risk", "Complete one lesson to keep your 14-day streak"), ("WeatherNow", "Rain starting soon", "Light rain from 5 pm. Carry an umbrella."),
    ("MusicBox", "New release", "Your favourite artist just dropped a new single"), ("CloudMail", "Weekly summary", "You have 4 unread messages and 2 invites"),
]


def build_notification_v3(rng: random.Random) -> V3Spec:
    ctx = chrome_v3(rng)
    pick = rng.sample(_NOTIF, rng.randint(3, 5))
    notifs = [{"app": a, "age": rng.choice(["now", "2m ago", "18m ago", "35m ago", "1h ago"]), "title": t.format(n=tp.person(rng)[0].split()[0]), "body": b.format(n=tp.person(rng)[0].split()[0])} for a, t, b in pick]
    ctx.update({"date_label": rng.choice(["Friday, December 18", "Monday, December 14", "Sunday, December 13"]), "notifications": notifs})
    known = f"{ctx['status_time']} | " + " | ".join(f"{n['app']}: {n['title']} {n['body']}" for n in notifs)
    return V3Spec("notification.html", ctx, ["notification", "homescreen"] + (["chat"] if any(n["app"] == "PulseChat" for n in notifs) else []), known, f"A {_mode(ctx)} phone lock screen with a large clock and {len(notifs)} stacked notifications from apps such as {notifs[0]['app']} and {notifs[1]['app']}.", "CC0", family="notification")


_EVENTS = [
    ("Team Standup & Sprint Triage", "Video Call", "#2563eb"), ("Dentist Checkup", "Oakwood Clinic", "#16a34a"), ("Evening Run + Stretch", "Riverside Park", "#f59e0b"),
    ("Reminder: Submit Monthly Report", "Task checklist", "#ec4899"), ("Physics Lab Session", "Block C, Room 204", "#0ea5e9"), ("Lunch with Meera", "Corner Cafe", "#f97316"),
    ("Parent-Teacher Meeting", "School Hall", "#8b5cf6"), ("Guitar Practice", "Home", "#14b8a6"), ("Book Club", "Central Library", "#a855f7"), ("Flight to Delhi", "Terminal 2", "#ef4444"),
    ("Pay electricity bill", "Reminder", "#64748b"), ("Yoga", "Studio 3", "#22c55e"),
]


def build_calendar_v3(rng: random.Random) -> V3Spec:
    ctx = chrome_v3(rng)
    start = rng.randint(1, 22)
    dows = ["M", "T", "W", "T", "F", "S", "S"]
    active = rng.randint(0, 6)
    days = [{"dow": d, "num": start + i, "active": i == active} for i, d in enumerate(dows)]
    sel = rng.sample(_EVENTS, rng.randint(3, 5))
    times = sorted(rng.sample(range(7, 21), len(sel)))
    events = [{"time": f"{h:02d}:{rng.choice(['00', '30'])} – {h + 1:02d}:{rng.choice(['00', '30'])}", "title": t, "location": l, "color": c} for h, (t, l, c) in zip(times, sel)]
    ctx.update({"days": days, "events": events, "month_label": rng.choice(["December 2026", "November 2026", "January 2027"])})
    known = f"{ctx['month_label']} AGENDA & REMINDERS | " + " | ".join(f"{e['time']} {e['title']}" for e in events)
    return V3Spec("calendar.html", ctx, ["calendar", "reminder"], known, f"A {_mode(ctx)} phone calendar and reminders screen for {ctx['month_label']} with a weekly date strip and {len(events)} colour-coded events.", "CC0", family="calendar")


_EMAILS = [
    ("Updated Notes & Reading List for Friday", "Hi team,\n\nI've uploaded the annotated summary slides and the reading list for this week's seminar. Let me know if you want me to cover section {n}.\n\nBest,\n{s}", "seminar_notes_v2.pdf", ["email", "study_notes"]),
    ("Order Receipt & Dispatch Confirmation #{r}", "Hello,\n\nThank you for your payment of ${p}. Your courier tracking number has been generated and your itemized receipt is attached below.\n\nRegards,\nBilling Desk", "receipt_{r}.pdf", ["email", "receipt"]),
    ("Your interview is scheduled", "Hi,\n\nWe'd like to invite you to a 45 minute interview on Monday at 11:00. Please confirm your availability and bring a photo ID.\n\nThanks,\n{s}\nRecruiting Team", "interview_details.pdf", ["email"]),
    ("Trip itinerary: Goa, 3 nights", "Hi all,\n\nSharing the itinerary. Flights are on the 22nd, the hotel is five minutes from the beach, and I've pencilled in a sunrise trek for day two.\n\nCheers,\n{s}", "goa_itinerary.pdf", ["email", "travel"]),
    ("Assignment 3 feedback", "Hello,\n\nGood work overall. Please revise the methodology section and resubmit by Friday. Marks for the results section were strong.\n\nRegards,\n{s}", "feedback_A3.pdf", ["email", "study_notes"]),
    ("Weekly team digest", "Hi everyone,\n\nThis week we shipped the new onboarding flow, closed 23 bugs and started planning the Q1 roadmap. Details below.\n\nThanks,\n{s}", "digest_week50.pdf", ["email"]),
    ("Invoice #{r} is due", "Dear customer,\n\nYour invoice of ${p} is due on December 28. You can pay from the link below or reply to this message for help.\n\nBest,\nAccounts", "invoice_{r}.pdf", ["email", "receipt", "payment"]),
]


def build_email_v3(rng: random.Random) -> V3Spec:
    ctx = chrome_v3(rng)
    sender = tp.person(rng)[0]
    subj, body, att, tags = rng.choice(_EMAILS)
    r = rng.randint(10000, 99999)
    fmt = {"n": rng.randint(2, 6), "s": sender, "r": r, "p": f"{rng.randint(12, 480)}.{rng.randint(10, 99)}"}
    subj, body, att = subj.format(**fmt), body.format(**fmt), att.format(**fmt)
    ctx.update({"subject": subj, "sender_name": sender, "initials": tp.initials(sender), "sender_email": sender.lower().replace(" ", ".") + "@example.org", "age": f"{rng.randint(1, 12)}:{rng.randint(10, 59)} {rng.choice(['AM', 'PM'])}", "body": body, "attachment": att})
    return V3Spec("email.html", ctx, list(tags), f"{subj} | From: {sender} | {body}", f"A {_mode(ctx)} phone email reader showing a message from {sender} with subject '{subj}' and an attached PDF.", "CC0", family="email")


def build_charts_v3(rng: random.Random) -> V3Spec:
    ctx = chrome_v3(rng)
    sym = rng.choice(["$", "₹", "€", "£"])
    pts = " ".join(f"{15 + i * 44},{rng.randint(25, 110)}" for i in range(8))
    kind = rng.choice(["expense", "portfolio", "steps", "sales"])
    neg = rng.random() < 0.3
    if kind == "expense":
        d = ("Monthly Budget Spent", f"{sym}{rng.randint(900, 4200):,}.{rng.randint(10, 99)}", f"-{rng.randint(1, 15)}.{rng.randint(1, 9)}% vs last month", "Weekly Spending Trend", [("Groceries & Markets", 462), ("Transit & Fuel", 184), ("Utilities & Internet", 215), ("Eating out", 128)])
    elif kind == "portfolio":
        d = ("Index Portfolio Balance", f"{sym}{rng.randint(5000, 90000):,}.{rng.randint(10, 99)}", (f"-{rng.randint(0, 3)}.{rng.randint(10, 99)}% today" if neg else f"+{rng.randint(0, 5)}.{rng.randint(10, 99)}% this week"), "6-Month Performance", [("Global Equity ETF", 14200), ("Short-Term Bonds", 6410), ("Cash Reserve", 4300)])
    elif kind == "steps":
        d = ("Steps Today", f"{rng.randint(2000, 16000):,}", f"+{rng.randint(1, 30)}% vs yesterday", "Last 7 days", [("Active minutes", 48), ("Calories", 612), ("Distance km", 7)])
    else:
        d = ("Store Revenue", f"{sym}{rng.randint(1200, 48000):,}", f"+{rng.randint(1, 22)}.{rng.randint(1, 9)}% this month", "Daily sales", [("Online orders", 312), ("In-store", 188), ("Returns", 14)])
    ctx.update({"metric_label": d[0], "metric_value": d[1], "delta_text": d[2], "negative": neg and kind == "portfolio" or d[2].startswith("-") and kind == "portfolio", "chart_title": d[3], "svg_points": pts, "rows": [{"label": a, "value": (f"{sym}{b:,}.00" if kind in ("expense", "portfolio") else f"{b:,}")} for a, b in d[4]]})
    known = f"{d[0]} {d[1]} {d[2]} | " + " ".join(f"{r['label']} {r['value']}" for r in ctx["rows"])
    tags = ["charts", "finance"] if kind in ("expense", "portfolio", "sales") else ["charts", "sports"]
    return V3Spec("charts.html", ctx, tags, known, f"A {_mode(ctx)} phone dashboard screen showing '{d[0]}' at {d[1]}, a line chart titled '{d[3]}' and a breakdown list.", "CC0", family="charts")


_FORMS = [
    ("Welcome back", "Sign in to your account to continue", [("Email address", "{e}"), ("Password", "••••••••••••")], "Sign In", "Forgot password? · Create a new account", ["form", "login"]),
    ("Create your account", "It only takes a minute", [("Full name", "{n}"), ("Email address", "{e}"), ("Password", "••••••••••")], "Sign Up", "By signing up you agree to the Terms and Privacy Policy", ["form", "login"]),
    ("Workshop Registration", "Fill out your details to reserve a seat", [("Full Name", "{n}"), ("Email", "{e}"), ("Track", "Computer Vision & Mobile ML")], "Submit Registration", "Confirmation sent immediately upon submit", ["form"]),
    ("Delivery address", "Where should we send your order?", [("Name", "{n}"), ("Street", "14 Lake View Road"), ("City / PIN", "Pune · 411001")], "Save address", "You can edit this later in your profile", ["form"]),
    ("Feedback", "Tell us how we're doing", [("Your name", "{n}"), ("Rating", "4 / 5"), ("Comments", "Loved the new update, but search is slow")], "Send feedback", "Thank you for helping us improve", ["form"]),
    ("Verify your phone", "We sent a 6-digit code to +91 98•••• 4210", [("Code", "4 8 2 1 9 0")], "Verify", "Didn't get a code? Resend in 0:24", ["form", "login"]),
]


def build_form_v3(rng: random.Random) -> V3Spec:
    ctx = chrome_v3(rng)
    title, sub, fields, cta, foot, tags = rng.choice(_FORMS)
    name = tp.person(rng)[0]
    email = name.lower().replace(" ", ".") + "@example.org"
    fl = [{"label": a, "value": b.format(n=name, e=email)} for a, b in fields]
    ctx.update({"badge_char": rng.choice(["P", "F", "◎", "A"]), "title": title, "subtitle": sub, "fields": fl, "cta": cta, "footer_text": foot})
    known = f"{title} | {sub} | " + " | ".join(f"{f['label']}: {f['value']}" for f in fl)
    return V3Spec("form.html", ctx, list(tags), known, f"A {_mode(ctx)} phone form screen titled '{title}' with {len(fl)} input fields and a '{cta}' button.", "CC0", family="form")


BUILDERS = {
    "receipt": build_receipt_v3, "ticket": build_ticket_v3, "settings": build_settings_v3, "notification": build_notification_v3,
    "calendar": build_calendar_v3, "email": build_email_v3, "charts": build_charts_v3, "form": build_form_v3,
}
