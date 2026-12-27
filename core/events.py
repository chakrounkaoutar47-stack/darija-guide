"""Événements au Maroc, lus en direct sur Guichet.com (scraping), jamais inventés par le LLM.

Ce que l'on fait :
- on lit la première page de chaque catégorie (30 prochains événements), au plus une fois par heure ;
- on ne garde que les faits (titre, date, ville, salle, prix) et le lien officiel, ni image ni description ;
- si le site ne répond pas, on utilise la dernière copie (data/events_snapshot.json), signalée comme telle.

Mettre à jour la copie de secours :  py -m core.events
"""
import json
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

BASE = "https://guichet.com/ma-fr"
SOURCE = {"name": "Guichet.com", "url": BASE}
SNAPSHOT = Path(__file__).resolve().parent.parent / "data" / "events_snapshot.json"
CATEGORIES = ["concerts", "festivals", "theatre", "theatre-humour", "jeune-public", "sport",
              "famille-loisirs", "after-party", "soiree", "divertissement"]
CACHE_SECONDS = 3600
RETRY_SECONDS = 120  # après un échec, on n'attend pas une heure pour réessayer
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; events-reader/1.0)"}

_cache: dict = {"until": 0.0, "data": None}

# « Tous les jours de 11h à 22h » : une activité permanente (sa date Guichet est fictive), pas un événement daté
PERMANENT_RE = re.compile(r"tous les jours|7\s*/\s*7|\bouvert\b|\b(?:lundi|mardi)\b.*\d+\s*h", re.I)
POSTPONED_RE = re.compile(r"^\s*\(?\s*report[ée]e?s?\s*\)?\s*[-–:]*\s*", re.I)
CANCELLED_RE = re.compile(r"\bannul[ée]", re.I)


def fold(text: str) -> str:
    """minuscules sans accents"""
    text = unicodedata.normalize("NFKD", (text or "").lower().replace("’", "'"))
    return "".join(c for c in text if not unicodedata.combining(c))


def now_morocco() -> datetime:
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("Africa/Casablanca")).replace(tzinfo=None)
    except Exception:  # base des fuseaux absente (Windows) : GMT+1
        return datetime.now(timezone(timedelta(hours=1))).replace(tzinfo=None)


# ======================= lecture du site =======================
def parse_page(html: str) -> list[dict]:
    """Extrait les événements des données JSON que le site (Next.js) met dans sa page."""
    chunks = re.findall(r'self\.__next_f\.push\(\[1,"((?:[^"\\]|\\.)*)"\]\)', html)
    text = "".join(json.loads(f'"{c}"') for c in chunks)
    decoder, found = json.JSONDecoder(), {}
    for m in re.finditer(r'\{"id":\d+,"reference"', text):
        try:
            raw, _ = decoder.raw_decode(text, m.start())
            if not (raw.get("startAt") and raw.get("slug") and raw.get("title")):
                continue  # organisateurs, bannières...
            start = datetime.strptime(raw["startAt"], "%d/%m/%Y - %H:%M")
        except (ValueError, TypeError):
            continue
        custom = (raw.get("customDate") or "").strip()
        title = " ".join(raw["title"].split())
        category = raw.get("category") or {}
        found[raw["id"]] = {
            "id": raw["id"],
            "title": POSTPONED_RE.sub("", title),
            "start": start.isoformat(timespec="minutes"),
            "schedule": custom,
            # activité ouverte toute l'année : Guichet lui met une date fictive (souvent 23:59)
            "permanent": bool(PERMANENT_RE.search(custom)) or (start.hour, start.minute) == (23, 59),
            "city": ((raw.get("city") or {}).get("name") or "").strip(),
            "place": (raw.get("place") or {}).get("name") or "",
            "category": category.get("title") or "",
            "category_slug": category.get("slug") or "",
            "price": 0 if raw.get("free") else raw.get("price"),
            "postponed": bool(POSTPONED_RE.search(title)),
            "cancelled": bool(CANCELLED_RE.search(title)),
            "url": f"{BASE}/event/{raw['slug']}",
        }
    return list(found.values())


def _fetch_category(slug: str) -> list[dict]:
    r = requests.get(f"{BASE}/event/{slug}", headers=HEADERS, timeout=20)
    r.raise_for_status()
    r.encoding = "utf-8"
    return parse_page(r.text)


def scrape() -> tuple[list[dict], list[str]]:
    """Renvoie (événements, catégories qui n'ont pas pu être lues)."""
    def safe(slug):
        try:
            return _fetch_category(slug)
        except requests.RequestException:
            return None
    with ThreadPoolExecutor(max_workers=5) as pool:
        pages = list(pool.map(safe, CATEGORIES))
    events = {e["id"]: e for page in pages if page for e in page}
    return list(events.values()), [c for c, page in zip(CATEGORIES, pages) if page is None]


def load() -> dict:
    """{"events", "checked", "live", "failed"}, avec cache d'une heure et copie de secours."""
    if _cache["data"] and time.time() < _cache["until"]:
        return _cache["data"]
    events, failed = scrape()
    if events:
        data = {"events": events, "checked": now_morocco().strftime("%d/%m/%Y à %H:%M"), "live": True, "failed": failed}
    elif _cache["data"]:
        data = {**_cache["data"], "live": False}
    elif SNAPSHOT.exists():
        data = {**json.loads(SNAPSHOT.read_text(encoding="utf-8")), "live": False}
    else:
        raise RuntimeError("Guichet.com ne répond pas et aucune copie de secours n'existe.")
    _cache.update(data=data, until=time.time() + (CACHE_SECONDS if events else RETRY_SECONDS))
    return data


# ======================= compréhension de la question =======================
MONTHS = {"janvier": 1, "january": 1, "fevrier": 2, "february": 2, "mars": 3, "march": 3, "avril": 4, "april": 4,
          "mai": 5, "may": 5, "juin": 6, "june": 6, "juillet": 7, "july": 7, "aout": 8, "august": 8,
          "septembre": 9, "september": 9, "octobre": 10, "october": 10, "novembre": 11, "november": 11,
          "decembre": 12, "december": 12}

# (mots de la question, catégories Guichet, mots cherchés dans le titre)
KINDS = [
    (r"concerts?|musique|music", {"concerts"}, r"concert|live music"),
    (r"festivals?", {"festivals"}, r"festival"),
    (r"theatre|theater|humour|comedy|comedie|stand.?up", {"theatre", "theatre-humour"}, r"theatre"),
    (r"enfants?|famille|kids?|children|family|cirque|circus", {"jeune-public"}, r"cirque|enfant"),
    (r"sports?|match(?:s|es)?|football", {"sport"}, r"match|football"),
    (r"reveillon|nouvel an|new year'?s?(?: eve)?", set(), r"reveillon|nouvel an|new year"),
    (r"gnaoua|gnawa", set(), r"gnaoua|gnawa"),
    (r"chaabi", set(), r"chaabi"),
]


def _month_range(year: int, month: int) -> tuple[date, date]:
    nxt = date(year + month // 12, month % 12 + 1, 1)
    return date(year, month, 1), nxt - timedelta(days=1)


def find_period(question: str, today: date) -> tuple[date, date | None, str]:
    """(début, fin, libellé) ; fin = None : tous les événements à venir."""
    q = fold(question)
    if re.search(r"apres[- ]demain|day after tomorrow", q):
        d = today + timedelta(days=2)
        return d, d, "après-demain"
    if re.search(r"\bdemain\b|\btomorrow\b", q):
        d = today + timedelta(days=1)
        return d, d, "demain"
    if re.search(r"aujourd'?\s?hui|\btoday\b|ce soir|tonight|this evening", q):
        return today, today, "aujourd'hui"
    if re.search(r"week[- ]?end", q):
        saturday = today + timedelta(days=(5 - today.weekday()) % 7)
        if today.weekday() == 6:
            saturday = today - timedelta(days=1)
        if re.search(r"prochain|next", q):
            saturday += timedelta(days=7)
            return saturday, saturday + timedelta(days=1), "le week-end prochain"
        return max(today, saturday), saturday + timedelta(days=1), "ce week-end"
    monday = today - timedelta(days=today.weekday())
    if re.search(r"semaine prochaine|next week", q):
        return monday + timedelta(days=7), monday + timedelta(days=13), "la semaine prochaine"
    if re.search(r"cette semaine|this week", q):
        return today, monday + timedelta(days=6), "cette semaine"
    if re.search(r"mois prochain|next month", q):
        start, end = _month_range(today.year + today.month // 12, today.month % 12 + 1)
        return start, end, "le mois prochain"
    if re.search(r"ce mois|this month", q):
        return today, _month_range(today.year, today.month)[1], "ce mois-ci"
    names = "|".join(MONTHS)
    m = re.search(rf"\b(\d{{1,2}})(?:er)?\s+({names})\b", q) or re.search(rf"\b({names})\s+(\d{{1,2}})\b(?!\d)", q)
    if m:
        a, b = m.groups()
        day, month = (int(a), MONTHS[b]) if a.isdigit() else (int(b), MONTHS[a])
        try:
            d = date(today.year, month, day)
            d = d if d >= today else date(today.year + 1, month, day)
            return d, d, f"le {d:%d/%m/%Y}"
        except ValueError:
            pass
    # « may » et « march » sont aussi des mots anglais courants : il faut « in may »
    m = re.search(rf"\b(?:en|in|mois de|mois d'|debut|fin|during)\s*({names})\b", q)
    if m:
        month = MONTHS[m.group(1)]
        start, end = _month_range(today.year + (month < today.month), month)
        return max(start, today), end, f"en {start:%m/%Y}"
    return today, None, "à venir"


def _city_in(question: str, events: list[dict]) -> str | None:
    q = fold(question)
    aliases = {"casa": "Casablanca", "fez": "Fès", "tangier": "Tanger"}
    names = {fold(e["city"]): e["city"] for e in events if e["city"]} | {k: v for k, v in aliases.items()}
    return next((names[n] for n in sorted(names, key=len, reverse=True) if re.search(rf"\b{re.escape(n)}\b", q)), None)


def _group(events: list[dict]) -> list[dict]:
    """Un même spectacle joué plusieurs fois au même endroit = une seule carte avec plusieurs dates."""
    groups: dict = {}
    for e in sorted(events, key=lambda e: e["start"]):
        key = (fold(e["title"]), e["city"], e["place"])
        if key in groups:
            g = groups[key]
            g["dates"].append({"start": e["start"], "url": e["url"]})
            prices = [p for p in (g["price"], e["price"]) if p is not None]
            g["price"] = min(prices) if prices else None
        else:
            groups[key] = {**e, "dates": [{"start": e["start"], "url": e["url"]}]}
    return list(groups.values())


def search(question: str, city: str | None = None, now: datetime | None = None, data: dict | None = None) -> dict:
    """Filtre les événements selon la ville, la période et le genre demandés. Entièrement fait par le code."""
    now = now or now_morocco()
    data = data or load()
    q = fold(question)
    city = city or _city_in(question, data["events"])
    start, end, period = find_period(question, now.date())
    kinds = [(slugs, words) for asked, slugs, words in KINDS if re.search(rf"\b(?:{asked})\b", q)]

    def wanted(e):
        if e["cancelled"] or (city and fold(e["city"]) != fold(city)):
            return False
        title = fold(e["title"])
        return not kinds or any(e["category_slug"] in slugs or re.search(words, title) for slugs, words in kinds)

    dated, activities, later = [], [], []
    for e in filter(wanted, data["events"]):
        if e["permanent"]:
            activities.append(e)
            continue
        when = datetime.fromisoformat(e["start"])
        # un événement commencé depuis plus de 2 h n'intéresse plus personne
        if when < now - timedelta(hours=2):
            continue
        in_period = when.date() >= start and (end is None or when.date() <= end)
        (dated if in_period else later).append(e)
    return {"city": city, "period": period, "events": _group(dated),
            "later": [] if dated else _group(later)[:3],  # rien à cette date : on propose les prochains
            "activities": [] if kinds else _group(activities),
            "checked": data["checked"], "live": data["live"], "failed": data.get("failed", []), "source": SOURCE}


if __name__ == "__main__":
    evts, missing = scrape()
    if not evts:
        raise SystemExit("Aucun événement lu : la copie de secours n'est pas modifiée.")
    SNAPSHOT.write_text(json.dumps(
        {"events": evts, "checked": now_morocco().strftime("%d/%m/%Y à %H:%M"), "failed": missing},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(evts)} événements enregistrés dans {SNAPSHOT.name}. Catégories non lues : {missing or 'aucune'}")
