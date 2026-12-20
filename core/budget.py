"""Estimation de budget : calculée par le CODE à partir de prix relevés sur le web (data/prices.json),
jamais inventée par le LLM. Le LLM indique seulement quels lieux sont visités."""
import json
import re
from pathlib import Path

PRICES = json.loads((Path(__file__).resolve().parent.parent / "data" / "prices.json").read_text(encoding="utf-8"))

LOW = ["petit budget", "pas cher", "économique", "economique", "budget serré", "cheap", "low budget",
       "backpack", "routard", "étudiant", "etudiant"]


def detect_level(question: str) -> str:
    q = question.lower()
    return "petit" if any(w in q for w in LOW) else "moyen"


def detect_user_budget(question: str):
    """Budget donné par l'utilisateur, en MAD (ex : « 1500 DH », « 200 € »)."""
    m = re.search(r"(\d[\d\s.]*)\s*(dh|dhs|mad|dirhams?|€|euros?|eur)\b", question.lower())
    if not m:
        return None
    amount = float(re.sub(r"[\s.]", "", m.group(1)))
    if m.group(2).startswith(("€", "eur")):
        amount *= PRICES["eur_rate"]
    return round(amount)


def estimate(question: str, days: int, visited: list[dict]) -> dict:
    """visited = documents « lieu » de la base, dans l'ordre de visite."""
    level_key = detect_level(question)
    level = PRICES["levels"][level_key]
    lines = []
    for key in ["lodging", "food", "transport"]:
        item = level[key]
        lines.append({
            "category": {"lodging": "🛏️ Hébergement", "food": "🍽️ Repas", "transport": "🚕 Transport"}[key],
            "detail": f"{item['label']} · {days} × {item['min']}–{item['max']} MAD",
            "min": item["min"] * days, "max": item["max"] * days, "source": item["source"],
        })
    unpriced, free = [], []
    seen = set()
    for place in visited:
        if place["id"] in seen:
            continue
        seen.add(place["id"])
        entry = PRICES["entries"].get(place["id"])
        if entry is None:
            unpriced.append(place["title"])
            continue
        if entry["max"] == 0:
            free.append(place["title"])
            continue
        price = (
            f"{entry['min']} MAD" if entry["min"] == entry["max"] else f"{entry['min']}–{entry['max']} MAD")
        lines.append({"category": "🎟️ Entrée", "detail": f"{place['title']} · {price}",
                      "min": entry["min"], "max": entry["max"], "source": entry.get("source")})
    if free:
        lines.append({"category": "🆓 Accès libre", "detail": ", ".join(free), "min": 0, "max": 0, "source": None})
    total_min = sum(line["min"] for line in lines)
    total_max = sum(line["max"] for line in lines)
    rate = PRICES["eur_rate"]
    user_budget = detect_user_budget(question)
    verdict = None
    if user_budget:
        if total_max <= user_budget:
            verdict = ("ok", f"Votre budget de {user_budget} MAD couvre l'estimation haute.")
        elif total_min <= user_budget:
            verdict = ("juste", f"Votre budget de {user_budget} MAD est dans la fourchette : il faudra faire attention.")
        else:
            verdict = ("insuffisant", f"Votre budget de {user_budget} MAD est en dessous de l'estimation basse.")
    return {
        "level": level["label"], "days": days, "lines": lines, "unpriced": unpriced,
        "total_min": total_min, "total_max": total_max,
        "eur_min": round(total_min / rate), "eur_max": round(total_max / rate),
        "verdict": verdict, "checked": PRICES["checked"], "eur_source": PRICES["eur_source"],
    }
