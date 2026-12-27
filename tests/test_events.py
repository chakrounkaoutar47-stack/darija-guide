"""Tests sans réseau ni clé API :  py -m unittest discover tests"""
import json
import sys
import unittest
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import events as E  # noqa: E402
from core.agent import build_agent, keyword_route  # noqa: E402
from core.rag import KnowledgeBase, PhraseBook  # noqa: E402

NOW = datetime(2026, 12, 27, 12, 0)  # un dimanche


def raw(i, title, start, city="Marrakech", slug="concerts", **kw):
    return {"id": i, "reference": "x", "title": title, "slug": f"{slug}/e-{i}", "startAt": start, "price": 100,
            "free": False, "customDate": None, "city": {"name": city}, "place": {"name": "Salle"},
            "category": {"title": slug, "slug": slug}, **kw}


def page(*items):
    # même format que le site : JSON compact
    # le site coupe ses données en plusieurs morceaux : le découpage tombe ici au milieu d'un événement
    body = json.dumps({"events": list(items)}, ensure_ascii=False, separators=(",", ":"))
    a, b = body[:90], body[90:]
    return "".join(f"<script>self.__next_f.push([1,{json.dumps(x)}])</script>" for x in (a, b))


EVENTS = E.parse_page(page(
    raw(1, "Gnaoua à Marrakech", "27/12/2026 - 20:00"),
    raw(2, "Matinée", "27/12/2026 - 09:00"),
    raw(3, "( Reporté ) - Tribute", "02/01/2027 - 20:00", "Rabat"),
    raw(4, "Quad", "31/12/2026 - 23:59", slug="divertissement", customDate="Tous les jours de 10h à 16h"),
    raw(5, "Cirque", "28/12/2026 - 11:00", slug="famille-loisirs"),
    raw(6, "Cirque", "30/12/2026 - 11:00", slug="famille-loisirs", price=80),
    raw(7, "Annulé : Show", "03/01/2027 - 20:00"),
    {"id": 8, "reference": "x", "title": "Un organisateur", "slug": "producer/x"},
))
DATA = {"events": EVENTS, "checked": "27/12/2026", "live": True}


def find(q):
    return E.search(q, now=NOW, data=DATA)


class Events(unittest.TestCase):
    def test_parse(self):
        self.assertEqual({e["id"] for e in EVENTS}, set(range(1, 8)))
        postponed = next(e for e in EVENTS if e["id"] == 3)
        self.assertTrue(postponed["postponed"])
        self.assertEqual(postponed["title"], "Tribute")

    def test_all_upcoming(self):
        r = find("is there an event happening?")
        self.assertEqual([e["title"] for e in r["events"]], ["Gnaoua à Marrakech", "Cirque", "Tribute"])
        self.assertEqual([e["title"] for e in r["activities"]], ["Quad"])
        circus = r["events"][1]
        self.assertEqual((len(circus["dates"]), circus["price"]), (2, 80))

    def test_filters(self):
        self.assertEqual([e["title"] for e in find("concert à Rabat en janvier")["events"]], ["Tribute"])
        self.assertEqual([e["title"] for e in find("événements ce soir")["events"]], ["Gnaoua à Marrakech"])
        self.assertEqual([e["title"] for e in find("spectacle pour enfants")["events"]], ["Cirque"])

    def test_nothing_then_later(self):
        r = find("concert à Rabat demain")
        self.assertEqual(r["events"], [])
        self.assertEqual([e["title"] for e in r["later"]], ["Tribute"])

    def test_periods(self):
        d = date(2026, 12, 27)
        cases = {"ce week-end": (d, d), "next weekend": (date(2027, 1, 2), date(2027, 1, 3)),
                 "aujourd’hui": (d, d), "le mois prochain": (date(2027, 1, 1), date(2027, 1, 31)),
                 "en décembre": (d, date(2026, 12, 31)), "le 2 janvier": (date(2027, 1, 2),) * 2,
                 "events on January 2": (date(2027, 1, 2),) * 2, "en février": (date(2027, 2, 1), date(2027, 2, 28)),
                 "may I see events": (d, None), "Samedi": (d, None)}
        for q, expected in cases.items():
            self.assertEqual(E.find_period(q, d)[:2], expected, q)
        self.assertEqual(E.find_period("ce week-end", date(2026, 12, 23))[:2], (date(2026, 12, 26), date(2026, 12, 27)))

    def test_fallback_when_site_down(self):
        old, E.scrape = E.scrape, lambda: ([], list(E.CATEGORIES))
        E._cache.update(until=0.0, data=None)
        try:
            data = E.load()
            self.assertFalse(data["live"])
            self.assertTrue(data["events"])
        finally:
            E.scrape = old
            E._cache.update(until=0.0, data=None)


class Router(unittest.TestCase):
    def test_routes(self):
        cases = {"is there an event happening": "events", "Quels concerts à Fès ?": "events",
                 "Que faire ce soir à Rabat ?": "events", "Que faire aujourd’hui ?": "events",
                 "Comment dire « où est la pharmacie » en Darija ?": "translate",
                 "How do I say I am sick in Darija?": "translate",
                 "On m'a volé mon téléphone, que faire ?": "sos", "I lost my passport": "sos",
                 "J'ai été volée": "sos", "Au voleur !": "sos", "Je suis perdue": "sos", "Où est l'hôpital ?": "sos",
                 "Une activité bénévole à Fès": "general", "Comment prendre un petit taxi à Marrakech ?": "info",
                 "Planifie-moi 3 jours à Marrakech avec un concert": "planner",
                 "Quel temps fait-il à Chefchaouen ?": "weather"}
        for q, expected in cases.items():
            self.assertEqual(keyword_route(q), expected, q)


class FakeModels:
    llm_model = vision_model = stt_model = "faux"

    def chat(self, messages, max_tokens=0):
        return "Voici le Cirque, 80 MAD."


class Agent(unittest.TestCase):
    def test_events_module(self):
        old, E.load = E.load, lambda: DATA
        try:
            out = build_agent(FakeModels(), KnowledgeBase(), PhraseBook()).invoke({"question": "événements à Marrakech"})
        finally:
            E.load = old
        self.assertEqual(out["module"], "events")
        self.assertNotIn("80 MAD", out["payload"]["intro"])  # un prix écrit par le LLM est retiré


if __name__ == "__main__":
    unittest.main()
