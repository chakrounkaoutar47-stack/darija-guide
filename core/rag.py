"""Mini-RAG : base de connaissances sourcée + lexique Darija tiré de DODa.

Version démo : recherche par mots-clés (fichiers JSON).
Version finale : LlamaIndex + Qdrant avec embeddings (même interface `search`).
"""
import json
import re
import unicodedata
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

STOPWORDS = set("""
le la les un une des de du et ou a au aux en dans pour par sur avec est sont ce cette ces je tu il on
nous vous mon ma mes moi quoi que qui quel quelle comment dire traduire traduis darija arabe
the an of to in on for and or is are what how much where my me do you say translate
""".split())


def norm(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", (text or "").lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return [w for w in re.findall(r"[a-z0-9]+", text) if len(w) > 1 and w not in STOPWORDS]


def _score(query_words: set, doc_words: set) -> int:
    # correspondance exacte, ou même début de mot (taxi/taxis, pharmacie/pharmacy)
    return sum(1 for w in query_words
               if w in doc_words or (len(w) >= 5 and any(x.startswith(w[:5]) for x in doc_words)))


class KnowledgeBase:
    def __init__(self, path: Path = DATA / "knowledge.json"):
        self.docs = json.loads(path.read_text(encoding="utf-8"))
        self._index = [set(norm(d["title"] + " " + " ".join(d["tags"]) + " " + d["text"])) for d in self.docs]

    def search(self, query: str, k: int = 3) -> list[dict]:
        q = set(norm(query))
        scored = [(_score(q, w), d) for d, w in zip(self.docs, self._index)]
        scored = [s for s in scored if s[0] > 0]
        scored.sort(key=lambda s: -s[0])
        return [d for _, d in scored[:k]]

    def get(self, doc_id: str):
        return next((d for d in self.docs if d["id"] == doc_id), None)

    def places(self, city: str) -> list[dict]:
        city = " ".join(norm(city))
        return [d for d in self.docs if d["category"] == "lieu" and d["city"] and d["city"] in city]

    def cities(self) -> list[str]:
        return sorted({d["city"] for d in self.docs if d["city"]})


class PhraseBook:
    """Lexique de phrases Darija tirées de DODa (chaque phrase garde sa ligne source). Le LLM choisit des phrases ici au lieu d'inventer sa traduction."""

    def __init__(self, path: Path = DATA / "darija_phrases.json"):
        self.phrases = json.loads(path.read_text(encoding="utf-8"))
        self.by_id = {p["id"]: p for p in self.phrases}
        self._index = [set(norm(p["fr"] + " " + p["en"] + " " + p["darija"])) for p in self.phrases]

    def get(self, pid: str):
        return self.by_id.get(pid)

    def search(self, query: str, k: int = 3) -> list[dict]:
        q = set(norm(query))
        scored = [(_score(q, w), p) for p, w in zip(self.phrases, self._index)]
        scored = [s for s in scored if s[0] > 0]
        scored.sort(key=lambda s: -s[0])
        return [p for _, p in scored[:k]]

    def topic(self, topic: str) -> list[dict]:
        return [p for p in self.phrases if p["topic"] == topic]

    def catalog(self) -> str:
        """Liste compacte donnée au LLM pour qu'il choisisse par identifiant."""
        return "\n".join(f"{p['id']} | {p['fr']} | {p['en']} | {p['darija']}" for p in self.phrases)
