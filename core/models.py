"""Appels aux modèles open source via une API d'inférence (aucun GPU local requis).

Deux fournisseurs au choix :
- Groq          : gratuit (clé sur console.groq.com), Llama / Qwen / Whisper open source
- Hugging Face  : Inference Providers (crédits gratuits limités chaque mois)

Plus tard : remplacer par nos propres endpoints (vLLM, Whisper fine-tuné Darija...)
sans toucher au reste de l'application.
"""
import base64
import json
import re
import time

import requests

PROVIDERS = {
    "Groq (gratuit)": {
        "secret": "GROQ_API_KEY",
        "key_help": "Clé gratuite : console.groq.com/keys",
        "llm": "llama-3.3-70b-versatile",
        "vision": "meta-llama/llama-4-scout-17b-16e-instruct",
        "stt": "whisper-large-v3",
    },
    "Hugging Face": {
        "secret": "HF_TOKEN",
        "key_help": "Token : huggingface.co/settings/tokens",
        "llm": "Qwen/Qwen2.5-72B-Instruct",
        "vision": "Qwen/Qwen2.5-VL-7B-Instruct",
        "stt": "openai/whisper-large-v3",
    },
}

GROQ_URL = "https://api.groq.com/openai/v1"

# Ordre de préférence si le modèle demandé n'existe plus chez Groq (leur catalogue change souvent)
PREFERENCES = {
    "llm": ["llama-3.3-70b", "llama-4-maverick", "gpt-oss-120b", "qwen", "kimi", "llama"],
    "vision": ["llama-4-scout", "llama-4-maverick", "vision", "-vl"],
    "stt": ["whisper-large-v3-turbo", "whisper-large-v3", "whisper"],
}
EXCLUDE = ["guard", "tts", "orpheus", "playai", "compound", "safeguard"]

_groq_cache: dict = {}


def groq_models(token: str) -> list[str]:
    """Liste des modèles réellement disponibles pour cette clé Groq."""
    if token not in _groq_cache:
        r = requests.get(f"{GROQ_URL}/models", headers={"Authorization": f"Bearer {token}"}, timeout=20)
        if not r.ok:
            raise RuntimeError(f"Groq {r.status_code} : {r.text[:300]}")
        _groq_cache[token] = sorted(m["id"] for m in r.json()["data"] if m.get("active", True))
    return _groq_cache[token]


def resolve_groq(token: str, kind: str, wanted: str) -> str:
    available = groq_models(token)
    if wanted in available:
        return wanted
    for pattern in PREFERENCES[kind]:
        for m in available:
            low = m.lower()
            if pattern in low and not any(x in low for x in EXCLUDE) and (kind == "stt") == ("whisper" in low):
                return m
    return wanted


def _clean(text: str) -> str:
    # certains modèles (Qwen3...) ajoutent leur raisonnement entre <think> ... </think>
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    # Streamlit n'affiche pas le HTML : on convertit les <br> en vrais retours à la ligne
    text = re.sub(r"\s*<br\s*/?>\s*", "  \n", text, flags=re.I)
    return text.strip()


class Models:
    def __init__(self, provider: str, token: str, llm: str, vision: str, stt: str):
        self.provider = provider
        self.token = token
        self.llm_model = llm
        self.vision_model = vision
        self.stt_model = stt
        if provider == "Hugging Face":
            from huggingface_hub import InferenceClient
            self.hf = InferenceClient(token=token)
        else:
            self.llm_model = resolve_groq(token, "llm", llm)
            self.vision_model = resolve_groq(token, "vision", vision)
            self.stt_model = resolve_groq(token, "stt", stt)

    # ---------- texte ----------
    def _complete(self, model, messages, max_tokens, temperature, json_mode=False) -> str:
        if self.provider == "Hugging Face":
            out = self.hf.chat_completion(messages=messages, model=model,
                                          max_tokens=max_tokens, temperature=temperature)
            return _clean(out.choices[0].message.content)
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if json_mode:
            # mode JSON de Groq : le serveur garantit un JSON valide
            body["response_format"] = {"type": "json_object"}
        for attempt in range(4):
            r = requests.post(
                f"{GROQ_URL}/chat/completions",
                headers={"Authorization": f"Bearer {self.token}"},
                json=body,
                timeout=90,
            )
            if r.status_code != 429:
                break
            # limite gratuite Groq (requêtes / minute) : on attend le délai indiqué puis on réessaie
            wait = re.search(r"try again in ([\d.]+)s", r.text)
            time.sleep(min(float(wait.group(1)) + 1 if wait else 8, 30))
        if not r.ok:
            raise RuntimeError(f"Groq {r.status_code} : {r.text[:300]}")
        content = r.json()["choices"][0]["message"]["content"]
        if json_mode:
            # pas de conversion <br> ici : elle casserait le JSON
            return re.sub(r"<think>.*?</think>", "", content or "", flags=re.S).strip()
        return _clean(content)

    def chat(self, messages, max_tokens=1500, temperature=0.3) -> str:
        return self._complete(self.llm_model, messages, max_tokens, temperature)

    @staticmethod
    def _parse_json(raw: str) -> dict:
        raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M)
        match = re.search(r"\{.*\}", raw, re.S)
        if not match:
            raise ValueError(f"Réponse non JSON : {raw[:200]}")
        data = json.loads(match.group(0), strict=False)  # tolère les retours à la ligne bruts du LLM

        def fix(v):  # les <br> éventuels deviennent de vrais retours à la ligne, après le parsing
            if isinstance(v, str):
                return re.sub(r"\s*<br\s*/?>\s*", "  \n", v, flags=re.I)
            if isinstance(v, list):
                return [fix(x) for x in v]
            if isinstance(v, dict):
                return {k: fix(x) for k, x in v.items()}
            return v
        return fix(data)

    def chat_json(self, messages, max_tokens=2500, temperature=0.1) -> dict:
        """Demande une réponse JSON au LLM (sortie structurée → affichage propre et contrôlé).
        Mode JSON du serveur + jusqu'à 3 essais si la réponse est mal formée."""
        last_error = None
        for attempt in range(3):
            try:
                raw = self._complete(self.llm_model, messages, max_tokens, temperature, json_mode=True)
                return self._parse_json(raw)
            except (ValueError, RuntimeError) as e:  # JSONDecodeError hérite de ValueError
                last_error = e
                if isinstance(e, RuntimeError) and "json" not in str(e).lower():
                    raise  # vraie erreur API (clé, quota…) : inutile de réessayer
        raise ValueError(f"Le modèle n'a pas renvoyé de JSON valide après 3 essais ({last_error})")

    # ---------- vision ----------
    def see(self, image_bytes: bytes, mime: str, prompt: str) -> str:
        b64 = base64.b64encode(image_bytes).decode()
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ],
        }]
        return self._complete(self.vision_model, messages, 800, 0.2)

    # ---------- speech-to-text ----------
    def transcribe(self, audio_bytes: bytes) -> str:
        if self.provider == "Hugging Face":
            return self.hf.automatic_speech_recognition(audio_bytes, model=self.stt_model).text.strip()
        r = requests.post(
            f"{GROQ_URL}/audio/transcriptions",
            headers={"Authorization": f"Bearer {self.token}"},
            files={"file": ("audio.wav", audio_bytes, "audio/wav")},
            data={"model": self.stt_model},
            timeout=90,
        )
        if not r.ok:
            raise RuntimeError(f"Groq {r.status_code} : {r.text[:300]}")
        return r.json()["text"].strip()
