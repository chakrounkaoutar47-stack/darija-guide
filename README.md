# 🇲🇦 Darija Guide — démo Streamlit

Flow : **question (texte / voix / photo) → agent LangGraph → bon module → réponse mise en forme**

## Lancer
```
py -m pip install -r requirements.txt
py -m streamlit run app.py
```
Dans la barre latérale : choisir **Groq (gratuit)** et coller une clé de https://console.groq.com/keys
(ou la mettre dans `.streamlit/secrets.toml` : `GROQ_API_KEY = "gsk_..."`).

## Modules
| Module | Ce que fait la démo | Version finale prévue |
|---|---|---|
| 🗣️ Traduction | Le LLM **choisit** des phrases dans un lexique Darija vérifié (`data/darija_phrases.json`). S'il doit inventer, la réponse est marquée « à vérifier ». | LLM fine-tuné LoRA sur un corpus Darija |
| 📷 Caméra | Vision (Llama-4 / Qwen-VL) : lit et traduit menus, panneaux, reconnaît des monuments | Qwen-VL |
| 📚 Infos pratiques | RAG sur une base sourcée (`data/knowledge.json`), sources affichées | LlamaIndex + Qdrant |
| 🌦️ Météo | Open-Meteo en temps réel | idem |
| 🗺️ Itinéraire | Lieux vérifiés + météo réelle + LLM + **budget estimé** (calculé par le code à partir de `data/prices.json`) | + transport, événements |
| 🚨 SOS | Numéros d'urgence vérifiés (19, 15, 177) + phrases d'urgence | + géolocalisation |
| 🎙️ Voix | Whisper large-v3 | Whisper fine-tuné Darija |

## Fiabilité
- **Aucun prix inventé** : les prix écrits par le LLM sont retirés automatiquement.
- **Budget** : calculé par le code à partir de prix relevés sur le web (`data/prices.json`, avec source et date pour chaque ligne). Le LLM indique seulement quels lieux sont visités.
  (Seuls les prix **écrits sur une photo** sont affichés.)
- **Sources** affichées sous chaque réponse.
- **Sorties structurées (JSON)** : le LLM renvoie des données, l'interface fait la mise en forme.

## Structure
```
app.py              interface Streamlit (chat + photo + micro), rendus par module
core/agent.py       graphe LangGraph : router → translate | vision | info | weather | planner | sos | general
core/models.py      appels aux modèles open source (Groq ou Hugging Face)
core/rag.py         base de connaissances + lexique Darija
core/tools.py       météo Open-Meteo
core/budget.py      estimation du budget (prix sourcés)
data/prices.json            prix relevés sur le web (sources + date)
data/knowledge.json         faits sourcés (lieux, transport, urgences, culture)
data/darija_phrases.json    lexique Darija (à faire valider par un natif)
```
