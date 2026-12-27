# 🇲🇦 Darija Guide — démo Streamlit

Flow : **question (texte / voix / photo) → agent LangGraph → bon module → réponse mise en forme**

🌐 **App en ligne : https://darija-guide.streamlit.app** (mise à jour automatique à chaque push sur `main`)

## 👥 Travailler sur le projet (équipe)

### 1. Installation (une seule fois)
1. Installer **Python 3.11+** (python.org) et **Git** (git-scm.com).
2. Accepter l'invitation GitHub reçue par e-mail (accès en écriture au dépôt).
3. Récupérer le code :
   ```
   git clone https://github.com/chakrounkaoutar47-stack/darija-guide.git
   cd darija-guide
   py -m pip install -r requirements.txt
   ```
4. Créer **sa propre clé Groq gratuite** : https://console.groq.com/keys
   puis créer le fichier `.streamlit/secrets.toml` avec :
   ```
   GROQ_API_KEY = "gsk_votre_cle"
   ```
   ⚠️ Ce fichier est ignoré par Git : **ne jamais publier de clé** dans le code.
5. Lancer l'app en local :
   ```
   py -m streamlit run app.py
   ```

### 2. Faire une modification
```
git pull                                  # récupérer le travail des autres AVANT de commencer
git checkout -b ma-modif                  # créer une branche pour sa modification
# ... modifier, tester en local avec streamlit run ...
git add -A
git commit -m "Ce que j'ai changé"
git push -u origin ma-modif               # puis ouvrir une Pull Request sur GitHub
```
Une fois la Pull Request relue et fusionnée dans `main`, **l'app en ligne se met à jour toute seule**.

### 3. Qui touche à quoi (pour éviter les conflits)
| Fichier | Contenu | Facile à modifier ? |
|---|---|---|
| `data/darija_phrases.json` | lexique Darija (faire valider par un natif) | ✅ oui, sans coder |
| `data/knowledge.json` | lieux, transport, urgences, culture (avec source) | ✅ oui, sans coder |
| `data/prices.json` | prix relevés sur le web (source + date) | ✅ oui, sans coder |
| `app.py` | interface Streamlit | 🟡 Python |
| `core/agent.py` | agent LangGraph (routeur + modules) | 🔴 cœur du projet |

## Lancer (seul)
```
py -m pip install -r requirements.txt
py -m streamlit run app.py
```
Dans la barre latérale : choisir **Groq (gratuit)** et coller une clé de https://console.groq.com/keys
(ou la mettre dans `.streamlit/secrets.toml` : `GROQ_API_KEY = "gsk_..."`).

## Modules
| Module | Ce que fait la démo | Version finale prévue |
|---|---|---|
| 🗣️ Traduction | Le LLM **choisit** des phrases dans un lexique Darija tiré de **DODa** (`data/darija_phrases.json`, chaque phrase cite sa ligne DODa). S'il doit inventer, la réponse est marquée « à vérifier ». | LLM fine-tuné LoRA sur un corpus Darija |
| 📷 Caméra | Vision (Llama-4 / Qwen-VL) : lit et traduit menus, panneaux, reconnaît des monuments | Qwen-VL |
| 📚 Infos pratiques | RAG sur une base sourcée (`data/knowledge.json`), sources affichées | LlamaIndex + Qdrant |
| 🌦️ Météo | Open-Meteo en temps réel | idem |
| 🗺️ Itinéraire | Lieux vérifiés + météo réelle + LLM + **budget estimé** (calculé par le code à partir de `data/prices.json`) | + transport, événements |
| 🎭 Événements | Concerts, festivals, spectacles lus **en direct sur Guichet.com** (scraping, au plus une fois par heure), filtrés par ville, date et genre | + autres billetteries |
| 🚨 SOS | Numéros d'urgence vérifiés (19, 15, 177) + phrases d'urgence | + géolocalisation |
| 🎙️ Voix | Whisper large-v3 | Whisper fine-tuné Darija |

## Fiabilité
- **Aucun prix inventé** : les prix écrits par le LLM sont retirés automatiquement.
- **Budget** : calculé par le code à partir de prix relevés sur le web (`data/prices.json`, avec source et date pour chaque ligne). Le LLM indique seulement quels lieux sont visités.
  (Seuls les prix **écrits sur une photo** sont affichés.)
- **Sources** affichées sous chaque réponse.
- **Sorties structurées (JSON)** : le LLM renvoie des données, l'interface fait la mise en forme.
- **Phrases Darija sourcées** : chaque phrase de `data/darija_phrases.json` a un champ `source` :
  - `doda` (46 phrases) : la phrase est dans DODa, la ligne exacte est citée ;
  - `doda_mots` (2) : construite avec des mots ou un extrait de DODa, à faire relire ;
  - `a_valider` (3) : pas trouvée dans DODa (*n9ess*, *akhir taman*, *l-7sab*), à valider par un locuteur natif.

## Crédits
Phrases Darija : **DODa – Darija Open Dataset**, https://github.com/darija-open-dataset/dataset,
licence [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (usage non commercial, avec attribution).

## Structure
```
app.py              interface Streamlit (chat + photo + micro), rendus par module
core/agent.py       graphe LangGraph : router → translate | vision | info | weather | planner | events | sos | general
core/models.py      appels aux modèles open source (Groq ou Hugging Face)
core/rag.py         base de connaissances + lexique Darija
core/tools.py       météo Open-Meteo
core/events.py      événements lus sur Guichet.com (scraping + cache + copie de secours)
core/budget.py      estimation du budget (prix sourcés)
finetuning/                 entraînement LoRA + Whisper sur Colab, scores avant / après
tests/                      py -m unittest discover tests
data/events_snapshot.json   copie de secours des événements (py -m core.events)
data/prices.json            prix relevés sur le web (sources + date)
data/knowledge.json         faits sourcés (lieux, transport, urgences, culture)
data/darija_phrases.json    lexique Darija (à faire valider par un natif)
```
