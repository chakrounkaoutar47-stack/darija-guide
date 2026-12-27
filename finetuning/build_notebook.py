"""Fabrique fine_tuning_colab.ipynb à partir des scripts (à relancer si on les modifie) :  py finetuning/build_notebook.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip()})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip()})


md("""
# Darija Guide : fine-tuning (semaine 2)

Ce notebook entraîne deux modèles et compare leurs scores **avant / après** :
1. **Traduction** : Qwen2.5-1.5B + LoRA (Darija ↔ anglais / français)
2. **Voix → texte** : Whisper-small

**Avant de commencer :** menu *Exécution → Modifier le type d'exécution → GPU T4*, puis exécuter les cellules dans l'ordre.
Tout est enregistré dans Google Drive (`darija-guide-ft`). Si Colab s'arrête pendant un entraînement, relancer
les cellules 1 à 4, puis la cellule d'entraînement : elle reprend à la dernière sauvegarde.
""")
md("## 1. Vérifier le GPU")
code("import torch\nassert torch.cuda.is_available(), 'Pas de GPU : Exécution > Modifier le type d\\'exécution > GPU T4'\nprint(torch.cuda.get_device_name(0))")
md("## 2. Connecter Google Drive")
code("from google.colab import drive\ndrive.mount('/content/drive')\nimport os\nOUT = '/content/drive/MyDrive/darija-guide-ft'\nos.makedirs(OUT, exist_ok=True)")
md("## 3. Installer les bibliothèques")
code("%pip install -q -U transformers peft accelerate sacrebleu jiwer mlflow soundfile scipy pyarrow")
md("## 4. Créer les scripts\nCes trois cellules écrivent les fichiers du dossier `finetuning/` du projet.")
for name in ["common.py", "translation.py", "whisper.py"]:
    code(f"%%writefile {name}\n" + (HERE / name).read_text(encoding="utf-8"))
md("# Partie A : traduction\n## 5. Préparer les phrases (DODa + DarijaBench)")
code("!python translation.py prepare")
md("## 6. Score AVANT")
code('!python translation.py eval --stage avant --out "$OUT"')
md("## 7. Entraîner\nC'est l'étape longue : la barre affiche le temps restant. Pour un essai rapide, ajouter `--train-size 5000`.")
code('!python translation.py train --out "$OUT"')
md("## 8. Score APRÈS")
code('!python translation.py eval --stage apres --out "$OUT"')
md("## 9. Comparer quelques traductions")
code("""
import json, pandas as pd
def lire(stage):
    return [json.loads(l) for l in open(f'{OUT}/traductions_{stage}.jsonl', encoding='utf-8')]
pd.set_option('display.max_colwidth', None)
pd.DataFrame([{'phrase': a['text'], 'attendu': a['ref'], 'avant': a['hyp'], 'après': b['hyp']}
              for a, b in zip(lire('avant'), lire('apres'))]).sample(12, random_state=1)
""")
md("# Partie B : Whisper\n## 10. Score AVANT")
code('!python whisper.py eval --stage avant --out "$OUT"')
md("## 11. Entraîner\nTélécharge environ 1,2 Go d'audio. Pour un essai rapide, ajouter `--train-size 1500 --epochs 1`.")
code('!python whisper.py train --out "$OUT"')
md("## 12. Score APRÈS")
code('!python whisper.py eval --stage apres --out "$OUT"')
md("# Résultat : le tableau avant / après\nIl est aussi enregistré dans Drive : `avant_apres.md`. L'historique MLflow est dans `mlflow.db`.")
code("""
from pathlib import Path
from IPython.display import Markdown
from common import report
Markdown(report(Path(OUT)))
""")

nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 0,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}}
(HERE / "fine_tuning_colab.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("fine_tuning_colab.ipynb :", len(cells), "cellules")
