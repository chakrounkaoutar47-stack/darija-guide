# Fine-tuning (semaine 2)

| Modèle | Entraînement | Tests | Mesure |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct + LoRA | DODa (Darija ↔ anglais, 30 000 exemples) + DarijaBench (français, environ 800 phrases) | 200 phrases par langue, dans les deux sens | chrF, BLEU |
| whisper-small | DVoice v2 (6 827 extraits) | DVoice test, DarijaCS Probe et Prism (Darija mélangée) | WER, CER |

**Lancer :** ouvrir `fine_tuning_colab.ipynb` dans Google Colab, choisir le GPU T4, exécuter les cellules dans l'ordre.
Le notebook contient tout le code. Les modèles et le tableau `avant_apres.md` arrivent dans Google Drive, dossier `darija-guide-ft`.

- Les phrases de test sont retirées de l'entraînement, et les mêmes servent avant et après.
- Le français a peu d'exemples d'entraînement : il faut s'attendre à un gain plus faible que pour l'anglais.
- Les scores comparent le petit modèle avec lui-même. Ils ne disent pas s'il dépasse le grand modèle
  utilisé dans l'application (Llama 70B via Groq).
- Les scripts se modifient ici, puis `py finetuning/build_notebook.py` régénère le notebook.

Données : DODa (CC BY-NC 4.0, usage non commercial), DVoice v2 et DarijaCS (CC BY 4.0).
