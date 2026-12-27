# Résultats du fine-tuning (27/12/2026, Colab, GPU T4)

## Traduction : Qwen2.5-1.5B-Instruct + LoRA
33 136 exemples, 1 passage, environ 42 min. Test : 200 phrases par sens, absentes de l'entraînement.

| Sens | chrF avant | chrF après | BLEU avant | BLEU après |
|---|---|---|---|---|
| Darija → anglais | 21,1 | 37,2 | 2,1 | 20,9 |
| Anglais → Darija | 11,9 | 26,4 | 0,8 | 7,6 |
| Darija → français | 17,2 | 30,9 | 2,3 | 12,1 |
| Français → Darija | 12,3 | 24,6 | 0,6 | 2,5 |

Plus haut = mieux.

## Voix → texte : whisper-small
2 093 extraits DVoice, 3 passages, environ 16 min. Les extraits dont la phrase est aussi dans le test ont été écartés.

| Test | Extraits | WER avant | WER après | CER avant | CER après |
|---|---|---|---|---|---|
| DVoice | 200 | 107,5 | 88,5 | 63,8 | 47,1 |
| DarijaCS-Probe (Darija mélangée) | 109 | 109,3 | 81,7 | 71,5 | 46,5 |
| DarijaCS-Prism (Darija mélangée) | 200 | 85,1 | 85,3 | 43,6 | 44,0 |

Plus bas = mieux. Un WER peut dépasser 100 % quand le modèle ajoute des mots.

## Exemples
| Darija | Attendu | Avant | Après |
|---|---|---|---|
| راه جا | Il est venu | رجل جاع | Il est arrivé |
| واش جارنا لي قالها ليكوم | did my neighbor did *(tel quel dans DODa)* | And our neighbor said it to me. | did my neighbor say it |
| ماعندكش دليل | you don't have proof | Do you have a guide? | you don't have a guide |
| رفدو ليا الفيزا لفرنسا | they refused my visa | "Get me a visa for France." | i got visa for france |

## Conclusion
- Traduction : progrès net dans les quatre sens, mais des contresens subsistent (dernière ligne).
- Whisper : progrès sur deux tests, aucun sur Prism. Plus de 8 mots sur 10 restent faux : le modèle n'est pas utilisable tel quel.
- Ces modèles ne remplacent pas encore ceux de l'application (Llama 70B, Whisper large-v3), auxquels ils n'ont pas été comparés.
- Pistes : pour Whisper, plus d'audio varié, dont de la Darija mélangée, et un modèle plus grand ; pour la traduction, un modèle
  plus grand et des données nettoyées (DODa contient des traductions approximatives).
