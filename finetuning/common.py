"""Outils partagés par les deux entraînements : téléchargement, normalisation, tableau de résultats."""
import json
import re
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

DATA = Path("ft_data")


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        print("Téléchargement :", dest.name)
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
    return dest


def hf_parquet(dataset: str, split: str, max_files: int | None = None) -> list[Path]:
    query = urllib.parse.urlencode({"dataset": dataset})
    with urllib.request.urlopen(f"https://datasets-server.huggingface.co/parquet?{query}", timeout=60) as r:
        files = [f for f in json.load(r)["parquet_files"] if f["split"] == split]
    if not files:
        raise RuntimeError(f"Aucun fichier pour {dataset}/{split}")
    folder = DATA / dataset.replace("/", "__") / split
    return [fetch(f["url"], folder / f"{i:04d}.parquet") for i, f in enumerate(files[:max_files])]


_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي",
                          "ڭ": "ك", "گ": "ك", "ݣ": "ك", "ڤ": "ف", "پ": "ب"})


def normalize(text: str) -> str:
    """La Darija n'a pas d'orthographe officielle : on ignore voyelles brèves, ponctuation et variantes de lettres."""
    text = unicodedata.normalize("NFKC", text or "").translate(_LETTERS).lower()
    text = "".join(c for c in text if not unicodedata.combining(c) and c != "ـ")
    return " ".join(re.sub(r"[^\w\s]|_", " ", text).split())


def save_result(out: Path, task: str, stage: str, model: str, scores: dict):
    """Ajoute (ou remplace) la ligne « avant » / « après », et l'enregistre dans MLflow."""
    path = out / "results.json"
    rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    rows = [r for r in rows if (r["task"], r["stage"]) != (task, stage)]
    rows.append({"task": task, "stage": stage, "model": model, "scores": scores})
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        import mlflow
    except ImportError:
        return
    setup_mlflow(out, task)
    with mlflow.start_run(run_name=f"eval-{stage}"):
        mlflow.log_param("model", model)
        for test, values in scores.items():
            mlflow.log_metrics({f"{test}.{k}": v for k, v in values.items() if k != "n"})


def setup_mlflow(out: Path, task: str):
    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{(out / 'mlflow.db').resolve().as_posix()}")
    mlflow.set_experiment(task)


def report(out: Path) -> str:
    """Tableau Markdown avant / après, à coller dans le rapport."""
    rows = json.loads((out / "results.json").read_text(encoding="utf-8"))
    lines = ["| Modèle | Test | Mesure | Avant | Après | Écart |", "|---|---|---|---|---|---|"]
    for task in dict.fromkeys(r["task"] for r in rows):
        stage = {r["stage"]: r["scores"] for r in rows if r["task"] == task}
        before, after = stage.get("avant", {}), stage.get("apres", {})
        for test in dict.fromkeys([*before, *after]):
            for metric in [k for k in (before.get(test) or after.get(test)) if k != "n"]:
                b, a = before.get(test, {}).get(metric), after.get(test, {}).get(metric)
                diff = f"{a - b:+.1f}" if None not in (a, b) else "—"
                lines.append(f"| {task} | {test} | {metric} | {'—' if b is None else b} | {'—' if a is None else a} | {diff} |")
    table = "\n".join(lines) + "\n\nchrF et BLEU : plus haut = mieux. WER et CER : plus bas = mieux.\n"
    (out / "avant_apres.md").write_text(table, encoding="utf-8")
    return table
