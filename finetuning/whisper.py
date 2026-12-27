"""Fine-tuning de Whisper sur la Darija.

  python whisper.py eval  --stage avant
  python whisper.py train
  python whisper.py eval  --stage apres

Entraînement : DVoice v2 (Darija). Tests, jamais vus pendant l'entraînement :
- DVoice test ;
- DarijaCS Probe et Prism (Darija mélangée au français / à l'anglais), CC BY 4.0.
"""
import argparse
import io
import json
import subprocess
import tempfile
from pathlib import Path

from common import DATA, fetch, hf_parquet, normalize, save_result, setup_mlflow

DVOICE = "BrunoHays/DVOICEv2.0-Darija"
DARIJACS = "https://huggingface.co/datasets/Morocco-MITNRA-Labs/DarijaCS-asr-eval/resolve/main/data/{0}/train-00000-of-00001.parquet"
SR = 16000


def read_parquet(paths, text_col: str, limit: int | None = None) -> list[dict]:
    """On garde l'audio compressé en mémoire ; il est décodé au moment de s'en servir."""
    import pyarrow.parquet as pq
    rows = []
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["audio", text_col]):
            for r in batch.to_pylist():
                text = (r[text_col] or "").strip()
                if normalize(text) and (r["audio"] or {}).get("bytes"):
                    rows.append({"audio": r["audio"]["bytes"], "text": text})
                if limit and len(rows) >= limit:
                    return rows
    return rows


def as_wav(data: bytes) -> io.BytesIO:
    """DarijaCS-Prism est en m4a, que soundfile ne lit pas : on convertit avec ffmpeg (présent sur Colab)."""
    if data[4:8] != b"ftyp":
        return io.BytesIO(data)
    with tempfile.TemporaryDirectory() as d:
        Path(d, "a.m4a").write_bytes(data)
        subprocess.run(["ffmpeg", "-v", "error", "-i", f"{d}/a.m4a", f"{d}/a.wav"], check=True)
        return io.BytesIO(Path(d, "a.wav").read_bytes())


def decode(data: bytes):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    audio, sr = sf.read(as_wav(data), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    return audio if sr == SR else resample_poly(audio, SR, sr).astype(np.float32)


def test_sets(limit: int) -> dict[str, list[dict]]:
    sets = {"DVoice": read_parquet(hf_parquet(DVOICE, "test", 1), "words", limit)}
    for name in ["Probe", "Prism"]:
        path = fetch(DARIJACS.format(f"DarijaCS-{name}"), DATA / f"darijacs_{name}.parquet")
        sets[f"DarijaCS-{name}"] = read_parquet([path], "Text", limit)
    return sets


def load(name: str):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    model = WhisperForConditionalGeneration.from_pretrained(name, dtype=torch.float32)
    processor = WhisperProcessor.from_pretrained(name, language="arabic", task="transcribe")
    return model.to("cuda" if torch.cuda.is_available() else "cpu"), processor


def evaluate(args):
    import jiwer
    import torch

    out = Path(args.out)
    model, proc = load(str(out / "whisper-darija") if args.stage == "apres" else args.model)
    model.eval()
    if torch.cuda.is_available():
        model = model.half()
    scores, lines = {}, []
    for name, rows in test_sets(args.test_size).items():
        # Whisper lit 30 s à la fois : on écarte les extraits plus longs, les mêmes avant et après
        clips = [(a, r["text"]) for r in rows if len(a := decode(r["audio"])) <= 30 * SR]
        hyps = []
        for i in range(0, len(clips), args.batch):
            feats = proc.feature_extractor([a for a, _ in clips[i:i + args.batch]], sampling_rate=SR,
                                           return_tensors="pt", return_attention_mask=True)
            with torch.no_grad():
                ids = model.generate(feats.input_features.to(model.device, model.dtype),
                                     attention_mask=feats.attention_mask.to(model.device),
                                     language="arabic", task="transcribe", max_new_tokens=args.max_new_tokens)
            hyps += proc.batch_decode(ids, skip_special_tokens=True)
            print(f"\r{name} {len(hyps)}/{len(clips)}", end="", flush=True)
        print()
        ref, hyp = [normalize(t) for _, t in clips], [normalize(h) for h in hyps]
        scores[name] = {"WER": round(100 * jiwer.wer(ref, hyp), 1), "CER": round(100 * jiwer.cer(ref, hyp), 1), "n": len(clips)}
        lines += [json.dumps({"test": name, "ref": t, "hyp": h.strip()}, ensure_ascii=False) for (_, t), h in zip(clips, hyps)]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"transcriptions_{args.stage}.jsonl").write_text("\n".join(lines), encoding="utf-8")
    save_result(out, "whisper", args.stage, args.model, scores)
    print(json.dumps(scores, indent=1))


def train(args):
    import torch
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments
    from transformers.trainer_utils import get_last_checkpoint

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, proc = load(args.model)
    model.generation_config.language, model.generation_config.task = "arabic", "transcribe"
    model.config.use_cache = False
    tok = proc.tokenizer

    # aucune phrase de test ne doit apparaître dans l'entraînement
    held = {normalize(r["text"]) for r in read_parquet(hf_parquet(DVOICE, "test"), "words")}
    rows = [r for r in read_parquet(hf_parquet(DVOICE, args.split, args.train_files), "words", args.train_size or None)
            if normalize(r["text"]) not in held]
    print(f"{len(rows)} extraits d'entraînement")

    def collate(batch):
        feats = proc.feature_extractor([decode(r["audio"])[:30 * SR] for r in batch], sampling_rate=SR, return_tensors="pt")
        labels = tok([r["text"] for r in batch], return_tensors="pt", padding=True, truncation=True, max_length=440)
        ids = labels.input_ids.masked_fill(labels.attention_mask.ne(1), -100)
        if (ids[:, 0] == model.config.decoder_start_token_id).all():
            ids = ids[:, 1:]  # le modèle ajoute lui-même le premier jeton
        return {"input_features": feats.input_features, "labels": ids}

    try:
        setup_mlflow(out, "whisper")
        report_to = ["mlflow"]
    except ImportError:
        report_to = []
    ckpt = out / "checkpoints-whisper"
    trainer = Seq2SeqTrainer(
        model=model, train_dataset=rows, data_collator=collate,
        args=Seq2SeqTrainingArguments(
            output_dir=str(ckpt), num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=1e-5,
            per_device_train_batch_size=args.batch, gradient_accumulation_steps=2,
            warmup_steps=1 if 0 < args.max_steps < 50 else 50, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False}, fp16=torch.cuda.is_available(),
            logging_steps=25, save_steps=200, save_total_limit=1, remove_unused_columns=False,
            dataloader_num_workers=args.workers, report_to=report_to, run_name="whisper-darija", seed=42))
    trainer.train(resume_from_checkpoint=get_last_checkpoint(str(ckpt)) if ckpt.exists() else None)
    model.config.use_cache = True
    model.save_pretrained(str(out / "whisper-darija"))
    proc.save_pretrained(str(out / "whisper-darija"))
    print("Modèle enregistré :", out / "whisper-darija")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["train", "eval"])
    ap.add_argument("--stage", choices=["avant", "apres"], default="avant")
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--out", default="ft_out")
    ap.add_argument("--split", default="train")
    ap.add_argument("--train-files", type=int, default=None)
    ap.add_argument("--train-size", type=int, default=0, help="0 = tout")
    ap.add_argument("--test-size", type=int, default=200)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    {"train": train, "eval": evaluate}[a.action](a)
