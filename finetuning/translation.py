"""Fine-tuning LoRA d'un LLM pour traduire Darija <-> anglais / français.

  python translation.py prepare
  python translation.py eval  --stage avant
  python translation.py train
  python translation.py eval  --stage apres

Données :
- DODa (48 000 phrases Darija-anglais, en lettres arabes et en arabizi), licence CC BY-NC 4.0 ;
- DarijaBench/doda (1 000 phrases traduites en français).
"""
import argparse
import csv
import json
import random
from pathlib import Path

from common import DATA, fetch, hf_parquet, normalize, save_result, setup_mlflow

DODA = "https://raw.githubusercontent.com/darija-open-dataset/dataset/main/sentences/sentences.csv"
NAMES = {"ary": "Moroccan Darija (Arabic script)", "arz": "Moroccan Darija (Latin script, arabizi)",
         "en": "English", "fr": "French"}
SYSTEM = "You are a Moroccan Darija translator. Reply with the translation only."


def messages(text: str, src: str, tgt: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Translate from {NAMES[src]} to {NAMES[tgt]}:\n{text}"}]


def write(name: str, rows: list[dict]):
    DATA.mkdir(exist_ok=True)
    (DATA / name).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print(f"{name} : {len(rows)}")


def read(name: str) -> list[dict]:
    return [json.loads(x) for x in (DATA / name).read_text(encoding="utf-8").splitlines()]


def prepare(args):
    import pyarrow.parquet as pq

    rng = random.Random(42)
    # --- français : DarijaBench
    french = {}
    for path in hf_parquet("MBZUAI-Paris/DarijaBench", "doda"):
        for r in pq.read_table(path).to_pylist():
            if r["direction"] == "fr_dr":
                user, answer = (m["content"] for m in r["messages"][:2])
                fr, ary = user.split("\n", 1)[1].strip(), answer.strip()
                if fr and ary:
                    french[normalize(ary)] = {"ary": ary, "fr": fr}
    french = list(french.values())
    rng.shuffle(french)
    fr_test, fr_train = french[:args.test_size], french[args.test_size:]

    # --- anglais : DODa
    seen, english = set(), []
    with open(fetch(DODA, DATA / "doda_sentences.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            row = {"arz": (r["darija"] or "").strip(), "en": (r["eng"] or "").strip(), "ary": (r["darija_ar"] or "").strip()}
            key = normalize(row["ary"])
            if all(row.values()) and key and key not in seen and len(row["ary"]) < 300 and len(row["en"]) < 300:
                seen.add(key)
                english.append(row)
    rng.shuffle(english)
    en_test, en_train = english[:args.test_size], english[args.test_size:]

    # --- aucune phrase de test ne doit apparaître dans l'entraînement, ni en Darija ni dans l'autre langue
    held_darija = {normalize(r["ary"]) for r in fr_test + en_test}
    held_en, held_fr = {normalize(r["en"]) for r in en_test}, {normalize(r["fr"]) for r in fr_test}
    en_train = [r for r in en_train if normalize(r["ary"]) not in held_darija and normalize(r["en"]) not in held_en]
    fr_train = [r for r in fr_train if normalize(r["ary"]) not in held_darija and normalize(r["fr"]) not in held_fr]

    def pairs(rows, directions):
        return [{"src": s, "tgt": t, "text": r[s], "ref": r[t]} for r in rows for s, t in directions]

    write("mt_test.jsonl", pairs(en_test, [("ary", "en"), ("en", "ary")]) + pairs(fr_test, [("ary", "fr"), ("fr", "ary")]))
    # une seule direction par phrase anglaise ; toutes les phrases françaises, moins nombreuses, dans les deux sens
    directions = [("en", "ary"), ("ary", "en"), ("en", "arz"), ("arz", "en")]
    train = [p for r in en_train for p in pairs([r], [rng.choice(directions)])][:args.train_size]
    train += pairs(fr_train, [("ary", "fr"), ("fr", "ary")]) * 2
    rng.shuffle(train)
    write("mt_train.jsonl", train)


def load_model(name: str, adapter: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    gpu = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16 if gpu else torch.float32)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return model.to("cuda" if gpu else "cpu"), tok


def evaluate(args):
    import sacrebleu
    import torch

    out = Path(args.out)
    adapter = str(out / "lora-darija") if args.stage == "apres" else None
    model, tok = load_model(args.model, adapter)
    model.eval()
    tok.padding_side = "left"
    rows = read("mt_test.jsonl")
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    for start in range(0, len(order), args.batch):
        ids = order[start:start + args.batch]
        prompts = [tok.apply_chat_template(messages(rows[i]["text"], rows[i]["src"], rows[i]["tgt"]),
                                           tokenize=False, add_generation_prompt=True) for i in ids]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        for i, text in zip(ids, tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            rows[i]["hyp"] = " ".join(text.split())
        print(f"\r{min(start + args.batch, len(order))}/{len(order)}", end="", flush=True)
    print()
    scores = {}
    for src, tgt in dict.fromkeys((r["src"], r["tgt"]) for r in rows):
        part = [r for r in rows if (r["src"], r["tgt"]) == (src, tgt)]
        hyp, ref = [r["hyp"] for r in part], [[r["ref"] for r in part]]
        scores[f"{src}-{tgt}"] = {"chrF": round(sacrebleu.corpus_chrf(hyp, ref).score, 1),
                                  "BLEU": round(sacrebleu.corpus_bleu(hyp, ref).score, 1), "n": len(part)}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"traductions_{args.stage}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    save_result(out, "traduction", args.stage, args.model, scores)
    print(json.dumps(scores, indent=1))


def train(args):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, tok = load_model(args.model)
    tok.padding_side = "right"

    def encode(r):
        prompt = tok.apply_chat_template(messages(r["text"], r["src"], r["tgt"]), tokenize=False, add_generation_prompt=True)
        p = tok(prompt, add_special_tokens=False)["input_ids"]
        a = tok(r["ref"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        # -100 : le modèle n'est corrigé que sur la traduction, pas sur la question
        return {"input_ids": p + a, "attention_mask": [1] * len(p + a), "labels": [-100] * len(p) + a}

    data = [e for e in map(encode, read("mt_train.jsonl")) if len(e["input_ids"]) <= 512]
    valid, data = data[:200], data[200:]
    print(f"{len(data)} exemples d'entraînement, {len(valid)} de validation")

    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules="all-linear"))
    model.print_trainable_parameters()
    try:
        setup_mlflow(out, "traduction")
        report_to = ["mlflow"]
    except ImportError:
        report_to = []
    ckpt = out / "checkpoints-traduction"
    # 4 exemples à la fois, corrigés tous les 32 : au-delà, la mémoire du T4 (15 Go) déborde
    trainer = Trainer(
        model=model, train_dataset=data, eval_dataset=valid,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, pad_to_multiple_of=8),
        args=TrainingArguments(
            output_dir=str(ckpt), num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=2e-4,
            per_device_train_batch_size=4, per_device_eval_batch_size=4,
            gradient_accumulation_steps=8, warmup_steps=min(50, max(1, args.max_steps // 10)) if args.max_steps > 0 else 50,
            lr_scheduler_type="cosine",
            fp16=torch.cuda.is_available(), logging_steps=25, eval_strategy="steps", eval_steps=250,
            save_steps=250, save_total_limit=1, report_to=report_to, run_name="lora-darija", seed=42))
    # si Colab s'est arrêté, on repart de la dernière sauvegarde
    trainer.train(resume_from_checkpoint=get_last_checkpoint(str(ckpt)) if ckpt.exists() else None)
    model.save_pretrained(str(out / "lora-darija"))
    tok.save_pretrained(str(out / "lora-darija"))
    print("Modèle enregistré :", out / "lora-darija")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["prepare", "train", "eval"])
    ap.add_argument("--stage", choices=["avant", "apres"], default="avant")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", default="ft_out")
    ap.add_argument("--test-size", type=int, default=200, help="phrases de test par langue")
    ap.add_argument("--train-size", type=int, default=30000)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    {"prepare": prepare, "train": train, "eval": evaluate}[a.action](a)
