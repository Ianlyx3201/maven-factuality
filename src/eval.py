"""Evaluate a saved factuality classifier and audit event-marker truncation."""

import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["CT+", "CT-", "PS+", "PS-", "Uu"]


def batches(path, batch_size):
    batch = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                batch.append(json.loads(line))
                if len(batch) == batch_size:
                    yield batch
                    batch = []
    if batch:
        yield batch


def intact(ids, start, end):
    return (ids.count(start) == 1 and ids.count(end) == 1
            and ids.index(start) + 1 < ids.index(end))


def audit_batch(raw_ids, clipped_ids, start, end, stats):
    flags = []
    for raw, clipped in zip(raw_ids, clipped_ids):
        raw_ok = intact(raw, start, end)
        clipped_ok = intact(clipped, start, end)
        stats["examples"] += 1
        stats["truncated"] += int(len(raw) > len(clipped))
        stats["invalid_original_markers"] += int(not raw_ok)
        stats["markers_lost_by_truncation"] += int(raw_ok and not clipped_ok)
        stats["markers_intact"] += int(raw_ok and clipped_ok)
        flags.append(raw_ok and clipped_ok)
    return flags


def new_stats():
    return dict.fromkeys(("examples", "truncated", "invalid_original_markers",
                          "markers_lost_by_truncation", "markers_intact"), 0)


def metrics(gold, pred):
    if not gold:
        return None
    ids = list(range(len(LABELS)))
    return {
        "n": len(gold),
        "accuracy": accuracy_score(gold, pred),
        "macro_f1": f1_score(gold, pred, labels=ids, average="macro", zero_division=0),
        "classification_report": classification_report(
            gold, pred, labels=ids, target_names=LABELS, zero_division=0, output_dict=True),
        "confusion_matrix": confusion_matrix(gold, pred, labels=ids).tolist(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", choices=["dev", "valid"], default="dev")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=192)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--audit-train", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    a = p.parse_args()
    if a.batch_size < 1 or a.max_length < 16:
        p.error("batch size must be positive and max length at least 16")

    tokenizer = AutoTokenizer.from_pretrained(a.checkpoint, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(a.checkpoint)
    if model.config.label2id != {label: i for i, label in enumerate(LABELS)}:
        raise ValueError("Unexpected checkpoint label mapping")
    if not {"<EVT>", "</EVT>"}.issubset(tokenizer.get_added_vocab()):
        raise ValueError("Checkpoint tokenizer is missing event markers")
    start, end = tokenizer.convert_tokens_to_ids(["<EVT>", "</EVT>"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not a.no_amp
    model.to(device).eval()
    print(f"Device: {device} | mixed precision: {amp} | split: {a.split}", flush=True)

    stats = new_stats()
    gold, pred, intact_gold, intact_pred = [], [], [], []
    path = Path("data/processed") / f"{a.split}.jsonl"
    with torch.inference_mode():
        for rows in batches(path, a.batch_size):
            texts = [r["text"] for r in rows]
            raw = tokenizer(texts, truncation=False, padding=False, verbose=False)["input_ids"]
            enc = tokenizer(texts, padding=True, truncation=True, max_length=a.max_length,
                            return_tensors="pt")
            clipped = [ids[mask.bool()].tolist() for ids, mask in
                       zip(enc["input_ids"], enc["attention_mask"])]
            flags = audit_batch(raw, clipped, start, end, stats)
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(**enc).logits
            ps = logits.argmax(dim=-1).cpu().tolist()
            gs = [model.config.label2id[r["label"]] for r in rows]
            gold.extend(gs)
            pred.extend(ps)
            for g, pred_id, flag in zip(gs, ps, flags):
                if flag:
                    intact_gold.append(g)
                    intact_pred.append(pred_id)

    if not gold:
        raise ValueError("No evaluation examples")
    print(classification_report(gold, pred, labels=list(range(len(LABELS))),
                                target_names=LABELS, zero_division=0))
    overall = metrics(gold, pred)
    retained = metrics(intact_gold, intact_pred)
    print(f"Overall macro-F1: {overall['macro_f1']:.4f}")
    print(f"{a.split} truncation audit: {stats}")
    if retained:
        print(f"Intact-marker subset macro-F1: {retained['macro_f1']:.4f}")
    result = {"checkpoint": str(a.checkpoint), "split": a.split,
              "max_length": a.max_length, "mixed_precision": amp,
              "label_order": LABELS, "overall": overall,
              "intact_marker_subset": retained, "truncation_audit": stats}

    if a.audit_train:
        train_stats = new_stats()
        for rows in batches(Path("data/processed/train.jsonl"), 128):
            texts = [r["text"] for r in rows]
            raw = tokenizer(texts, truncation=False, padding=False, verbose=False)["input_ids"]
            clipped = tokenizer(texts, truncation=True, max_length=a.max_length,
                                padding=False)["input_ids"]
            audit_batch(raw, clipped, start, end, train_stats)
        result["train_truncation_audit"] = train_stats
        print(f"Train truncation audit: {train_stats}")

    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Saved evaluation to {a.output}")


if __name__ == "__main__":
    main()
