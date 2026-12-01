"""Compare original and same-side controls on the same examples.

This is a robustness check, not a replacement for the original experiment.
Run from the repository root. It uses the previously saved checkpoint.
"""

import argparse
import csv
import statistics
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from masking import marked_text, prepare_examples, predict_probs


def midpoint(indices):
    return (indices[0] + indices[-1]) / 2


def select_same_side(row):
    """Nearest non-overlapping, equal-word-length control on evidence's side."""
    words = row["tokens"]
    evidence = sorted(row["evidence_indices"])
    evidence_set = set(evidence)
    size = len(evidence)
    start, end = row["trigger_start"], row["trigger_end"]
    target_mid = (start + end - 1) / 2
    evidence_mid = midpoint(evidence)
    on_left = evidence[-1] < start
    on_right = evidence[0] >= end
    if not (on_left or on_right):
        return None

    evidence_dist = abs(evidence_mid - target_mid)
    candidates = []
    for i in range(len(words) - size + 1):
        positions = list(range(i, i + size))
        if any(j in evidence_set or start <= j < end for j in positions):
            continue
        # Whole control span must be on the same side as the evidence.
        if on_left and positions[-1] >= start:
            continue
        if on_right and positions[0] < end:
            continue
        if not all(any(ch.isalnum() for ch in words[j]) for j in positions):
            continue
        dist = abs(midpoint(positions) - target_mid)
        candidates.append((abs(dist - evidence_dist), i, positions))

    if not candidates:
        return None
    return min(candidates, key=lambda v: (v[0], v[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("models/roberta-pilot-v1"))
    parser.add_argument("--split", choices=["dev", "valid"], default="dev")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--max-gap", type=float, default=None,
                        help="Optional maximum distance mismatch in source words")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("outputs") / f"masking_{args.split}_same_side.csv"
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    rows, _ = prepare_examples(Path("data/processed") / f"{args.split}.jsonl", tokenizer,
                               args.max_length, n_controls=1, limit=0)

    selected = []
    no_same_side = too_long = over_gap = 0
    for row in rows:
        selection = select_same_side(row)
        if selection is None:
            no_same_side += 1
            continue
        gap, _, indices = selection
        if args.max_gap is not None and gap > args.max_gap:
            over_gap += 1
            continue
        words = row["tokens"]
        text = marked_text(words, row["trigger_start"], row["trigger_end"],
                           set(indices), tokenizer.mask_token)
        if len(tokenizer.encode(text, add_special_tokens=True)) > args.max_length:
            too_long += 1
            continue
        selected.append((row, gap, indices, text))

    print(f"Original eligible examples: {len(rows)}")
    print(f"Same-side eligible examples: {len(selected)}")
    print(f"Excluded (no same-side control): {no_same_side}; "
          f"distance cap: {over_gap}; too long: {too_long}")
    if not selected:
        raise ValueError("No eligible same-side controls")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(args.checkpoint)
    model.to(device).eval()
    texts = []
    for row, _, _, same_text in selected:
        # 0 original; 1 evidence-masked; 2 original opposite/nearest control;
        # 3 newly selected same-side control.
        texts.extend(row["comparison_texts"] + [same_text])
    probabilities = predict_probs(texts, tokenizer, model, device,
                                  args.batch_size, args.max_length)

    output = []
    for index, (row, gap, same_indices, _) in enumerate(selected):
        p = probabilities[4 * index:4 * index + 4]
        label = row["label"]
        label_id = model.config.label2id[label]
        p_orig, p_evid, p_old, p_same = (v[label_id] for v in p)
        original_dist = abs(midpoint(row["control_indices"][0]) -
                            (row["trigger_start"] + row["trigger_end"] - 1) / 2)
        evidence_dist = abs(midpoint(row["evidence_indices"]) -
                            (row["trigger_start"] + row["trigger_end"] - 1) / 2)
        output.append({
            "document_id": row["document_id"],
            "mention_id": row["mention_id"],
            "label": label,
            "originally_correct": int(max(range(len(p[0])), key=p[0].__getitem__) == label_id),
            "delta_evidence": p_orig - p_evid,
            "delta_control": p_orig - p_same,
            "difference": p_same - p_evid,
            "original_control_difference": p_old - p_evid,
            "same_side_distance_gap": gap,
            "original_control_distance_gap": abs(original_dist - evidence_dist),
            "same_side_words": " ".join(row["tokens"][i] for i in same_indices),
            "original_control_words": " ".join(row["tokens"][i] for i in row["control_indices"][0]),
            "evidence_words": " ".join(row["tokens"][i] for i in row["evidence_indices"]),
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)

    mean = lambda key: statistics.mean(r[key] for r in output)
    print(f"Device: {device}")
    print(f"Mean D, original controls (same examples): {mean('original_control_difference'):+.4f}")
    print(f"Mean D, same-side controls (same examples): {mean('difference'):+.4f}")
    print(f"Median same-side distance mismatch: {statistics.median(r['same_side_distance_gap'] for r in output):.2f} words")
    print(f"Mean same-side distance mismatch: {mean('same_side_distance_gap'):.2f} words")
    print(f"Same-side positive D: {sum(r['difference'] > 0 for r in output)}/{len(output)}")
    print(f"Saved: {args.output}")
    print("Interpretation: both control conditions use the exact same eligible mentions; "
          "same-side controls may be farther from the target.")


if __name__ == "__main__":
    main()
