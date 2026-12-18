"""Run the approved C+04 experiment and paired context analyses."""

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean


DATA = Path("outputs/cplus04_v1/reviewed_contrasts.csv")
DRAFT_PROTOCOL = Path("outputs/cplus04_v1/protocol.md")
C3_DATA = Path("outputs/extension_c_contrasts_final_v2.csv")
C3_RESULTS = Path("outputs/extension_c_v2/predictions.csv")
VALID = Path("data/processed/valid.jsonl")
CHECKPOINT = Path("models/roberta-full-v1")
OUTPUT = Path("outputs/cplus04_results_v1")
DATA_HASH = "d38171e2a963d4fa41a19de7efc9b5952064765d0bbe7e7141b0f5121c0fbd3b"
HASHES = {
    DATA: DATA_HASH,
    DRAFT_PROTOCOL: "7ef4e127ab4ba76d5311bb853205f1bdce995ec9f6001ebdbbc8eb69b01b6d0a",
    C3_DATA: "f89f6a94aa5603d961e8fb38df86762710b2f7126aa7822a777752a1863d4ba9",
    VALID: "2458c99c8c8b0ee75551b4084d2ca420b16507dd2a917fb8589a400c733587b5",
    CHECKPOINT / "config.json": "e26034ccd7cb18ac42a9985f555c71cc2250e3a6f9a20cb4ad1c5df1bf3c824d",
}
LABELS = ("CT+", "CT-", "PS+", "PS-", "Uu")
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
PROBS = dict(zip(LABELS, ("p_ct_plus", "p_ct_minus", "p_ps_plus", "p_ps_minus", "p_uu")))
CONDITIONS = {
    "BARE_POS": "CT+", "BARE_NEG": "CT-", "MANAGED": "CT+", "FAILED": "CT-",
    "SUCCEEDED": "CT+", "TRIED": "",
}
REFERENCES = {"MANAGED", "FAILED"}
EXCLUDED = {"C16", "C18", "C23", "C24"}
EFFECTS = ("D_CTplus", "D_PSplus")
BASELINES = (
    "bare_positive_minus_bare_negative_ctplus", "bare_positive_minus_managed_ctplus",
    "bare_positive_minus_succeeded_ctplus", "bare_negative_minus_failed_ctminus",
)
BATCH_SIZE = 16
MAX_LENGTH = 192
DRAWS = 10_000
SEED = 42
REFERENCE_TOLERANCE = 1e-4
COMMAND = r".\.venv\Scripts\python.exe -B src/cplus04_eval.py"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def row_key(row):
    return row["group_id"], row["condition"]


def validate_text(text):
    tokens = text.split()
    require(tokens.count("<EVT>") == tokens.count("</EVT>") == 1, f"Bad markers: {text}")
    start, end = tokens.index("<EVT>"), tokens.index("</EVT>")
    require(start + 1 < end and any(word.isalpha() for word in tokens[start + 1:end]),
            f"Missing alphabetic target: {text}")


def validate_inputs():
    for path, expected in HASHES.items():
        require(sha(path) == expected, f"Frozen input hash mismatch: {path}")
    rows = read_csv(DATA)
    require(len(rows) == len({row_key(row) for row in rows}) == 84, "Invalid dataset size or keys")
    require(len({row["text"] for row in rows}) == 84, "Duplicate stimulus texts")
    sources = {}
    for row in rows:
        group, condition = row_key(row)
        require(row["expected_label"] == CONDITIONS[condition], f"Bad label: {group}/{condition}")
        origin = "reference" if condition in REFERENCES else "new"
        require(row["origin"] == origin, f"Bad origin: {group}/{condition}")
        ids = row["document_id"], row["mention_id"], row["source_sentence"]
        require(all(ids) and sources.setdefault(group, ids) == ids, f"Inconsistent source: {group}")
        validate_text(row["text"])
    require(len(sources) == len({ids[0] for ids in sources.values()}) == 14
            and EXCLUDED <= sources.keys(), "Invalid document or subset structure")
    for group in sources:
        require({r["condition"] for r in rows if r["group_id"] == group} == CONDITIONS.keys(),
                f"Incomplete group {group}")
    wanted = {(doc, mention): text for doc, mention, text in sources.values()}
    matched = set()
    with VALID.open(encoding="utf-8") as file:
        for line in file:
            source = json.loads(line)
            key = source["document_id"], source["mention_id"]
            if key in wanted:
                require(key not in matched and source["label"] == "CT+"
                        and source["text"] == wanted[key], f"Source mismatch: {key}")
                validate_text(source["text"])
                start, end = source["trigger_start"], source["trigger_end"]
                tokens = source["tokens"]
                rebuilt = tokens[:start] + ["<EVT>"] + tokens[start:end] + ["</EVT>"] + tokens[end:]
                require(0 <= start < end <= len(tokens) and " ".join(rebuilt) == source["text"],
                        f"Source offset mismatch: {key}")
                matched.add(key)
    require(matched == wanted.keys(), "Missing processed valid source rows")
    references = [r for r in read_csv(C3_DATA) if r["condition"] in REFERENCES]
    require(len(references) == len({row_key(r) for r in references}) == 28, "Bad frozen C3 keys")
    by_key = {row_key(r): r for r in references}
    for row in rows:
        if row["condition"] in REFERENCES:
            old = by_key[row_key(row)]
            fields = ("text", "document_id", "mention_id", "source_sentence", "expected_label")
            require(all(old[k] == row[k] for k in fields), f"Changed C3 reference: {row_key(row)}")
    return rows


def validate_mapping(config):
    require(config.num_labels == len(LABELS) and config.label2id == LABEL2ID
            and config.id2label == dict(enumerate(LABELS)), "Unexpected saved label mapping")


def token_lengths(tokenizer, rows):
    markers = ("<EVT>", "</EVT>")
    marker_ids = [tokenizer.convert_tokens_to_ids(marker) for marker in markers]
    require(len(set(marker_ids)) == 2 and all(m in tokenizer.additional_special_tokens for m in markers)
            and all(i != tokenizer.unk_token_id for i in marker_ids), "Unexpected tokenizer markers")
    encoded = tokenizer([r["text"] for r in rows], truncation=False, padding=False)["input_ids"]
    lengths = []
    for row, ids in zip(rows, encoded, strict=True):
        first, last = marker_ids
        require(len(ids) <= MAX_LENGTH and ids.count(first) == ids.count(last) == 1
                and ids.index(first) + 1 < ids.index(last), f"Bad tokenized input: {row_key(row)}")
        lengths.append(len(ids))
    return lengths


def check_vector(vector):
    require(len(vector) == 5 and all(math.isfinite(p) and 0 <= p <= 1 for p in vector)
            and math.isclose(sum(vector), 1, abs_tol=1e-6), "Invalid five-class softmax")


def score_rows(rows, vectors, lengths):
    scored = []
    for row, vector, length in zip(rows, vectors, lengths, strict=True):
        check_vector(vector)
        pred = LABELS[max(range(5), key=vector.__getitem__)]
        result = dict(row, token_length=length, predicted_label=pred)
        result.update(zip(PROBS.values(), vector, strict=True))
        result["correct"] = int(pred == row["expected_label"]) if row["expected_label"] else ""
        scored.append(result)
    return scored


def context_metrics(rows):
    by_group = {}
    for row in rows:
        group, condition = row_key(row)
        by_group.setdefault(group, {})[condition] = row
    contexts = []
    for group, conditions in by_group.items():
        bare_pos, bare_neg, managed, failed, succeeded = (conditions[k] for k in CONDITIONS if k != "TRIED")
        result = {
            "group_id": group,
            "document_id": managed["document_id"],
            "mention_id": managed["mention_id"],
            "strict_subset": group not in EXCLUDED,
            "D_CTplus": succeeded["p_ct_plus"] - managed["p_ct_plus"],
            "D_PSplus": managed["p_ps_plus"] - succeeded["p_ps_plus"],
            "both_bare_correct": int(bare_pos["correct"] and bare_neg["correct"]),
            BASELINES[0]: bare_pos["p_ct_plus"] - bare_neg["p_ct_plus"],
            BASELINES[1]: bare_pos["p_ct_plus"] - managed["p_ct_plus"],
            BASELINES[2]: bare_pos["p_ct_plus"] - succeeded["p_ct_plus"],
            BASELINES[3]: bare_neg["p_ct_minus"] - failed["p_ct_minus"],
        }
        for condition, row in conditions.items():
            for field in ("expected_label", "predicted_label", *PROBS.values()):
                result[f"{condition}_{field}"] = row[field]
            if condition != "TRIED":
                result[f"{condition}_correct"] = row["correct"]
        contexts.append(result)
    return contexts


def percentile(sorted_values, fraction):
    rank = (len(sorted_values) - 1) * fraction
    lower = math.floor(rank)
    upper = math.ceil(rank)
    return sorted_values[lower] + (rank - lower) * (sorted_values[upper] - sorted_values[lower])


def bootstrap(contexts, draws=DRAWS, seed=SEED):
    rng = random.Random(seed)
    n = len(contexts)
    samples = {key: [] for key in EFFECTS}
    values = {key: [row[key] for row in contexts] for key in EFFECTS}
    for _ in range(draws):
        indices = [rng.randrange(n) for _ in range(n)]
        for key in EFFECTS:
            samples[key].append(mean(values[key][i] for i in indices))
    return {key: [percentile(sorted(values), p) for p in (0.025, 0.975)]
            for key, values in samples.items()}


def proportion(count, n):
    return {"count": count, "n": n, "rate": count / n}


def summarize(rows, contexts):
    groups = [r["group_id"] for r in contexts]
    group_set = set(groups)
    n = len(groups)
    intervals = bootstrap(contexts)
    effects = {}
    for key in EFFECTS:
        values = [r[key] for r in contexts]
        effects[key] = {
            "mean": mean(values), "ci95": intervals[key],
            "positive_direction": proportion(sum(v > 0 for v in values), n),
            "ties": sum(v == 0 for v in values),
        }
    conditions = {}
    for condition, label in CONDITIONS.items():
        subset = [r for r in rows if r["group_id"] in group_set and r["condition"] == condition]
        require(len(subset) == n, f"Incomplete analysis condition {condition}")
        counts = Counter(r["predicted_label"] for r in subset)
        conditions[condition] = {
            "n": n,
            "mean_probability": {k: mean(r[v] for r in subset) for k,v in PROBS.items()},
            "argmax_counts": {k: counts[k] for k in LABELS},
            "argmax_shares": {k: counts[k] / n for k in LABELS},
        }
        if label:
            conditions[condition]["accuracy"] = proportion(sum(r["correct"] for r in subset), n)
    baseline = {
        "BARE_POS_accuracy": conditions["BARE_POS"]["accuracy"],
        "BARE_NEG_accuracy": conditions["BARE_NEG"]["accuracy"],
        "both_correct": proportion(sum(r["both_bare_correct"] for r in contexts), n),
        "paired_means": {k: mean(r[k] for r in contexts) for k in BASELINES},
    }
    return {"n_contexts": n, "group_ids": groups, "paired_effects": effects,
            "conditions": conditions, "matched_bare_baselines": baseline}


def compare_references(scored):
    old_rows = [r for r in read_csv(C3_RESULTS) if r["condition"] in REFERENCES]
    old = {row_key(r): r for r in old_rows}
    require(len(old_rows) == len(old) == 28, "Invalid archived reference keys")
    comparisons = []
    for row in scored:
        if row["condition"] not in REFERENCES:
            continue
        prior = old[row_key(row)]
        fields = ("text", "document_id", "mention_id", "expected_label", "source_sentence")
        require(all(row[k] == prior[k] for k in fields), f"Archived identity mismatch: {row_key(row)}")
        require(int(prior["token_length"]) == row["token_length"], "Archived token length mismatch")
        vector = [float(prior[col]) for col in PROBS.values()]
        check_vector(vector)
        require(prior["predicted_label"] == LABELS[max(range(5), key=vector.__getitem__)],
                f"Archived argmax mismatch: {row_key(row)}")
        diffs = {label: abs(row[col] - float(prior[col])) for label,col in PROBS.items()}
        comparisons.append({
            "group_id": row["group_id"], "condition": row["condition"],
            "archived_argmax": prior["predicted_label"], "current_argmax": row["predicted_label"],
            "argmax_agrees": prior["predicted_label"] == row["predicted_label"],
            "max_absolute_probability_difference": max(diffs.values()), "per_label_abs_diff": diffs,
        })
    require(len(comparisons) == 28, "Incomplete reference comparison")
    maxima = {label: max(r["per_label_abs_diff"][label] for r in comparisons) for label in LABELS}
    maximum = max(maxima.values())
    agrees = sum(r["argmax_agrees"] for r in comparisons)
    return {
        "archived_predictions": C3_RESULTS.as_posix(), "sha256": sha(C3_RESULTS),
        "max_absolute_probability_difference": maximum, "max_by_label": maxima,
        "max_by_condition": {k: max(r["max_absolute_probability_difference"]
                                   for r in comparisons if r["condition"] == k)
                             for k in sorted(REFERENCES)},
        "argmax_agreement": proportion(agrees, 28), "probability_tolerance": REFERENCE_TOLERANCE,
        "material_discrepancy": maximum > REFERENCE_TOLERANCE or agrees != 28,
        "per_reference": comparisons,
    }


def self_test():
    require(percentile([0, 10], 0.025) == 0.25, "Percentile interpolation fixture failed")
    x = [{"D_CTplus": n, "D_PSplus": 2*n} for n in (0, 0.25, 0.5)]
    limits = bootstrap(x)
    require(limits["D_PSplus"] == [2*v for v in limits["D_CTplus"]], "Shared indices fixture failed")
    require(limits == bootstrap(x), "Seed fixture failed")
    vectors = [[0.1,0.8,0.1,0,0], [0.9,0.1,0,0,0], [0.2,0,0.8,0,0],
               [0,0.9,0.1,0,0], [0.7,0,0.3,0,0], [0,0,1,0,0]]
    rows = [dict(group_id="fixture", condition=c, expected_label=y, document_id="d", mention_id="m")
            for c,y in CONDITIONS.items()]
    scored = score_rows(rows, vectors, [10] * 6)
    summary = summarize(scored, context_metrics(scored))
    require(math.isclose(summary["paired_effects"]["D_CTplus"]["mean"], 0.5)
            and summary["paired_effects"]["D_PSplus"]["mean"] == 0.5, "Paired effects fixture failed")
    require(summary["matched_bare_baselines"]["both_correct"]["count"] == 0
            and summary["paired_effects"]["D_CTplus"]["positive_direction"]["n"] == 1,
            "Baseline conditioning fixture failed")
    require("accuracy" not in summary["conditions"]["TRIED"] and scored[-1]["correct"] == "",
            "TRIED accuracy fixture failed")
    tied = summarize(scored, [dict(context_metrics(scored)[0], D_CTplus=0)])
    require(tied["paired_effects"]["D_CTplus"]["ties"] == 1
            and tied["paired_effects"]["D_CTplus"]["positive_direction"]["count"] == 0,
            "Direction tie fixture failed")
    return ["percentile interpolation", "shared indices", "seed reproducibility", "paired effects",
            "no baseline conditioning", "no TRIED accuracy", "tie handling"]


def frozen_protocol():
    original = DRAFT_PROTOCOL.read_text(encoding="utf-8")
    design = original[original.index("## Design"):original.index("## Review and scoring gate")]
    design = (design.replace(" ? ", " - ").replace("(B?1) -", "(B - 1) *")
              .replace("B = 10,000", "B = 10000"))
    limits = original[original.index("## Interpretation limits"):]
    require("?" not in design and design.count("(B - 1) *") == 2, "Unrepaired protocol notation")
    return f"""# C+04 frozen protocol v1 - lexical generalization and matched baselines

Status: researcher approved Stage B frozen inference, including GPU, on 2026-12-07.
Stage A received independent structural and model-assisted linguistic review.
Human validation remains pending. The original Stage A protocol is preserved.

Dataset: `{DATA.as_posix()}`
SHA-256: `{DATA_HASH}`

The primary set comprises all 14 contexts and 84 unchanged inputs. The predefined
strict linguistic robustness subset retains 10 contexts and excludes C16
(passive agency), C18 and C23 (call-event granularity), and C24
(plural participant ambiguity). Both analysis sets are fixed before prediction.
Report both using the same single scoring pass and no baseline-success filter.

{design}## Frozen scoring and reproducibility

Use only the saved original tokenizer and epoch-2 checkpoint at `{CHECKPOINT.as_posix()}`.
Verify dataset identity, source IDs and offsets, reference texts, six conditions,
target markers, the five-label mapping, and input lengths <= 192 before scoring.
Use CUDA, batch size 16, model.eval(), inference mode, and masking.predict_probs.
All inputs share one inference configuration. Keep the original softmax scores.

Compare all 28 MANAGED and FAILED predictions with the archived C v2 predictions
using exact group/condition/source/text alignment. Report maximum absolute
probability differences overall, by label and condition, and argmax agreement.
Flag any argmax disagreement or maximum absolute probability difference above
0.0001 for investigation before scientific interpretation. This numerical
diagnostic has no effect on eligibility or analysis membership.

{limits}"""


def write_csv(name, rows):
    with (OUTPUT / name).open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    tests = self_test()
    print(f"Synthetic statistical checks passed: {len(tests)}", flush=True)
    if args.self_test:
        return
    require(not OUTPUT.exists(), f"Refusing to overwrite {OUTPUT}")
    rows = validate_inputs()
    protocol = frozen_protocol()
    import torch
    import transformers
    from masking import predict_probs
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    require(torch.cuda.is_available(), "CUDA unavailable")
    config = AutoConfig.from_pretrained(CHECKPOINT, local_files_only=True)
    validate_mapping(config)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
    lengths = token_lengths(tokenizer, rows)
    print(f"Preflight passed: {len(rows)} inputs, token lengths {min(lengths)}-{max(lengths)}", flush=True)
    OUTPUT.mkdir(exist_ok=False)
    with (OUTPUT/"protocol_frozen.md").open("x", encoding="ascii") as file:
        file.write(protocol)
    device = torch.device("cuda")
    model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, local_files_only=True)
    validate_mapping(model.config)
    model.to(device).eval()
    with torch.inference_mode():
        vectors = predict_probs([r["text"] for r in rows], tokenizer, model, device, BATCH_SIZE, MAX_LENGTH)
    scored = score_rows(rows, vectors, lengths)
    write_csv("predictions.csv", scored)
    contexts = context_metrics(scored)
    write_csv("group_metrics.csv", contexts)
    strict = [c for c in contexts if c["strict_subset"]]
    require(len(contexts) == 14 and len(strict) == 10, "Unexpected analysis sizes")
    comparison = compare_references(scored)
    full_summary = summarize(scored, contexts)
    strict_summary = summarize(scored, strict)
    summary = {
        "dataset": DATA.as_posix(), "dataset_sha256": DATA_HASH,
        "protocol_sha256": sha(OUTPUT / "protocol_frozen.md"),
        "script_sha256": sha(Path(__file__)), "input_hashes": {p.as_posix(): h for p,h in HASHES.items()},
        "checkpoint": CHECKPOINT.as_posix(), "label2id": LABEL2ID, "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "batch_size": BATCH_SIZE, "max_length": MAX_LENGTH, "token_length_range": [min(lengths),max(lengths)],
        "synthetic_checks_passed": tests, "reference_comparison": comparison,
        "bootstrap_draws": DRAWS, "bootstrap_seed": SEED, "strict_exclusions": sorted(EXCLUDED),
        "review": "model-assisted, human validation pending",
        "full_set": full_summary, "strict_subset": strict_summary,
    }
    with (OUTPUT/"summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
        file.write("\n")
    result_lines = []
    for name, result in (("Full", full_summary), ("Strict", strict_summary)):
        for effect, stats in result["paired_effects"].items():
            ci = stats["ci95"]
            direction = stats["positive_direction"]
            result_lines.append(f"- {name} {effect} {stats['mean']:.8f}, 95% CI "
                                f"[{ci[0]:.8f}, {ci[1]:.8f}], "
                                f"{direction['count']}/{direction['n']} positive.")
    max_diff = comparison["max_absolute_probability_difference"]
    agreement = comparison["argmax_agreement"]["count"]
    status = ("Material discrepancy flagged. Investigate before interpretation."
              if comparison["material_discrepancy"] else "The comparison passed the frozen numerical diagnostic.")
    with (OUTPUT/"run_notes.md").open("x", encoding="utf-8") as file:
        file.write("\n".join([
            "# C+04 frozen inference run notes", "", "```powershell",
            f"{COMMAND} --self-test", COMMAND, "```", "",
            f"Seven synthetic checks passed. Preflight verified 84 hash-locked inputs, "
            "14 source IDs and six complete conditions per document, 28 identical C3 reference "
            f"texts, the five labels, and token lengths {min(lengths)}-{max(lengths)}.",
            f"One CUDA pass on {summary['device']} used batch size 16 and max length 192.",
            "", *result_lines, "",
            f"Archived C3 comparison: {agreement}/28 argmax agreement. The maximum absolute "
            f"probability discrepancy was {max_diff:.9g}. {status}", "",
            "The strict subset was fixed before inference. Both summaries include contexts "
            "regardless of baseline accuracy. TRIED has no gold accuracy.",
            "The design reuses curated C3 contexts and mixes lexical and complement morphology "
            "changes. Review was model-assisted. Human validation remains pending.", "",
        ]))
    print(f"Saved {len(scored)} predictions and {len(contexts)} group records to {OUTPUT}", flush=True)
    print(f"Reference argmax agreement {agreement}/28; max absolute difference {max_diff:.9g}", flush=True)


if __name__ == "__main__":
    main()
