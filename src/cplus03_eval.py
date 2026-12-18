"""Score the approved C+03 matrix-negation factorial and paired analyses."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import random
from pathlib import Path
from statistics import mean

from cplus04_eval import (
    BATCH_SIZE, CHECKPOINT, C3_DATA, C3_RESULTS, DRAWS, LABELS, LABEL2ID, MAX_LENGTH,
    PROBS, REFERENCE_TOLERANCE, SEED, VALID, check_vector, percentile, proportion,
    read_csv, require, row_key, score_rows, sha, token_lengths, validate_mapping, validate_text,
)


DATA = Path("outputs/cplus03_v1/reviewed_contrasts.csv")
DRAFT_PROTOCOL = Path("outputs/cplus03_v1/protocol.md")
OUTPUT = Path("outputs/cplus03_results_v1")
INPUT_HASHES = {
    DATA: "1c89ea591280630a256b0049305e7d86969c295e63ef40970dec7e339939a634",
    DRAFT_PROTOCOL: "f3d481294afb17c6d92763fe7c333e0e8b40cb445f27fa6933861c1434d93c89",
    C3_DATA: "f89f6a94aa5603d961e8fb38df86762710b2f7126aa7822a777752a1863d4ba9",
    C3_RESULTS: "0bca4d806f3d1491d90ab3c0432415867760a5bacf3b223029a653d5b17b643f",
    VALID: "2458c99c8c8b0ee75551b4084d2ca420b16507dd2a917fb8589a400c733587b5",
    CHECKPOINT / "config.json": "e26034ccd7cb18ac42a9985f555c71cc2250e3a6f9a20cb4ad1c5df1bf3c824d",
}
FULL = ("C02", "C05", "C06", "C11", "C14", "C15", "C17", "C18", "C20", "C21", "C22", "C23", "C24")
STRICT = tuple(group for group in FULL if group not in {"C18", "C23", "C24"})
CONDITIONS = {"MANAGED": "CT+", "NOT_MANAGED": "CT-", "FAILED": "CT-", "NOT_FAILED": "CT+"}
REFERENCES = {"MANAGED", "FAILED"}
IDENTITY = ("document_id", "mention_id", "source_sentence")
MAIN_EFFECTS = ("manage_effect", "fail_effect", "signed_interaction")
CERTAINTY_PAIRS = {
    "not_failed_minus_managed": ("NOT_FAILED", "MANAGED"),
    "managed_minus_not_managed": ("MANAGED", "NOT_MANAGED"),
    "not_failed_minus_failed": ("NOT_FAILED", "FAILED"),
}
CERTAINTY_LABELS = ("CT+", "PS+")
CERTAINTY_KEYS = tuple(
    f"{pair}_{PROBS[label]}" for pair in CERTAINTY_PAIRS for label in CERTAINTY_LABELS
)
COMMAND = r".\.venv\Scripts\python.exe -B src/cplus03_eval.py"


def validate_inputs():
    for path, expected in INPUT_HASHES.items():
        require(sha(path) == expected, f"Input hash mismatch: {path}")
    rows = read_csv(DATA)
    require(len(rows) == len({row_key(r) for r in rows}) == len({r["text"] for r in rows}) == 56,
            "Invalid candidate row counts or keys")
    refs = {row_key(r): r for r in read_csv(C3_DATA) if r["condition"] in REFERENCES}
    require(len(refs) == 28, "Invalid C3 reference archive")
    groups = defaultdict(dict)
    for row in rows:
        group, condition = row_key(row)
        groups[group][condition] = row
        label = "" if (group, condition) == ("C16", "NOT_FAILED") else CONDITIONS[condition]
        require(row["expected_label"] == label and row["proposed_full_set"] == str(group in FULL)
                and row["proposed_strict_set"] == str(group in STRICT), f"Invalid eligibility: {group}/{condition}")
        validate_text(row["text"])
        reference_condition = condition.removeprefix("NOT_")
        prior = refs[group, reference_condition]
        require(all(row[k] == prior[k] for k in IDENTITY), f"Source changed: {group}/{condition}")
        text = prior["text"]
        if condition not in REFERENCES:
            past, negative = ("managed", "did not manage") if condition == "NOT_MANAGED" else ("failed", "did not fail")
            require(text.count(f"{past} to ") == 1, f"Unclear matrix predicate: {group}/{condition}")
            text = text.replace(f"{past} to ", f"{negative} to ", 1)
        require(row["text"] == text, f"Unexpected variant: {group}/{condition}")
    require(set(groups) == set(FULL) | {"C16"} and all(g.keys() == CONDITIONS.keys() for g in groups.values()),
            "Incomplete or unexpected factorial groups")
    wanted = {(g["MANAGED"]["document_id"], g["MANAGED"]["mention_id"]): g["MANAGED"]["source_sentence"]
              for g in groups.values()}
    require(len(wanted) == len({k[0] for k in wanted}) == 14, "Repeated sources")
    matched = set()
    with VALID.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            key = (row["document_id"], row["mention_id"])
            if key in wanted:
                start, end, tokens = row["trigger_start"], row["trigger_end"], row["tokens"]
                reconstructed = " ".join(tokens[:start] + ["<EVT>"] + tokens[start:end]
                                         + ["</EVT>"] + tokens[end:])
                require(key not in matched and row["label"] == "CT+" and 0 <= start < end <= len(tokens)
                        and reconstructed == row["text"] == wanted[key], f"Source identity mismatch: {key}")
                validate_text(row["text"])
                matched.add(key)
    require(matched == wanted.keys(), "Missing source records")
    approved = [row for row in rows if row["group_id"] in FULL]
    require(len(approved) == 52 and sum(r["group_id"] in STRICT for r in approved) == 40,
            "Unexpected scoring membership")
    return approved


def context_metrics(rows):
    grouped = defaultdict(dict)
    for row in rows:
        group, condition = row_key(row)
        require(condition not in grouped[group], f"Duplicate scored condition: {group}/{condition}")
        grouped[group][condition] = row
    results = []
    for group, cells in grouped.items():
        require(cells.keys() == CONDITIONS.keys(), f"Incomplete scored group: {group}")
        managed = cells["MANAGED"]
        s = {k: row["p_ct_plus"] - row["p_ct_minus"] for k, row in cells.items()}
        manage = s["MANAGED"] - s["NOT_MANAGED"]
        fail = s["NOT_FAILED"] - s["FAILED"]
        result = dict(
            group_id=group, document_id=managed["document_id"], mention_id=managed["mention_id"],
            strict_subset=group in STRICT, manage_effect=manage, fail_effect=fail,
            signed_interaction=manage + fail, joint_directional_consistency=int(manage > 0 and fail > 0),
            four_way_consistency=int(all(row["correct"] for row in cells.values())),
        )
        for condition in CONDITIONS:
            result[f"S_{condition}"] = s[condition]
            for k in ("expected_label", "predicted_label", "correct", *PROBS.values()):
                result[f"{condition}_{k}"] = cells[condition][k]
        for name, (left, right) in CERTAINTY_PAIRS.items():
            for label in CERTAINTY_LABELS:
                col = PROBS[label]
                result[f"{name}_{col}"] = cells[left][col] - cells[right][col]
        results.append(result)
    return results


def bootstrap_metrics(contexts, draws=DRAWS):
    n = len(contexts)
    keys = (*MAIN_EFFECTS, *CERTAINTY_KEYS)
    vectors = {
        **{k: [row[k] for row in contexts] for k in keys},
        **{f"{k}_positive": [int(row[k] > 0) for row in contexts] for k in keys},
        **{f"{k}_negative": [int(row[k] < 0) for row in contexts] for k in CERTAINTY_KEYS},
        "joint_directional_consistency": [row["joint_directional_consistency"] for row in contexts],
    }
    samples = {key: [] for key in vectors}
    rng = random.Random(SEED)
    for _ in range(draws):
        indices = [rng.randrange(n) for _ in range(n)]
        for key, values in vectors.items():
            samples[key].append(sum(values[i] for i in indices) / n)
    result = {}
    for key, sample in samples.items():
        sample.sort()
        result[key] = [percentile(sample, 0.025), percentile(sample, 0.975)]
    return result


def effect_summary(contexts, key, intervals):
    values = [r[key] for r in contexts]
    result = {
        "mean": mean(values), "ci95": intervals[key], "ties": sum(v == 0 for v in values),
        "positive_direction": dict(proportion(sum(v > 0 for v in values), len(values)),
                                   ci95=intervals[f"{key}_positive"]),
    }
    if key in CERTAINTY_KEYS:
        result["negative_direction"] = dict(proportion(sum(v < 0 for v in values), len(values)),
                                            ci95=intervals[f"{key}_negative"])
    return result


def summarize(rows, contexts, draws=DRAWS):
    groups = {r["group_id"] for r in contexts}
    n = len(contexts)
    intervals = bootstrap_metrics(contexts, draws)
    conditions = {}
    for condition in CONDITIONS:
        selected = [r for r in rows if r["group_id"] in groups and r["condition"] == condition]
        require(len(selected) == n, f"Invalid summary denominator for {condition}")
        counts = Counter(r["predicted_label"] for r in selected)
        conditions[condition] = {
            "n": n, "mean_probability": {label: mean(r[col] for r in selected) for label,col in PROBS.items()},
            "argmax_counts": {label: counts[label] for label in LABELS},
            "argmax_shares": {label: counts[label] / n for label in LABELS},
            "accuracy": proportion(sum(r["correct"] for r in selected), n),
        }
    return {
        "n_contexts": n, "group_ids": sorted(groups), "conditions": conditions,
        "effects": {k: effect_summary(contexts, k, intervals) for k in MAIN_EFFECTS},
        "joint_directional_consistency": dict(
            proportion(sum(r["joint_directional_consistency"] for r in contexts), n),
            ci95=intervals["joint_directional_consistency"],
        ),
        "four_way_consistency": proportion(sum(r["four_way_consistency"] for r in contexts), n),
        "certainty": {
            "condition_means_and_argmax_counts": {
                c: {label: {"mean_probability": stats["mean_probability"][label],
                            "argmax_count": stats["argmax_counts"][label]} for label in CERTAINTY_LABELS}
                for c,stats in conditions.items()
            },
            "paired_effects": {k: effect_summary(contexts, k, intervals) for k in CERTAINTY_KEYS},
        },
    }


def compare_references(rows):
    refs = [r for r in read_csv(C3_RESULTS) if r["condition"] in REFERENCES]
    archived = {row_key(r): r for r in refs}
    require(len(refs) == len(archived) == 28, "Invalid archived reference keys")
    compared = []
    for row in rows:
        if row["condition"] not in REFERENCES:
            continue
        prior = archived[row_key(row)]
        require(all(row[k] == prior[k] for k in (*IDENTITY, "text", "expected_label"))
                and row["token_length"] == int(prior["token_length"]), f"Archived identity mismatch: {row_key(row)}")
        vector = [float(prior[col]) for col in PROBS.values()]
        check_vector(vector)
        require(prior["predicted_label"] == LABELS[max(range(5), key=vector.__getitem__)],
                f"Archived argmax mismatch: {row_key(row)}")
        differences = {label: abs(row[col] - float(prior[col])) for label,col in PROBS.items()}
        compared.append(dict(group_id=row["group_id"], condition=row["condition"],
                             prior_argmax=prior["predicted_label"], current_argmax=row["predicted_label"],
                             argmax_agrees=prior["predicted_label"] == row["predicted_label"],
                             max_absolute_probability_difference=max(differences.values()),
                             absolute_differences=differences))
    require(len(compared) == 26, "Unexpected archived reference comparison size")
    maxima = {label: max(r["absolute_differences"][label] for r in compared) for label in LABELS}
    max_diff = max(maxima.values())
    agreement = sum(r["argmax_agrees"] for r in compared)
    return dict(
        archived_predictions=C3_RESULTS.as_posix(), sha256=INPUT_HASHES[C3_RESULTS],
        max_absolute_probability_difference=max_diff, max_by_label=maxima,
        max_by_condition={condition: max(r["max_absolute_probability_difference"] for r in compared
                                         if r["condition"] == condition) for condition in sorted(REFERENCES)},
        argmax_agreement=proportion(agreement, 26), threshold=REFERENCE_TOLERANCE,
        passed=max_diff <= REFERENCE_TOLERANCE and agreement == 26, per_reference=compared,
    )


def self_test():
    require(percentile([0, 10], 0.025) == 0.25, "Percentile interpolation failed")
    fixtures = []
    for group, fail_vector in (
        ("joint", [0, 1, 0, 0, 0]), ("only_manage", [0.5, 0.5, 0, 0, 0]),
    ):
        vectors = [[1,0,0,0,0], [0,1,0,0,0], fail_vector,
                   [1,0,0,0,0] if group == "joint" else [0.25,0.75,0,0,0]]
        rows = [dict(group_id=group, condition=c, expected_label=y, document_id=group, mention_id=group)
                for c,y in CONDITIONS.items()]
        fixtures.extend(score_rows(rows, vectors, [10]*4))
    joint, only_manage = contexts = context_metrics(fixtures)
    require(joint["manage_effect"] == joint["fail_effect"] == 2 and joint["signed_interaction"] == 4
            and joint["joint_directional_consistency"] == joint["four_way_consistency"] == 1,
            "Joint reversal fixture failed")
    require(only_manage["fail_effect"] == -0.5 and only_manage["signed_interaction"] == 1.5
            and only_manage["joint_directional_consistency"] == 0, "Interaction counterexample failed")
    require(only_manage["not_failed_minus_managed_p_ct_plus"] == -0.75
            and only_manage["not_failed_minus_managed_p_ps_plus"] == 0, "Certainty fixture failed")
    result = summarize(fixtures, contexts)
    require(result["joint_directional_consistency"] == dict(proportion(1, 2), ci95=[0,1])
            and result["four_way_consistency"] == proportion(1, 2), "JDC or four-way summary failed")
    tied = dict(only_manage, fail_effect=0, signed_interaction=2, joint_directional_consistency=0)
    tie_result = summarize(fixtures, [joint, tied], draws=100)
    require(tie_result["effects"]["fail_effect"]["ties"] == 1
            and tie_result["joint_directional_consistency"]["count"] == 1, "Tie fixture failed")
    intervals = bootstrap_metrics(contexts, draws=200)
    require(intervals["fail_effect_positive"] == intervals["joint_directional_consistency"]
            and intervals == bootstrap_metrics(contexts, draws=200), "Shared seeded bootstrap failed")
    return ["percentile interpolation", "joint reversal", "positive interaction without JDC",
            "certainty contrasts", "JDC and four-way denominators", "ties", "shared seeded bootstrap"]


def frozen_protocol():
    draft = DRAFT_PROTOCOL.read_text(encoding="ascii")
    metrics = draft[draft.index("## Predictions and metrics"):draft.index("## Approval and inference preflight")]
    limitations = draft[draft.index("## Interpretation limits"):]
    return f"""# C+03 frozen protocol v1 - matrix negation

Status: researcher approved Stage B labels, membership and CUDA scoring on 2026-12-07
after independent structural and model-assisted linguistic review. Human validation
remains pending. The complete 56-row Stage A archive remains unchanged.

Candidate archive: `{DATA.as_posix()}`
Archive SHA-256: `{INPUT_HASHES[DATA]}`
Select precisely the rows in the full membership below, in original CSV order.
C16 remains unscored and its withheld label remains blank.

| Condition | Approved target label |
|---|---|
| MANAGED | CT+ |
| NOT_MANAGED | CT- |
| FAILED | CT- |
| NOT_FAILED | CT+ |

- Full set (13 contexts, 52 inputs): {", ".join(FULL)}.
- Strict set (10 contexts, 40 inputs): {", ".join(STRICT)}.
- C16 is excluded for passive agency and a withheld NOT_FAILED label. C18 and C23
  are strict-only exclusions for call-event granularity, and C24 for collective
  participant scope. Both memberships precede scoring.

{metrics}## Joint directional consistency

JDC is the fraction of contexts with manage_effect > 0 and fail_effect > 0.
Report count, denominator, rate and the context-level percentile bootstrap
95% interval, using the same indices as the effects within each set. A
positive signed_interaction can coexist with one failed reversal. Keep all
three effects, JDC, and four-way classification consistency separate.

## Frozen scoring and reproducibility

Validate candidate and reference hashes, eligibility, approved labels, source IDs
and offsets, exact C3 reference text and identity, new matrix-only edits, markers,
the five-label mapping and tokenized length <= 192 without truncation. Run a single
common CUDA configuration on only the 52 approved inputs. Use the original
tokenizer and frozen epoch-2 `{CHECKPOINT.as_posix()}` with model.eval(),
inference mode, masking.predict_probs, batch size 16 and maximum length 192.
Analyze both sets from that pass without filtering by model predictions.

Compare the 26 unchanged references with archived C v2 by group, condition,
source, text and token length. Require all argmax labels to agree and maximum
absolute probability discrepancy <= 1e-4. Investigate failures before scientific
interpretation. Save raw output in this separate version and preserve prior runs.

{limitations}"""


def write_csv(name, rows):
    with (OUTPUT/name).open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    tests = self_test()
    print(f"Synthetic checks passed: {len(tests)}", flush=True)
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
    validate_mapping(AutoConfig.from_pretrained(CHECKPOINT, local_files_only=True))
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
    references = compare_references(scored)
    full = summarize(scored, contexts)
    strict = summarize(scored, [r for r in contexts if r["strict_subset"]])
    require(full["group_ids"] == list(FULL) and strict["group_ids"] == list(STRICT),
            "Analysis membership changed")
    summary = {
        "dataset": DATA.as_posix(), "dataset_sha256": INPUT_HASHES[DATA],
        "input_hashes": {p.as_posix(): h for p,h in INPUT_HASHES.items()},
        "protocol_sha256": sha(OUTPUT/"protocol_frozen.md"), "script_sha256": sha(Path(__file__)),
        "shared_helpers_sha256": sha(Path(__file__).with_name("cplus04_eval.py")),
        "checkpoint": CHECKPOINT.as_posix(), "label2id": LABEL2ID,
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "transformers": transformers.__version__,
        "batch_size": BATCH_SIZE, "max_length": MAX_LENGTH, "token_length_range": [min(lengths),max(lengths)],
        "bootstrap_draws": DRAWS, "bootstrap_seed": SEED, "synthetic_checks_passed": tests,
        "review": "model-assisted, human validation pending",
        "reference_comparison": references, "full_set": full, "strict_subset": strict,
    }
    with (OUTPUT/"summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
        file.write("\n")
    notes = [
        "# C+03 frozen inference run notes", "", "```powershell",
        f"{COMMAND} --self-test", COMMAND, "```", "",
        f"Seven synthetic checks passed. Preflight verified 56 frozen candidates, 28 exact C3 "
        f"references in the archive, 14 source groups, 52 approved inputs and token lengths "
        f"{min(lengths)}-{max(lengths)}. C16 was not scored.",
        f"One CUDA scoring pass used {summary['device']}, batch size 16 and maximum length 192.", "",
    ]
    for name, analysis in (("Full", full), ("Strict", strict)):
        for key,result in analysis["effects"].items():
            lo,hi = result["ci95"]
            direction = result["positive_direction"]
            notes.append(f"- {name} {key}: {result['mean']:.8f} [{lo:.8f}, {hi:.8f}], "
                         f"{direction['count']}/{direction['n']} positive.")
        joint = analysis["joint_directional_consistency"]
        consistency = analysis["four_way_consistency"]
        notes.append(f"- {name} JDC: {joint['count']}/{joint['n']}, CI {joint['ci95']}. "
                     f"Four-way consistency: {consistency['count']}/{consistency['n']}.")
    agreement = references["argmax_agreement"]["count"]
    max_diff = references["max_absolute_probability_difference"]
    notes.extend(["", f"Archived C3 reference agreement was {agreement}/26 with maximum absolute "
                  f"probability discrepancy {max_diff:.9g}. "
                  + ("The frozen reference check passed." if references["passed"] else
                     "The frozen reference check failed and requires investigation."),
                  "", "Model-assisted judgments and curated C3 contexts limit generalization. "
                  "Human validation remains pending. Matrix negation adds do-support and changes "
                  "local token patterns, and the litotic NOT_FAILED reading can invoke expectations.", ""])
    with (OUTPUT/"run_notes.md").open("x", encoding="utf-8") as file:
        file.write("\n".join(notes))
    print(f"Saved {len(scored)} predictions and {len(contexts)} groups to {OUTPUT}", flush=True)
    print(f"Reference argmax agreement {agreement}/26; max absolute difference {max_diff:.9g}", flush=True)
    require(references["passed"], "Material discrepancy in archived C3 references")


if __name__ == "__main__":
    main()
