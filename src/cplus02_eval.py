"""Evaluate matched C2 clause orders with the frozen factuality classifier."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import random
import re
from statistics import mean

from cplus04_eval import (
    BATCH_SIZE, CHECKPOINT, C3_DATA, C3_RESULTS, DRAWS, LABELS, LABEL2ID, MAX_LENGTH,
    PROBS, REFERENCE_TOLERANCE, SEED, VALID, check_vector, percentile, proportion,
    read_csv, require, row_key, score_rows, sha, token_lengths, validate_mapping, validate_text,
)


DATA = Path("outputs/cplus02_v1/reviewed_contrasts.csv")
DRAFT = Path("outputs/cplus02_v1/protocol.md")
STAGE_A = Path("outputs/cplus02_v1/validation_summary.json")
REVIEW = Path("outputs/cplus02_v1/review_log.csv")
C2_GROUPS = Path("outputs/extension_c_v2/group_metrics.csv")
OUTPUT = Path("outputs/cplus02_results_v1")
HASHES = {
    DATA: "b0fbb971326c9c141367c64a1940ccd362fc452c2efb4b4fe18da64bb3a72215",
    DRAFT: "02568125e2515b0fd76ff78f4bdbc2732bdd5a4f8efd7473b0066bf5dc75e324",
    REVIEW: "efd7604678d39a78a7e980bdbd3ad2353282b87d2f042c2066e814803efd1d69",
    STAGE_A: "53983a2f9ab21dde1d63a05c7d13c7ed4c41c65fd1afba1d19475edaf3f64901",
    C3_DATA: "f89f6a94aa5603d961e8fb38df86762710b2f7126aa7822a777752a1863d4ba9",
    C3_RESULTS: "0bca4d806f3d1491d90ab3c0432415867760a5bacf3b223029a653d5b17b643f",
    VALID: "2458c99c8c8b0ee75551b4084d2ca420b16507dd2a917fb8589a400c733587b5",
    CHECKPOINT / "config.json": "e26034ccd7cb18ac42a9985f555c71cc2250e3a6f9a20cb4ad1c5df1bf3c824d",
}
ORDERS = ("original", "reversed")
CONDITIONS = {"T0N0": (0, 0), "T1N0": (1, 0), "T0N1": (0, 1), "T1N1": (1, 1)}
FULL_EXCLUDED = {"C01", "C04", "C07", "C15", "C16", "C17", "C18"}
STRICT_EXTRA = {"C02", "C06", "C14", "C23"}
FULL = ("C02", "C03", "C05", "C06", "C09", "C11", "C12", "C13", "C14", "C20", "C21", "C22", "C23", "C24")
STRICT = tuple(group for group in FULL if group not in STRICT_EXTRA)
IDENTITY = ("document_id", "mention_id", "source_sentence")
KEYS = ("text", "expected_label", *IDENTITY, "target_negation", "non_target_negation")
SCOPE = ("A", "B", "D_scope")
PAIRED = ("D_order", "D_A", "D_B")
MEASURES = (*PAIRED, *(f"{order}_{k}" for order in ORDERS for k in SCOPE))
COMMAND = r".\.venv\Scripts\python.exe -B src/cplus02_eval.py"


def split_clauses(text):
    matches = list(re.finditer(r" , and | ; ", text))
    require(len(matches) == 1 and text.endswith(" ."), f"Unexpected clause boundary: {text}")
    boundary = matches[0]
    return text[:boundary.start()], boundary.group(), text[boundary.end():-2]


def reverse_clauses(text):
    left, separator, right = split_clauses(text)
    if left.split()[0].lower() in {"its", "an", "the", "in", "for", "he"}:
        left = left[0].lower() + left[1:]
    return right[0].upper() + right[1:] + separator + left + " ."


def cue_spans(row):
    """Verify the source-token audit and return exact character spans for alignment."""
    text = row["text"]
    validate_text(text)
    words = list(re.finditer(r"\S+", text))
    tokens = [w.group() for w in words]
    source_words = [w for w in words if w.group() not in {"<EVT>", "</EVT>"}]
    target_word = words[tokens.index("<EVT>") + 1]
    target_start = next(i for i, w in enumerate(source_words) if w.start() == target_word.start())
    require(int(row["target_anchor_source_token_index"]) == target_start
            and int(row["source_token_count_excluding_markers"]) == len(source_words),
            f"Target anchor mismatch: {row_key(row)}")
    spans = {"target_anchor": target_word.span()}
    target_neg, nontarget_neg = CONDITIONS[row["condition"]]
    first, _, _ = split_clauses(text)
    before_boundary = [i for i,w in enumerate(source_words) if w.group() == "not" and w.start() < len(first)]
    after_boundary = [i for i,w in enumerate(source_words) if w.group() == "not" and w.start() >= len(first)]
    locations = (before_boundary, after_boundary) if row["clause_order"] == "original" else (after_boundary, before_boundary)
    for name, indices, expected in zip(("target", "non_target"), locations, (target_neg, nontarget_neg), strict=True):
        key = f"{name}_not"
        require(len(indices) == expected, f"Incorrect cue count: {row_key(row)}/{key}")
        if indices:
            index = indices[0]
            distance = index - target_start
            fields = (str(index), str(distance), str(abs(distance)), "before" if distance < 0 else "after")
            spans[key] = source_words[index].span()
        else:
            fields = ("", "", "", "")
        suffixes = ("source_token_index", "signed_distance", "absolute_distance", "relative_position")
        require(tuple(row[f"{key}_{s}"] for s in suffixes) == fields,
                f"Source-token distance mismatch: {row_key(row)}/{key}")
    return spans


def validate_inputs():
    for path, expected in HASHES.items():
        require(sha(path) == expected, f"Frozen file hash mismatch: {path}")
    candidates = read_csv(DATA)
    refs = {row_key(r): r for r in read_csv(C3_DATA) if r["condition"] in CONDITIONS}
    require(len(refs) == 84 and len(candidates) == len({r["text"] for r in candidates}) == 168,
            "Invalid candidate or original archive sizes")
    grouped = defaultdict(dict)
    source_rows = {}
    for row in candidates:
        group, condition = row_key(row)
        order = row["clause_order"]
        require(order in ORDERS and (order, condition) not in grouped[group], "Invalid or duplicate order/condition")
        grouped[group][order, condition] = row
        old = refs[group, condition]
        require(all(row[k] == old[k] for k in KEYS if k != "text"), f"Changed identity/label: {group}/{condition}")
        expected = old["text"] if order == "original" else reverse_clauses(old["text"])
        require(row["text"] == expected, f"Unexpected clause or edit: {group}/{condition}/{order}")
        require(row["expected_label"] == ("CT-" if CONDITIONS[condition][0] else "CT+")
                and tuple(int(row[k]) for k in ("target_negation", "non_target_negation")) == CONDITIONS[condition]
                and row["proposed_full_set"] == str(group in FULL)
                and row["proposed_strict_set"] == str(group in STRICT), f"Eligibility or condition mismatch: {group}/{condition}")
        cue_spans(row)
        source_rows[group] = tuple(row[k] for k in IDENTITY)
    require(set(grouped) == set(FULL) | FULL_EXCLUDED and
            all(cells.keys() == {(o,c) for o in ORDERS for c in CONDITIONS} for cells in grouped.values()),
            "Incomplete factorial groups")
    wanted = {(doc, mention): text for doc,mention,text in source_rows.values()}
    require(len(wanted) == len({key[0] for key in wanted}) == 21, "Repeated source IDs")
    found = set()
    with VALID.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            key = row["document_id"], row["mention_id"]
            if key in wanted:
                tokens, start, end = row["tokens"], row["trigger_start"], row["trigger_end"]
                rebuilt = " ".join(tokens[:start] + ["<EVT>"] + tokens[start:end] + ["</EVT>"] + tokens[end:])
                require(key not in found and row["label"] == "CT+" and 0 <= start < end <= len(tokens)
                        and rebuilt == row["text"] == wanted[key], f"Source identity mismatch: {key}")
                found.add(key)
    require(found == wanted.keys(), "Missing processed source IDs")
    approved = [r for r in candidates if r["group_id"] in FULL]
    require(len(approved) == 112 and sum(r["group_id"] in STRICT for r in approved) == 80, "Unexpected subset size")
    return approved


def subword_span(offsets, span):
    start, end = span
    indices = [i for i,(left,right) in enumerate(offsets)
               if right > left and left < end and right > start]
    require(indices and indices == list(range(indices[0], indices[-1]+1))
            and all(any(offsets[i][0] <= ch < offsets[i][1] for i in indices)
                    for ch in range(start, end)), f"Unaligned lexical span: {span}")
    return indices[0], indices[-1] + 1


def tokenizer_cues(tokenizer, rows, lengths):
    require(tokenizer.is_fast, "Fast tokenizer offsets are required for cue alignment")
    encoded = tokenizer([r["text"] for r in rows], return_offsets_mapping=True,
                        truncation=False, padding=False, add_special_tokens=True)
    marker_start = tokenizer.convert_tokens_to_ids("<EVT>")
    marker_end = tokenizer.convert_tokens_to_ids("</EVT>")
    for row, ids, offsets, length in zip(rows, encoded["input_ids"], encoded["offset_mapping"], lengths, strict=True):
        require(len(ids) == len(offsets) == length, f"Tokenizer length mismatch: {row_key(row)}")
        spans = cue_spans(row)
        first, stop = subword_span(offsets, spans["target_anchor"])
        require(ids.index(marker_start) < first < stop <= ids.index(marker_end),
                f"Target subword span outside markers: {row_key(row)}")
        row.update(target_anchor_subword_index=first, target_anchor_subword_end_exclusive=stop,
                   opening_marker_subword_index=ids.index(marker_start))
        for cue in ("target_not", "non_target_not"):
            start, end, distance, absolute, side = ("", "", "", "", "")
            if cue in spans:
                start, end = subword_span(offsets, spans[cue])
                distance = start - first
                absolute = abs(distance)
                side = "before" if distance < 0 else "after"
                require(distance != 0 and side == row[f"{cue}_relative_position"],
                        f"Tokenizer cue order mismatch: {row_key(row)}/{cue}")
            row.update({f"{cue}_subword_index":start, f"{cue}_subword_end_exclusive":end,
                        f"{cue}_subword_signed_distance":distance, f"{cue}_subword_absolute_distance":absolute,
                        f"{cue}_subword_relative_position":side})


def scope_metrics(cells):
    scores = {k: float(r["p_ct_plus"]) - float(r["p_ct_minus"]) for k,r in cells.items()}
    s00,s10,s01,s11 = (scores[k] for k in CONDITIONS)
    a = ((s00 - s10) + (s01 - s11)) / 2
    b = (abs(s00 - s01) + abs(s10 - s11)) / 2
    return {"A": a, "B": b, "D_scope": a-b}, scores


def grouped_metrics(rows):
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        group, condition = row_key(row)
        order = row["clause_order"]
        require(condition not in grouped[group][order], "Duplicated prediction")
        grouped[group][order][condition] = row
    results = []
    for group, orders in grouped.items():
        require(orders.keys() == set(ORDERS) and all(cell.keys() == CONDITIONS.keys() for cell in orders.values()),
                f"Incomplete analysis group: {group}")
        source = orders["original"]["T0N0"]
        result = dict(group_id=group, document_id=source["document_id"], mention_id=source["mention_id"],
                      strict_subset=group in STRICT)
        for order in ORDERS:
            cells = orders[order]
            scope, scores = scope_metrics(cells)
            result.update({f"{order}_{key}":v for key,v in scope.items()})
            for condition, row in cells.items():
                prefix = f"{order}_{condition}"
                result[f"{prefix}_S"] = scores[condition]
                for key in ("expected_label", "predicted_label", "correct", *PROBS.values()):
                    result[f"{prefix}_{key}"] = row[key]
            result[f"{order}_four_way"] = int(all(row["correct"] for row in cells.values()))
            for t in (0, 1):
                result[f"{order}_invariance_T{t}"] = int(
                    cells[f"T{t}N0"]["predicted_label"] == cells[f"T{t}N1"]["predicted_label"])
        for name,key in zip(PAIRED, ("D_scope","A","B"), strict=True):
            result[name] = result[f"original_{key}"] - result[f"reversed_{key}"]
        for condition in CONDITIONS:
            result[f"cross_order_{condition}"] = int(
                orders["original"][condition]["predicted_label"] == orders["reversed"][condition]["predicted_label"])
        result["cross_order_all_four"] = int(all(result[f"cross_order_{c}"] for c in CONDITIONS))
        result["eight_way_consistency"] = result["original_four_way"] * result["reversed_four_way"]
        results.append(result)
    return results


def bootstrap(contexts, draws=DRAWS):
    vectors = {key: [r[key] for r in contexts] for key in MEASURES}
    samples = {key: [] for key in MEASURES}
    rng = random.Random(SEED)
    n = len(contexts)
    for _ in range(draws):
        indices = [rng.randrange(n) for _ in range(n)]
        for key,values in vectors.items():
            samples[key].append(sum(values[i] for i in indices) / n)
    for values in samples.values():
        values.sort()
    return {key: [percentile(values, p) for p in (0.025, 0.975)] for key,values in samples.items()}


def summarize(rows, contexts, draws=DRAWS):
    groups = {r["group_id"] for r in contexts}
    n = len(contexts)
    intervals = bootstrap(contexts, draws)

    def tally(key):
        return proportion(sum(r[key] for r in contexts), n)

    def effect(key):
        values = [r[key] for r in contexts]
        return {"mean": mean(values), "ci95": intervals[key],
                "positive": proportion(sum(v > 0 for v in values), n),
                "negative": proportion(sum(v < 0 for v in values), n),
                "ties": sum(v == 0 for v in values)}

    orders = {}
    for order in ORDERS:
        conditions = {}
        for condition in CONDITIONS:
            part = [r for r in rows if r["group_id"] in groups and r["clause_order"] == order
                    and r["condition"] == condition]
            require(len(part) == n, f"Invalid condition denominator: {order}/{condition}")
            counts = Counter(r["predicted_label"] for r in part)
            conditions[condition] = {
                "accuracy": proportion(sum(r["correct"] for r in part), n),
                "mean_probability": {label: mean(r[col] for r in part) for label,col in PROBS.items()},
                "argmax_counts": {label: counts[label] for label in LABELS},
                "argmax_shares": {label: counts[label]/n for label in LABELS},
            }
        orders[order] = {
            "scope": {k:effect(f"{order}_{k}") for k in SCOPE}, "conditions":conditions,
            "four_way_consistency":tally(f"{order}_four_way"),
            "non_target_invariance":{f"T{t}":tally(f"{order}_invariance_T{t}") for t in (0,1)},
        }
    return {
        "n_contexts": n, "group_ids": sorted(groups), "orders": orders,
        "paired_effects": {key:effect(key) for key in PAIRED},
        "cross_order_argmax_agreement": {c:tally(f"cross_order_{c}") for c in CONDITIONS},
        "all_four_argmax_agreement": tally("cross_order_all_four"),
        "eight_way_consistency": tally("eight_way_consistency"),
    }


def reference_check(rows):
    archived = {row_key(r):r for r in read_csv(C3_RESULTS) if r["condition"] in CONDITIONS}
    archived_groups = {r["group_id"]:r for r in read_csv(C2_GROUPS)}
    require(len(archived) == 84, "Unexpected archived C2 row count")
    comparisons, matched_cells = [], defaultdict(dict)
    for row in rows:
        if row["clause_order"] != "original":
            continue
        group,condition = row_key(row)
        prior = archived[group,condition]
        require(all(row[k] == prior[k] for k in KEYS)
                and row["token_length"] == int(prior["token_length"]), f"Archived reference identity mismatch: {group}/{condition}")
        vector = [float(prior[col]) for col in PROBS.values()]
        check_vector(vector)
        require(prior["predicted_label"] == LABELS[max(range(5), key=vector.__getitem__)],
                f"Archived argmax inconsistent: {group}/{condition}")
        diffs = {label:abs(row[col]-float(prior[col])) for label,col in PROBS.items()}
        comparisons.append(dict(group_id=group, condition=condition, max_absolute_difference=max(diffs.values()),
                                argmax_agrees=row["predicted_label"]==prior["predicted_label"],
                                prior_argmax=prior["predicted_label"], current_argmax=row["predicted_label"],
                                per_label_absolute_difference=diffs))
        matched_cells[group][condition] = prior
    require(len(comparisons) == 56 and set(matched_cells) == set(FULL), "Incomplete matched archived references")
    discrepancy = {key:0.0 for key in SCOPE}
    for group,cells in matched_cells.items():
        reconstructed,_ = scope_metrics(cells)
        for key,value in reconstructed.items():
            discrepancy[key] = max(discrepancy[key], abs(value-float(archived_groups[group][f"c2_{key}"])))
    require(max(discrepancy.values()) <= 1e-12, "Original C2 formula reproduction failed")
    max_diff = max(r["max_absolute_difference"] for r in comparisons)
    agreement = sum(r["argmax_agrees"] for r in comparisons)
    return dict(
        archived_predictions=C3_RESULTS.as_posix(), sha256=HASHES[C3_RESULTS],
        threshold=REFERENCE_TOLERANCE, max_absolute_probability_difference=max_diff,
        argmax_agreement=proportion(agreement,56), passed=max_diff <= REFERENCE_TOLERANCE and agreement == 56,
        max_by_condition={c:max(r["max_absolute_difference"] for r in comparisons if r["condition"]==c)
                          for c in CONDITIONS},
        max_by_label={label:max(r["per_label_absolute_difference"][label] for r in comparisons) for label in LABELS},
        original_C2_formula_reproduction_max_abs_error=discrepancy, per_reference=comparisons,
    )


def self_test():
    original = "The crew did not <EVT> leave </EVT> ; a ship did not arrive ."
    reversed_text = reverse_clauses(original)
    require(reversed_text == "A ship did not arrive ; the crew did not <EVT> leave </EVT> .", "Clause swap fixture")
    require(subword_span([(0,0),(0,2),(2,4),(5,8),(0,0)], (0,4)) == (1,3), "Subword alignment fixture")
    require(percentile([0,10],0.025) == 0.25, "Percentile interpolation fixture")
    fixtures = []
    for order,vector in (("original", (1,-1,1,-1)), ("reversed", (1,-1,0.5,-0.5))):
        for (condition,(t,_)),s in zip(CONDITIONS.items(), vector, strict=True):
            label = "CT-" if t else "CT+"
            p = (1+s)/2
            fixtures.extend(score_rows([dict(group_id="fixture", condition=condition, clause_order=order,
                                           expected_label=label, document_id="d", mention_id="m")],
                                      [[p,1-p,0,0,0]],[10]))
    groups = grouped_metrics(fixtures)
    item = groups[0]
    require((item["original_A"],item["original_B"],item["original_D_scope"]) == (2,0,2)
            and (item["reversed_A"],item["reversed_B"],item["reversed_D_scope"]) == (1.5,0.5,1),
            "Original C2 formula fixture")
    require((item["D_order"],item["D_A"],item["D_B"]) == (1,0.5,-0.5), "Paired sign fixture")
    result = summarize(fixtures, groups, draws=10)
    require(result["eight_way_consistency"]["count"] == 1 and result["all_four_argmax_agreement"]["count"] == 1
            and result["orders"]["original"]["non_target_invariance"]["T0"]["count"] == 1
            and result["paired_effects"]["D_order"]["ci95"] == [1,1], "Consistency and bootstrap fixture")
    other = dict(item, **{key:0 for key in MEASURES})
    intervals = bootstrap([item,other],draws=100)
    require(intervals["D_A"] == [v/2 for v in intervals["D_order"]]
            and intervals == bootstrap([item,other],draws=100), "Shared seeded indices fixture")
    return ["clause swap", "subword span", "percentile interpolation", "original C2 formulas",
            "paired signs", "agreement and bootstrap", "shared seeded resampling"]


def frozen_protocol():
    draft = DRAFT.read_text(encoding="ascii")
    metrics = draft[draft.index("## Measures"):draft.index("## Approval and preflight gate")]
    return f"""# C+02 frozen protocol v1 - clause-order robustness

Status: researcher approved the 14-context full set, 10-context strict set and
CUDA scoring on 2026-12-07 after independent structural and model-assisted review.
Human validation is pending. All 168 candidate rows and all review decisions are preserved.

Candidate CSV: `{DATA.as_posix()}`
SHA-256: `{HASHES[DATA]}`

- Full set (112 inputs): {", ".join(FULL)}.
- Excluded from both orders: {", ".join(sorted(FULL_EXCLUDED))}.
- Strict set (80 inputs from the full run): {", ".join(STRICT)}.
- Additional strict exclusions: {", ".join(sorted(STRICT_EXTRA))}.
- T0N0 and T0N1 have CT+ gold; T1N0 and T1N1 have CT- gold.
- Score the approved rows in candidate CSV order. Keep all four conditions
  and both orders for every approved context. No repairs or prediction-dependent exclusions.

{metrics}## Tokenizer cue verification

Independently reconstruct the source-token audit from whitespace and clause
boundaries. Use the original fast RoBERTa tokenizer offset mapping without
truncation. Match nonempty subword character offsets to exact lexical character
spans for each literal not and the first marked target word. Require contiguous
overlapping subwords and full character coverage. Use zero-based token indices
in the actual unpadded model input, including model special tokens and event
markers, with exclusive span ends. Signed distance = first cue subword index -
first target-word subword index. Absolute distance is its magnitude. Record
the opening marker index too. Absent cues produce blank fields.

## Frozen scoring and archived reference comparison

Validate source IDs and offsets, label mapping, exact original text, clause
swaps, eligibility, event markers and lengths <= 192 before scoring. Use only
the original tokenizer and epoch-2 `{CHECKPOINT.as_posix()}`, CUDA, batch size 16,
model.eval(), inference mode and masking.predict_probs. Score all 112 once.
Compare the 56 original-order predictions with their exact archived C2 rows.
Require 56/56 argmax agreement and maximum absolute probability discrepancy
<= 1e-4. Verify A, B and D_scope using the same archived context-level C2 scores.
Investigate material discrepancies before interpretation. Keep all historical files unchanged.
"""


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
    tokenizer_cues(tokenizer, rows, lengths)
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
    contexts = grouped_metrics(scored)
    write_csv("group_metrics.csv", contexts)
    comparison = reference_check(scored)
    full = summarize(scored, contexts)
    strict = summarize(scored, [r for r in contexts if r["strict_subset"]])
    require(full["group_ids"] == list(FULL) and strict["group_ids"] == list(STRICT), "Changed analysis membership")
    summary = dict(
        dataset=DATA.as_posix(), dataset_sha256=HASHES[DATA], protocol_sha256=sha(OUTPUT/"protocol_frozen.md"),
        input_hashes={p.as_posix():h for p,h in HASHES.items()}, script_sha256=sha(Path(__file__)),
        shared_helpers_sha256=sha(Path(__file__).with_name("cplus04_eval.py")), checkpoint=CHECKPOINT.as_posix(),
        device=torch.cuda.get_device_name(0), torch=torch.__version__, transformers=transformers.__version__,
        batch_size=BATCH_SIZE, max_length=MAX_LENGTH, token_length_range=[min(lengths),max(lengths)],
        label2id=LABEL2ID, synthetic_checks_passed=tests, source_token_cue_validation_rows=168,
        subword_alignment_rows=len(rows), bootstrap_draws=DRAWS, bootstrap_seed=SEED,
        review="model-assisted, human validation pending", reference_comparison=comparison,
        full_set=full, strict_subset=strict,
    )
    with (OUTPUT/"summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary,file,indent=2,allow_nan=False)
        file.write("\n")
    notes = ["# C+02 frozen inference run notes", "", "```powershell",
             f"{COMMAND} --self-test", COMMAND, "```", "",
             "Seven synthetic checks passed. Verified all 168 candidate rows, exact original "
             "references, clause swaps, source-token cue distances, labels and matched memberships.",
             f"Aligned cue subwords on 112 inputs with token lengths {min(lengths)}-{max(lengths)}. "
             f"One CUDA pass used {summary['device']}, batch size 16 and maximum length 192.", ""]
    for name,result in (("Full",full),("Strict",strict)):
        for key,stat in result["paired_effects"].items():
            lo,hi = stat["ci95"]
            notes.append(f"- {name} {key}: {stat['mean']:.9g}, 95% CI [{lo:.9g}, {hi:.9g}], "
                         f"positive {stat['positive']['count']}, negative {stat['negative']['count']}, ties {stat['ties']}.")
        eight = result["eight_way_consistency"]
        notes.append(f"- {name} eight-way consistency: {eight['count']}/{eight['n']}.")
    agreement = comparison["argmax_agreement"]["count"]
    max_diff = comparison["max_absolute_probability_difference"]
    notes.extend(["", f"Archived C2 reference agreement was {agreement}/56 with maximum absolute "
                  f"probability discrepancy {max_diff:.9g}. "
                  + ("The frozen reference check passed." if comparison["passed"] else
                     "The frozen reference check failed and requires investigation."),
                  "", "Clause order and cue position and distance vary together. The paired interval "
                  "does not serve as an equivalence test. The review was model-assisted and human "
                  "validation remains pending.", ""])
    with (OUTPUT/"run_notes.md").open("x", encoding="utf-8") as file:
        file.write("\n".join(notes))
    print(f"Saved {len(scored)} predictions and {len(contexts)} context rows", flush=True)
    print(f"Reference argmax agreement {agreement}/56; max absolute difference {max_diff:.9g}", flush=True)
    require(comparison["passed"], "Material discrepancy in archived C2 references")


if __name__ == "__main__":
    main()
