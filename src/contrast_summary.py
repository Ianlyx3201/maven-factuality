"""Summarize saved predictions for Tables 2, 5 and 7 and Figure 1."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import sys

OUT = Path("outputs")
LABELS = ("CT+", "CT-", "PS+", "PS-", "Uu")
COLS = ("p_ct_plus", "p_ct_minus", "p_ps_plus", "p_ps_minus", "p_uu")
SETS = [
    (4, "full_set", "original", 14), (4, "strict_subset", "strict", 10),
    (6, "lexical", "new", 14), (3, "full_set", "original", 13),
    (3, "strict_subset", "strict", 10), (6, "matrix", "new", 12),
]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def effects(group, matrix):
    if not matrix:
        m, s = group["MANAGED"], group["SUCCEEDED"]
        return {"CT+ gap (pp)": 100 * (s[0] - m[0]), "PS+ gap (pp)": 100 * (m[2] - s[2])}
    result = {}
    for verb, positive, negative in [("manage", "MANAGED", "NOT_MANAGED"),
                                     ("fail", "NOT_FAILED", "FAILED")]:
        p, n = group[positive], group[negative]
        ct = (p[0] - p[1]) - (n[0] - n[1])
        result[verb] = ct
        result[verb + " polarity"] = ct + (p[2] - p[3]) - (n[2] - n[3])
        # Uu never satisfies either polarity.
        result[verb + " correct pairs"] = int(
            p.index(max(p)) in (0, 2) and n.index(max(n)) in (1, 3))
    return result


def summarize(rows, plan, size, matrix):
    groups = {g: {} for g in plan["group_ids"]}
    conditions = plan["conditions"]
    if len(groups) != size or len(conditions) != (4 if matrix else 6):
        raise ValueError("Unexpected analysis membership")
    for row in rows:
        g, c = row["group_id"], row["condition"]
        if g not in groups or c not in conditions:
            continue
        v = [float(row[k]) for k in COLS]
        if not all(0 <= p <= 1 for p in v) or abs(sum(v) - 1) >= 1e-6:
            raise ValueError("Invalid probabilities")
        if c in groups[g] or LABELS[v.index(max(v))] != row["predicted_label"]:
            raise ValueError("Duplicate condition or incorrect argmax")
        groups[g][c] = v
    if any(group.keys() != conditions.keys() for group in groups.values()):
        raise ValueError("Incomplete context")
    values = [effects(group, matrix) for group in groups.values()]
    result = {k: (sum if k.endswith("pairs") else mean)(v[k] for v in values)
              for k in values[0]}
    for c in conditions:
        indices = [g[c].index(max(g[c])) for g in groups.values()]
        for i, label in enumerate(LABELS):
            result[f"{c} count {label}"] = indices.count(i)
    return result


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["comparison", "contexts", "metric", "42", "43", "44", "mean", "sample_sd"])
    for stage, subset, contexts, size in SETS:
        matrix = stage == 3 or subset == "matrix"
        base = OUT / f"cplus0{stage}_results_v1"
        summary = json.loads((base / "summary.json").read_text(encoding="utf-8-sig"))
        plan = summary.get("analyses", summary)[subset]
        original = read_csv(base / "predictions.csv")
        results = []
        for seed in (42, 43, 44):
            folder = OUT / "seed_check_v1" / f"seed{seed}"
            rows = original if seed == 42 else read_csv(folder / f"cplus0{stage}_raw.csv")
            for a, b in zip(original, rows, strict=True):
                if any(a[k] != b[k] for k in ("group_id", "condition", "document_id",
                                              "mention_id", "text", "expected_label")):
                    raise ValueError("Seed inputs differ")
            results.append(summarize(rows, plan, size, matrix))
        for key in results[0]:
            values = [r[key] for r in results]
            writer.writerow(["matrix" if matrix else "lexical", contexts, key,
                             *values, mean(values), stdev(values)])


if __name__ == "__main__":
    main()
