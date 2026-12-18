"""Replay C+01 aggregate counts using the fixed Stage A row order.

The integer sets encode inclusion and polarity decisions from the original
model-assisted review. No contextual notes or corpus text are embedded.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

SOURCE = Path("outputs/cplus01_audit_v1/candidates.csv")
TRAIN = Path("data/processed/train.jsonl")
SOURCE_HASH = "fbcd44e660edd824b8adb2e8c314137b7bee3abfe621230dc576efacd9631cbe"
TRAIN_HASH = "e86013e4eb13346678e78df88863f5633f6d000af71ac3e167a2b7cf2f32317e"
LABELS = ("CT+", "CT-", "PS+", "PS-", "Uu")

# One-based Stage A row indices. SHARED_MARKERS omits the redundant relation.
DIRECT_BROAD = {
    8, 31, 128, 210, 237, 252, 285, 292, 370, 389, 430, 467, 470, 515, 575, 585, 611,
    703, 713, 802, 825, 863, 867, 869, 905, 906,
}
INDIRECT = {
    1, 48, 52, 53, 56, 139, 141, 146, 151, 154, 168, 198, 218, 266, 385, 394, 401,
    412, 429, 438, 443, 477, 480, 491, 565, 626, 682, 699, 737, 739, 752, 786, 788,
    854,
}
UNCERTAIN = {
    3, 6, 21, 33, 71, 126, 127, 142, 187, 190, 211, 222, 224, 246, 253, 323, 344, 345,
    427, 433, 495, 497, 507, 509, 553, 652, 653, 666, 705, 742, 772, 800, 843, 862,
}
SHARED_MARKERS = {
    905,
}
NEGATIVE = {
    16, 559, 770,
}

def checked(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected input bytes: {path}")
    return path


def aggregate(rows, counts):
    if len(rows) != 911 or sum(counts.values()) != 67206 or set(counts) != set(LABELS):
        raise ValueError("Unexpected candidate or training counts")
    events = defaultdict(list)
    for i, row in enumerate(rows, 1):
        if i in UNCERTAIN or i in SHARED_MARKERS:
            continue
        if i in INDIRECT:
            kind = "indirect_or_nominal"
        elif row["match_type"] == "strict" or i in DIRECT_BROAD:
            kind = "direct_verbal"
        else:
            continue
        key = tuple(row[k] for k in ("source_split", "document_id", "mention_id", "construction"))
        events[key].append((kind, "negative" if i in NEGATIVE else "affirmative", row["label"]))

    groups = defaultdict(Counter)
    for (split, _, _, verb), relations in events.items():
        if len({r[2] for r in relations}) != 1:
            raise ValueError("Inconsistent event labels")
        kind, polarity, label = relations[0]
        if len(set(relations)) > 1:
            kind = polarity = "mixed"
        for p, k in [(polarity, kind), ("all", kind), ("all", "all")]:
            groups[split, verb, p, k][label] += 1
    results = []
    for (split, verb, p, k), labels in sorted(groups.items()):
        item = dict(split=split, construction=verb, matrix_polarity=p, complement_type=k,
                    raw_labels={y: labels[y] for y in LABELS})
        if split == "train":
            weights = {y: labels[y] * (1 / math.sqrt(counts[y])) for y in LABELS}
            total = math.fsum(weights.values())
            item["expected_weighted_label_share_within_group"] = {
                y: weights[y] / total for y in LABELS
            }
        results.append(item)
    return results


if __name__ == "__main__":
    with checked(SOURCE, SOURCE_HASH).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with checked(TRAIN, TRAIN_HASH).open(encoding="utf-8") as f:
        counts = Counter(json.loads(line)["label"] for line in f)
    print(json.dumps(aggregate(rows, counts), indent=2))
