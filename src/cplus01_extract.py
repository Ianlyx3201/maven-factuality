"""Retrieve surface-pattern candidates for the C+01 Stage A corpus audit."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys


OUTPUT = Path("outputs/cplus01_audit_v1")
SPLITS = ("train", "dev")
LABELS = ("CT+", "CT-", "PS+", "PS-", "Uu")
FORMS = {
    "manage": ("to", ("manage", "manages", "managed", "managing")),
    "fail": ("to", ("fail", "fails", "failed", "failing")),
    "try": ("to", ("try", "tries", "tried", "trying")),
    "succeed": ("in", ("succeed", "succeeds", "succeeded", "succeeding")),
}
FORM_LOOKUP = {
    form: (lemma, marker)
    for lemma, (marker, forms) in FORMS.items()
    for form in forms
}
NEGATION = {"not", "n't", "n’t", "never", "no", "neither", "nor"}
MODALS = {"can", "could", "may", "might", "must", "shall", "should", "will", "would"}
CONDITIONAL = {"if", "unless", "provided", "assuming", "whether"}
QUOTE = {'"', '“', '”', '‘', '’', '``', "''", "'"}
BOUNDARY = {".", "!", "?", ";", ":", ","}
FIELDS = (
    "source_split source_line document_id mention_id sentence_id source_text "
    "marked_text trigger_start trigger_end target_tokens target_alignment "
    "construction matrix_form matrix_index complement_marker marker_index "
    "matrix_target_index_distance marker_target_gap match_type "
    "matrix_marker_intervening marker_target_intervening matrix_left_context "
    "matrix_polarity_cue matrix_left_negation_cues sentence_negation_cues "
    "modality_cues conditional_or_embedding_cues question_cue quotation_cue "
    "intervening_boundary_cues candidate_count_for_mention "
    "distinct_matrices_for_mention label evidence_indices evidence_words review_status"
).split()
RULES = {
    "forms": FORMS,
    "matching": "Casefold full source tokens. Enumerate every pair with matrix_index < "
    "marker_index < trigger_start in the same sentence, using the marker for that form. "
    "Strict requires matrix_index + 1 == marker_index and marker_index + 1 == "
    "trigger_start. All other eligible pairs are broad. No maximum gap or clause filter.",
    "deduplication": "One row per (split, document_id, mention_id, matrix_index, "
    "marker_index). Repeated input mention IDs within a document are an input error.",
    "alignment": "Offsets are zero-based and end-exclusive. Reconstruct exact marked "
    "text from source tokens. verified_offsets_and_markers describes structural "
    "alignment only. Syntactic attachment and target granularity remain pending.",
    "cues": "Matrix polarity is a surface cue: report negation in up to four preceding "
    "tokens, stopping at the nearest standalone boundary punctuation. Sentence-wide "
    "negation, modal, conditional/embedding, question and quotation cues are separately "
    "recorded. Cues do not establish scope. List-valued CSV columns contain JSON arrays.",
    "evidence": "Copy processed evidence indices and recover their exact token strings "
    "from the same sentence. Empty lists reflect the processed representation.",
    "labels": "Preliminary candidate-level statistics only. Labels do not affect "
    "retrieval. Multiple hits for one mention can contribute multiple candidate rows.",
    "counting": "Mention IDs are paired with document IDs. Mention and document totals "
    "are independently deduplicated within each reported category and can overlap "
    "across constructions and match types.",
}
LIMITATIONS = [
    "Both match types can link an unrelated event, cross a clause boundary, or match "
    "a nonverbal form or an unrelated to/in. Broad deliberately retains these pairs.",
    "The rule can miss complements with post-target cues, across sentences, without "
    "an overt separate to/in token, or with a matrix form outside the listed inventory.",
    "Cue lists and the four-token polarity window can miss negation, quotation, modality "
    "or conditionals and can flag material outside the matrix scope.",
    "Processed evidence is sentence-aligned and filtered upstream. Empty processed "
    "evidence does not establish that the raw document had no evidence annotation. "
    "Raw documents were not joined for this extraction.",
]


def negation_cues(tokens):
    return [token for token in tokens if token.casefold() in NEGATION
            or token.casefold().endswith(("n't", "n’t"))]


def find_pairs(tokens, start):
    prefix = [token.casefold() for token in tokens[:start]]
    for matrix_index, form in enumerate(prefix):
        if form in FORM_LOOKUP:
            lemma, marker = FORM_LOOKUP[form]
            for marker_index in range(matrix_index + 1, start):
                if prefix[marker_index] == marker:
                    kind = "strict" if matrix_index == start - 2 else "broad"
                    yield lemma, matrix_index, marker_index, kind


def extract(row, split, line):
    location = f"{split}:{line}"
    for key in ("document_id", "mention_id"):
        value = row[key]
        if type(value) not in (str, int) or not str(value).strip():
            raise ValueError(f"{location}: invalid {key}")
    tokens, start, end = (row[k] for k in ("tokens", "trigger_start", "trigger_end"))
    indices = row["evidence_indices"]
    if (row["label"] not in LABELS or type(row["sentence_id"]) is not int
            or row["sentence_id"] < 0 or not isinstance(tokens, list)
            or any(not isinstance(token, str) for token in tokens)
            or type(start) is not int or type(end) is not int
            or not 0 <= start < end <= len(tokens) or not isinstance(row["text"], str)
            or not isinstance(indices, list)
            or any(type(i) is not int or not 0 <= i < len(tokens) for i in indices)):
        raise ValueError(f"{location}: invalid processed mention fields")
    pairs = list(find_pairs(tokens, start))
    if not pairs:
        return []

    marked = tokens[:start] + ["<EVT>"] + tokens[start:end] + ["</EVT>"] + tokens[end:]
    if {"<EVT>", "</EVT>"}.intersection(tokens) or " ".join(marked) != row["text"]:
        raise ValueError(f"{location}: inconsistent target markers/offsets")

    shared = {key: row[key] for key in (
        "document_id", "mention_id", "sentence_id", "trigger_start", "trigger_end", "label"
    )}
    shared.update(
        source_split=split, source_line=line, source_text=" ".join(tokens),
        marked_text=row["text"], target_tokens=tokens[start:end],
        target_alignment="verified_offsets_and_markers",
        sentence_negation_cues=negation_cues(tokens),
        modality_cues=[token for token in tokens if token.casefold() in MODALS],
        conditional_or_embedding_cues=[token for token in tokens
                                      if token.casefold() in CONDITIONAL],
        question_cue=any("?" in token for token in tokens),
        quotation_cue=any(token in QUOTE or any(c in token for c in '"“”')
                          for token in tokens),
        candidate_count_for_mention=len(pairs),
        distinct_matrices_for_mention=len({pair[1] for pair in pairs}),
        evidence_indices=indices, evidence_words=[tokens[i] for i in indices],
        review_status="pending",
    )
    hits = []
    for lemma, matrix, marker, kind in pairs:
        left = tokens[max(0, matrix - 4):matrix]
        left_start = max((i + 1 for i, t in enumerate(left) if t in BOUNDARY), default=0)
        local_negation = negation_cues(left[left_start:])
        hits.append(dict(
            shared, construction=lemma, matrix_form=tokens[matrix], matrix_index=matrix,
            complement_marker=tokens[marker], marker_index=marker,
            matrix_target_index_distance=start - matrix, marker_target_gap=start - marker - 1,
            match_type=kind, matrix_marker_intervening=tokens[matrix + 1:marker],
            marker_target_intervening=tokens[marker + 1:start], matrix_left_context=left,
            matrix_polarity_cue=(
                "preceding_negation_cue" if local_negation else "no_preceding_negation_cue"
            ),
            matrix_left_negation_cues=local_negation,
            intervening_boundary_cues=[
                token for token in tokens[matrix + 1:start] if token in BOUNDARY
            ],
        ))
    return hits


def synthetic_tests():
    def fixture(sentence, target):
        words = sentence.split()
        start = words.index(target)
        return dict(
            document_id="fixture", mention_id="event", sentence_id=0, tokens=words,
            trigger_start=start, trigger_end=start + 1, label="PS+", evidence_indices=[0],
            text=" ".join(words[:start] + ["<EVT>", target, "</EVT>"] + words[start + 1:]),
        )

    passed = []
    for lemma, (marker, forms) in FORMS.items():
        for form in forms:
            rows = extract(fixture(f"They {form.upper()} {marker} speak .", "speak"), "train", 1)
            assert [(r["construction"], r["match_type"]) for r in rows] == [(lemma, "strict")]
            assert rows[0]["label"] == "PS+" and rows[0]["evidence_words"] == ["They"]
            assert rows[0]["review_status"] == "pending"
            passed.append(f"casefolded strict form: {form}")

    cases = [
        ("matrix itself marked", "They managed to leave .", "managed", [], {}),
        ("marker after target", "They tried talking to him .", "talking", [], {}),
        ("wrong marker", "They succeeded to enter .", "enter", [], {}),
        ("unrelated target retained", "They tried to leave ; she spoke .", "spoke",
         ["broad"], {"intervening_boundary_cues": [";"]}),
        ("passive material", "They failed to be heard .", "heard",
         ["broad"], {"marker_target_intervening": ["be"]}),
        ("intervening adverb", "They managed somehow to leave .", "leave",
         ["broad"], {"matrix_marker_intervening": ["somehow"]}),
        ("negated matrix", "They did not manage to leave .", "leave",
         ["strict"], {"matrix_left_negation_cues": ["not"]}),
        ("negation in separate clause", "Not yet ; they managed to leave .", "leave",
         ["strict"], {"matrix_left_negation_cues": [], "sentence_negation_cues": ["Not"]}),
        ("multiple matrices and markers", "They tried to manage to leave .", "leave",
         ["broad", "broad", "strict"], {"distinct_matrices_for_mention": 2,
                                        "candidate_count_for_mention": 3}),
        ("ambiguous context cues", 'If " they could try to leave " ?', "leave",
         ["strict"], {"quotation_cue": True, "question_cue": True,
                      "conditional_or_embedding_cues": ["If"], "modality_cues": ["could"]}),
    ]
    for name, sentence, target, kinds, expected in cases:
        hits = extract(fixture(sentence, target), "dev", 1)
        assert [r["match_type"] for r in hits] == kinds, name
        for hit in hits:
            assert all(hit[k] == v for k, v in expected.items()), name
        passed.append(name)

    bad = fixture("They managed to leave .", "leave")
    bad["text"] = "They managed to leave ."
    try:
        extract(bad, "train", 1)
    except ValueError as error:
        assert "inconsistent target markers" in str(error)
    else:
        raise AssertionError("Malformed target markers were accepted")
    return passed + ["malformed target markers rejected"]


def scan_split(split):
    path = Path("data/processed") / f"{split}.jsonl"
    digest = hashlib.sha256()
    mentions, documents, labels = set(), set(), Counter()
    hits = []
    with path.open("rb") as source:
        for line, raw in enumerate(source, 1):
            digest.update(raw)
            try:
                row = json.loads(raw)
                matches = extract(row, split, line)
                doc, mention = row["document_id"], row["mention_id"]
                if (doc, mention) in mentions:
                    raise ValueError("duplicate document/mention ID")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line}: {error}") from error
            mentions.add((doc, mention))
            documents.add(doc)
            labels[row["label"]] += 1
            hits.extend(matches)
    return hits, dict(path=path.as_posix(), sha256=digest.hexdigest(),
                      mentions=len(mentions), documents=len(documents),
                      corpus_labels={label: labels[label] for label in LABELS})


def counts(hits):
    labels = Counter(row["label"] for row in hits)
    return {
        "candidate_rows": len(hits),
        "unique_mentions": len({(r["document_id"], r["mention_id"]) for r in hits}),
        "unique_documents": len({r["document_id"] for r in hits}),
        "preliminary_candidate_level_labels": {label: labels[label] for label in LABELS},
    }


def summarize(hits, corpus):
    categories = {}
    for name in ("all", *FORMS):
        rows = hits if name == "all" else [r for r in hits if r["construction"] == name]
        categories[name] = {
            "all": counts(rows),
            **{kind: counts([r for r in rows if r["match_type"] == kind])
               for kind in ("strict", "broad")},
        }
    multiplicity = Counter((r["document_id"], r["mention_id"]) for r in hits)
    return {
        "corpus": corpus,
        "counts": categories,
        "mentions_with_multiple_candidate_pairs": sum(n > 1 for n in multiplicity.values()),
        "mentions_with_multiple_matrix_positions": len({
            (r["document_id"], r["mention_id"]) for r in hits
            if r["distinct_matrices_for_mention"] > 1
        }),
        "broad_candidate_rows_with_intervening_punctuation": sum(
            r["match_type"] == "broad" and bool(r["intervening_boundary_cues"]) for r in hits
        ),
    }


def write_outputs(hits, summary):
    OUTPUT.mkdir(exist_ok=False)
    with (OUTPUT / "candidates.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        for row in hits:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
                             for k, v in row.items()})
    with (OUTPUT / "extraction_summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
        file.write("\n")
    lines = [
        "# C+01 Stage A run notes\n",
        "All rows are pending linguistic review. Raw labels in the summary are "
        "**preliminary candidate-level statistics**. No model scoring or linguistic "
        "adjudication was performed.\n",
        "## Execution\n",
        f"Python {summary['python_version']}. Synthetic fixtures passed before corpus access "
        f"({len(summary['synthetic_tests_passed'])} named cases).\n",
        "```powershell", *summary["commands"], "```\n",
        "## Corpus and counts\n",
        "| Split | Construction | Strict | Broad | Candidate rows | Unique mentions | Unique documents |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for split, result in summary["splits"].items():
        for name, breakdown in result["counts"].items():
            total = breakdown["all"]
            lines.append(f"| {split} | {name} | {breakdown['strict']['candidate_rows']} "
                         f"| {breakdown['broad']['candidate_rows']} | {total['candidate_rows']} "
                         f"| {total['unique_mentions']} | {total['unique_documents']} |")
    lines.append("")
    for split, result in summary["splits"].items():
        corpus = result["corpus"]
        lines.append(f"- {split} scanned {corpus['mentions']:,} mentions in "
                     f"{corpus['documents']:,} documents from `{corpus['path']}`. "
                     f"SHA-256 `{corpus['sha256']}`.")
    lines.extend(["", "## Matching", "", *(f"- {RULES[key]}" for key in RULES if key != "forms"),
                  "", "## Limitations", "", *(f"- {item}" for item in LIMITATIONS)])
    with (OUTPUT / "run_notes.md").open("x", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run synthetic cases only.")
    args = parser.parse_args()
    if not args.self_test and OUTPUT.exists():
        parser.error(f"refusing to overwrite {OUTPUT}")
    passed = synthetic_tests()
    print(f"Synthetic cases passed: {len(passed)}")
    if args.self_test:
        return
    summary = {
        "stage": "C+01 Stage A candidate extraction",
        "python_version": sys.version.split()[0],
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "commands": [
            r".\.venv\Scripts\python.exe -B src/cplus01_extract.py --self-test",
            r".\.venv\Scripts\python.exe -B src/cplus01_extract.py",
        ],
        "synthetic_tests_passed": passed,
        "rules": RULES,
        "limitations": LIMITATIONS,
        "splits": {},
    }
    candidates = []
    for split in SPLITS:
        hits, corpus = scan_split(split)
        print(f"{split}: {corpus['mentions']} corpus mentions, {len(hits)} candidate rows")
        summary["splits"][split] = summarize(hits, corpus)
        candidates.extend(hits)
    write_outputs(candidates, summary)
    print(f"Saved {OUTPUT.as_posix()}")


if __name__ == "__main__":
    main()
