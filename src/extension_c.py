"""Run the frozen Extension C v2 contrast set without training or data selection.

From the repository root: python src/extension_c.py
Use --check-only for validation without loading model weights or scoring.
"""
import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

DATA = Path('outputs/extension_c_contrasts_final_v2.csv')
SOURCE = Path('data/processed/valid.jsonl')
CHECKPOINT = Path('models/roberta-full-v1')
OUTPUT = Path('outputs/extension_c_v2')
DATA_HASH = 'f89f6a94aa5603d961e8fb38df86762710b2f7126aa7822a777752a1863d4ba9'
LABELS = ('CT+', 'CT-', 'PS+', 'PS-', 'Uu')
FACTORIAL = ('T0N0', 'T1N0', 'T0N1', 'T1N1')
IMPLICATIVE = ('MANAGED', 'FAILED')
EXPECTED = dict(zip(FACTORIAL + IMPLICATIVE, ('CT+', 'CT-', 'CT+', 'CT-', 'CT+', 'CT-')))
PROB_COL = dict(zip(LABELS, ('p_ct_plus', 'p_ct_minus', 'p_ps_plus', 'p_ps_minus', 'p_uu')))
MAX_LENGTH = 192
BOOTSTRAP = 10000
SEED = 42


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group_rows(rows):
    groups = defaultdict(dict)
    for r in rows:
        g, c = r['group_id'], r['condition']
        require(c not in groups[g], f'Duplicate condition: {g}/{c}')
        groups[g][c] = r
    return dict(groups)


def validate_dataset(path=DATA, source=SOURCE):
    require(sha256(path) == DATA_HASH, 'Frozen contrast CSV SHA-256 mismatch.')
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 112, 'Expected 112 rows.')
    require(len({r['text'] for r in rows}) == len(rows), 'Duplicate text.')
    groups = group_rows(rows)
    expected_groups = {f'C{i:02d}' for i in range(1, 25)} - {'C08', 'C10', 'C19'}
    require(set(groups) == expected_groups, 'Unexpected group IDs.')
    docs = set()
    source_keys = {}
    n_c3 = 0
    for g, variants in groups.items():
        conditions = set(variants)
        require(conditions in (set(FACTORIAL), set(FACTORIAL + IMPLICATIVE)), f'Incomplete conditions: {g}')
        n_c3 += int('MANAGED' in variants)
        identity = {(r['document_id'], r['mention_id'], r['source_sentence']) for r in variants.values()}
        require(len(identity) == 1, f'Inconsistent source identity: {g}')
        doc, mention, sentence = next(iter(identity))
        require(doc and mention and sentence and doc not in docs, f'Invalid/reused source: {g}')
        docs.add(doc)
        source_keys[(doc, mention)] = sentence
        for c, r in variants.items():
            require(r['expected_label'] == EXPECTED[c], f'Label mismatch: {g}/{c}')
            words = r['text'].split()
            require(words.count('<EVT>') == words.count('</EVT>') == 1, f'Marker count: {g}/{c}')
            start, end = words.index('<EVT>'), words.index('</EVT>')
            require(end == start + 2 and words[start + 1].isalpha(), f'Target span: {g}/{c}')
            if c in FACTORIAL:
                require((r['target_negation'], r['non_target_negation']) == (c[1], c[3]), f'Factor mismatch: {g}/{c}')
            else:
                require(not r['target_negation'] and not r['non_target_negation'], f'Unexpected factors: {g}/{c}')
    require(n_c3 == 14, 'Expected 14 C3 groups.')
    # Confirm the frozen source IDs and source sentences against the actual local validation split.
    found = set()
    with source.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (str(r['document_id']), str(r['mention_id']))
            if key in source_keys:
                require(key not in found, f'Duplicate source key: {key}')
                require(r['label'] == 'CT+' and r['text'] == source_keys[key], f'Source mismatch: {key}')
                found.add(key)
    require(found == set(source_keys), 'Some source mentions are missing from processed valid.')
    return rows


def check_tokenizer(tokenizer, rows):
    markers = ('<EVT>', '</EVT>')
    added = tokenizer.get_added_vocab()
    require(all(m in added and m in tokenizer.all_special_tokens for m in markers), 'Missing saved special markers.')
    start, end = (tokenizer.convert_tokens_to_ids(m) for m in markers)
    require(start != end and tokenizer.unk_token_id not in (start, end), 'Invalid marker IDs.')
    lengths = []
    for row in rows:
        ids = tokenizer.encode(row['text'], add_special_tokens=True, truncation=False)
        tag = f"{row['group_id']}/{row['condition']}"
        require(len(ids) <= MAX_LENGTH, f'Overlong input: {tag}')
        require(ids.count(start) == ids.count(end) == 1 and ids.index(end) > ids.index(start) + 1, f'Tokenized marker error: {tag}')
        lengths.append(len(ids))
    return lengths


def validate_mapping(config):
    mapping = {label: i for i, label in enumerate(LABELS)}
    require(config.num_labels == len(LABELS) and config.label2id == mapping, 'Unexpected checkpoint label2id.')
    require({int(k): v for k, v in config.id2label.items()} == {i: label for label, i in mapping.items()}, 'Unexpected checkpoint id2label.')
    return mapping


def score_rows(rows, probs, mapping, lengths):
    require(len(rows) == len(probs) == len(lengths), 'Inference row count mismatch.')
    result = []
    for row, p, length in zip(rows, probs, lengths):
        require(len(p) == 5 and all(math.isfinite(v) and 0 <= v <= 1 for v in p) and abs(sum(p) - 1) <= 1e-5, 'Invalid softmax probabilities.')
        predicted = LABELS[max(range(len(p)), key=p.__getitem__)]
        result.append({**row, 'token_length': length, **{col: p[mapping[label]] for label, col in PROB_COL.items()},
                       'predicted_label': predicted, 'correct': int(predicted == row['expected_label']),
                       'polarity': p[mapping['CT+']] - p[mapping['CT-']]})
    return result


def pair_metrics(positive, negative, prefix):
    delta = positive['polarity'] - negative['polarity']
    return {f'{prefix}_delta': delta, f'{prefix}_directional': int(delta > 0),
            f'{prefix}_consistent': int(positive['correct'] and negative['correct']),
            f'{prefix}_ct_minus_gain': negative['p_ct_minus'] - positive['p_ct_minus'],
            f'{prefix}_ct_plus_drop': positive['p_ct_plus'] - negative['p_ct_plus']}


def context_metrics(scored):
    results = []
    for g, variants in group_rows(scored).items():
        p00, p10, p01, p11 = (variants[c] for c in FACTORIAL)
        s00, s10, s01, s11 = (p['polarity'] for p in (p00, p10, p01, p11))
        a = ((s00 - s10) + (s01 - s11)) / 2
        b = (abs(s00 - s01) + abs(s10 - s11)) / 2
        d = a - b
        result = {'group_id': g, 'document_id': p00['document_id'], 'mention_id': p00['mention_id'],
                  **pair_metrics(p00, p10, 'c1'), 'c2_A': a, 'c2_B': b, 'c2_D_scope': d,
                  'c2_positive_D_scope': int(d > 0), 'c2_directional': int(a > 0),
                  'c2_consistent': int(all(variants[c]['correct'] for c in FACTORIAL)),
                  'c2_invariant_T0': int(p00['predicted_label'] == p01['predicted_label']),
                  'c2_invariant_T1': int(p10['predicted_label'] == p11['predicted_label'])}
        if 'MANAGED' in variants:
            result.update(pair_metrics(variants['MANAGED'], variants['FAILED'], 'c3'))
        results.append(result)
    return results


def percentile(sorted_values, q):
    pos = (len(sorted_values) - 1) * q
    low, high = math.floor(pos), math.ceil(pos)
    return sorted_values[low] + (pos - low) * (sorted_values[high] - sorted_values[low])


def continuous(rows, key):
    values = [r[key] for r in rows]
    rng = random.Random(SEED)
    # Each scalar is a complete-context statistic. Sample contexts, not variants.
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(BOOTSTRAP))
    return {'n': len(values), 'mean': mean(values), 'ci95': [percentile(draws, .025), percentile(draws, .975)]}


def rate(rows, key):
    n = len(rows)
    k = sum(r[key] for r in rows)
    return {'count': k, 'n': n, 'rate': k / n}


def summarize(scored, contexts):
    conditions = {c: rate([r for r in scored if r['condition'] == c], 'correct') for c in EXPECTED}
    def pair_summary(prefix, variants):
        subset = [r for r in contexts if f'{prefix}_delta' in r]
        return {'n_groups': len(subset), 'accuracy_by_condition': {c: conditions[c] for c in variants},
                'mean_polarity_shift': continuous(subset, f'{prefix}_delta'),
                'directional_accuracy': rate(subset, f'{prefix}_directional'),
                'contrast_consistency': rate(subset, f'{prefix}_consistent'),
                'mean_ct_minus_gain': mean(r[f'{prefix}_ct_minus_gain'] for r in subset),
                'mean_ct_plus_drop': mean(r[f'{prefix}_ct_plus_drop'] for r in subset)}
    c2 = {'n_groups': len(contexts), 'accuracy_by_condition': {c: conditions[c] for c in FACTORIAL},
          **{key: continuous(contexts, f'c2_{key}') for key in ('A', 'B', 'D_scope')},
          'positive_D_scope': rate(contexts, 'c2_positive_D_scope'),
          'directional_accuracy': rate(contexts, 'c2_directional'),
          'four_way_consistency': rate(contexts, 'c2_consistent'),
          'non_target_argmax_invariance_T0': rate(contexts, 'c2_invariant_T0'),
          'non_target_argmax_invariance_T1': rate(contexts, 'c2_invariant_T1')}
    c2['scope_point_estimate_criterion_met'] = c2['A']['mean'] > 0 and c2['D_scope']['mean'] > 0
    return {'n_inputs': len(scored), 'n_documents': len(contexts), 'bootstrap_draws': BOOTSTRAP, 'bootstrap_seed': SEED,
            'C1': pair_summary('c1', FACTORIAL[:2]), 'C2': c2, 'C3': pair_summary('c3', IMPLICATIVE)}


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true', help='Validate data and saved tokenizer/config without scoring.')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    require(args.batch_size > 0, 'Batch size must be positive.')
    if not args.check_only:
        require(not OUTPUT.exists(), f'{OUTPUT} already exists; refusing to overwrite results.')
    rows = validate_dataset()
    print(f'Frozen CSV and local source validation passed: {len(rows)} rows.', flush=True)
    import torch
    import transformers
    from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification
    from masking import predict_probs
    config = AutoConfig.from_pretrained(CHECKPOINT, local_files_only=True)
    mapping = validate_mapping(config)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
    lengths = check_tokenizer(tokenizer, rows)
    print(f'Checkpoint label/marker checks passed. Token lengths: {min(lengths)}-{max(lengths)} (limit {MAX_LENGTH}).', flush=True)
    if args.check_only:
        print('Check only: no model weights loaded, no predictions or output files produced.')
        return
    require(torch.cuda.is_available(), 'CUDA unavailable; stopping instead of silently using CPU.')
    device = torch.device('cuda')
    model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, local_files_only=True)
    require(validate_mapping(model.config) == mapping, 'Loaded model label mapping mismatch.')
    model.to(device).eval()
    print(f'Device: {torch.cuda.get_device_name(0)} | Checkpoint: {CHECKPOINT}', flush=True)
    probabilities = predict_probs([r['text'] for r in rows], tokenizer, model, device, args.batch_size, MAX_LENGTH)
    scored = score_rows(rows, probabilities, mapping, lengths)
    contexts = context_metrics(scored)
    summary = summarize(scored, contexts)
    summary.update({'dataset': str(DATA), 'dataset_sha256': DATA_HASH, 'checkpoint': str(CHECKPOINT),
                    'checkpoint_config_sha256': sha256(CHECKPOINT / 'config.json'), 'label2id': mapping,
                    'max_length': MAX_LENGTH, 'observed_max_token_length': max(lengths), 'batch_size': args.batch_size,
                    'torch_version': torch.__version__, 'transformers_version': transformers.__version__,
                    'device': torch.cuda.get_device_name(0)})
    OUTPUT.mkdir(parents=True, exist_ok=False)
    write_csv(OUTPUT / 'predictions.csv', scored)
    write_csv(OUTPUT / 'group_metrics.csv', contexts)
    with (OUTPUT / 'summary.json').open('x', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write('\n')
    for key in ('C1', 'C3'):
        part = summary[key]
        print(f"{key}: n={part['n_groups']} | mean shift={part['mean_polarity_shift']['mean']:.4f} | directional={part['directional_accuracy']['rate']:.4f} | consistency={part['contrast_consistency']['rate']:.4f}")
    c2 = summary['C2']
    print(f"C2: n={c2['n_groups']} | A={c2['A']['mean']:.4f} | B={c2['B']['mean']:.4f} | D_scope={c2['D_scope']['mean']:.4f} | four-way consistency={c2['four_way_consistency']['rate']:.4f}")
    print(f'Saved predictions, group metrics and summary to {OUTPUT}')


if __name__ == '__main__':
    main()
