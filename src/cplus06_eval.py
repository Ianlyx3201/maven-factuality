"""Run the frozen C+06 new-source replication in one scoring pass."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
from statistics import mean

import cplus02_eval as order
import cplus03_eval as matrix
import cplus04_eval as lex

DATA = Path("outputs/cplus06_v3")
OUT = Path("outputs/cplus06_results_v1")
COMMAND = r".\.venv\Scripts\python.exe -B src/cplus06_eval.py"
LOCK = {"lexical": "c0c31aa357c7a510cfc626a0a1c43170a760a5d9e6ac14fe1529ce439e17061c",
        "scope": "049f17a8b93d009cef92cc483d9370d5f0006fc3ab468fac346d97e0679d8240"}
ARCHIVES = {k:Path("outputs",p,"summary.json") for k,p in (
    ("C_v2","extension_c_v2"),("Cplus04","cplus04_results_v1"),
    ("Cplus03","cplus03_results_v1"),("Cplus02","cplus02_results_v1"))}
require = lex.require


def parts(rows):
    mg = {r["group_id"] for r in rows if r["pool"]=="lexical" and r["condition"]=="NOT_FAILED"}
    rg = {r["group_id"] for r in rows if r["pool"]=="scope" and r["clause_order"]=="reversed"}
    return dict(
        lexical=[r for r in rows if r["pool"]=="lexical" and r["condition"] in lex.CONDITIONS],
        matrix=[r for r in rows if r["group_id"] in mg and r["condition"] in matrix.CONDITIONS],
        scope=[r for r in rows if r["pool"]=="scope" and r["clause_order"]=="original"],
        reversal=[r for r in rows if r["group_id"] in rg],
    )


def scope_cue_fields(row):
    text=row["text"]
    first,_,_=order.split_clauses(text)
    words=text.split()
    anchor=words.index("<EVT>")
    source=[t for t in words if t not in {"<EVT>","</EVT>"}]
    boundary=len([t for t in first.split() if t not in {"<EVT>","</EVT>"}])
    row.update(target_anchor_source_token_index=anchor,source_token_count_excluding_markers=len(source))
    for name in ("target","non_target"):
        before=(name=="target")==(row["clause_order"]=="original")
        hits=[i for i,t in enumerate(source) if t=="not" and (i<boundary)==before]
        require(len(hits)==row[f"{name}_negation"], f"Negation count mismatch: {row['group_id']}")
        if hits:
            i=hits[0]; d=i-anchor
            values=(str(i),str(d),str(abs(d)),"before" if d<0 else "after")
        else:
            values=("",)*4
        for suffix,value in zip(("source_token_index","signed_distance","absolute_distance","relative_position"),values,strict=True):
            row[f"{name}_not_{suffix}"]=value
    order.cue_spans(row)


def preflight():
    recorded=json.loads((DATA/"validation_summary.json").read_text(encoding="utf-8"))
    for path,h in {**recorded["input_sha256"],**recorded["historical_sha256"]}.items():
        require(lex.sha(Path(path))==h,f"Input drift: {path}")
    for name,h in recorded["artifact_sha256"].items():
        require(lex.sha(DATA/name)==h,f"v3 file drift: {name}")
    sources={};rows=[];archive=[]
    for pool,h in LOCK.items():
        path=DATA/f"{pool}_contrasts.csv"
        require(lex.sha(path)==h,f"Approved dataset hash drift: {pool}")
        for r in lex.read_csv(path):
            archive.append(r)
            key=r["document_id"],r["mention_id"]
            require(sources.setdefault(key,r["source_text"])==r["source_text"],"Inconsistent source text")
            if r["analysis_eligible"]=="True":
                rows.append(r)
    require(len(archive)==320 and len(rows)==len({r["text"] for r in rows})==224,"Invalid row count")
    require(Counter(r["proposed_label"] for r in rows)=={"CT+":112,"CT-":98,"":14},"Unexpected label totals")
    seen=set()
    with lex.VALID.open(encoding="utf-8") as f:
        for line in f:
            r=json.loads(line);key=r["document_id"],r["mention_id"]
            if key in sources:
                a,b,t=r["trigger_start"],r["trigger_end"],r["tokens"]
                rebuilt=" ".join(t[:a]+["<EVT>"]+t[a:b]+["</EVT>"]+t[b:])
                require(key not in seen and r["label"]=="CT+" and rebuilt==r["text"]==sources[key],
                        f"Source mismatch: {key}")
                seen.add(key)
    require(seen==sources.keys(),"Missing archived source")
    for r in rows:
        r["expected_label"]=r["proposed_label"]
        lex.validate_text(r["text"])
        require(not set(r["text"])&{"?",chr(65533)},"Damaged Unicode in stimulus")
        if r["pool"]=="scope":
            t,n=order.CONDITIONS[r["condition"]]
            require(r["expected_label"]==("CT-" if t else "CT+"),"Scope label mismatch")
            r.update(target_negation=t,non_target_negation=n)
            scope_cue_fields(r)
        else:
            require(r["expected_label"]==(lex.CONDITIONS|matrix.CONDITIONS)[r["condition"]],"Lexical label mismatch")
    analyses=parts(rows)
    for key,items in analyses.items():
        by=defaultdict(set)
        for r in items:
            cell=r["clause_order"],r["condition"]
            require(cell not in by[r["group_id"]],"Duplicate analysis cell")
            by[r["group_id"]].add(cell)
        conditions={"lexical":lex.CONDITIONS,"matrix":matrix.CONDITIONS}.get(key,order.CONDITIONS)
        orders=("standalone",) if key in ("lexical","matrix") else ("original",) if key=="scope" else order.ORDERS
        require(sorted(by)==recorded["proposed_group_ids"][key]
                and all(cells=={(z,c) for z in orders for c in conditions} for cells in by.values()),
                f"Membership or completeness mismatch: {key}")
    paired={(r["group_id"],r["condition"],r["clause_order"]):r["text"] for r in analyses["reversal"]}
    def decap(t):return t[0].casefold()+t[1:]
    for g,c,z in paired:
        if z=="original":
            left,sep,right=order.split_clauses(paired[g,c,z])
            a,s,b=order.split_clauses(paired[g,c,"reversed"])
            require(sep==s and decap(a)==decap(right) and decap(b)==decap(left),f"Clause swap mismatch: {g}/{c}")
    ids=[{(r["document_id"],r["mention_id"]) for r in analyses[p]} for p in ("lexical","scope")]
    docs=[{d for d,m in t} for t in ids]
    require(len(ids[0]&ids[1])==len(docs[0]&docs[1])==6 and len(ids[0]|ids[1])==len(docs[0]|docs[1])==25,
            "Cross-pool source identity mismatch")
    return rows,recorded


def original_scope(rows):
    groups=defaultdict(dict)
    for r in rows:groups[r["group_id"]][r["condition"]]=r
    results=[]
    for group,cells in groups.items():
        effects,scores=order.scope_metrics(cells)
        first=cells["T0N0"]
        result=dict(group_id=group,document_id=first["document_id"],mention_id=first["mention_id"],
                    **effects,four_way=int(all(r["correct"] for r in cells.values())))
        for t in (0,1):
            result[f"invariance_T{t}"]=int(cells[f"T{t}N0"]["predicted_label"]==cells[f"T{t}N1"]["predicted_label"])
        for condition,r in cells.items():
            result[f"{condition}_S"]=scores[condition]
            result.update({f"{condition}_{k}":r[k] for k in ("correct","predicted_label","expected_label",*lex.PROBS.values())})
        results.append(result)
    n=len(results)
    vectors={k:[r[k] for r in results] for k in order.SCOPE}
    draws={k:[] for k in vectors}
    rng=random.Random(lex.SEED)
    for _ in range(lex.DRAWS):
        idx=[rng.randrange(n) for _ in results]
        for k,v in vectors.items():draws[k].append(sum(v[i] for i in idx)/n)
    effects={}
    for k,v in vectors.items():
        samples=sorted(draws[k])
        effects[k]=dict(mean=mean(v),ci95=[lex.percentile(samples,p) for p in (.025,.975)],
                        positive=lex.proportion(sum(x>0 for x in v),n),negative=lex.proportion(sum(x<0 for x in v),n),
                        ties=sum(x==0 for x in v))
    conditions={}
    for c in order.CONDITIONS:
        sub=[r for r in rows if r["condition"]==c]
        counts=Counter(r["predicted_label"] for r in sub)
        conditions[c]=dict(accuracy=lex.proportion(sum(r["correct"] for r in sub),n),
                           mean_probability={l:mean(r[p] for r in sub) for l,p in lex.PROBS.items()},
                           argmax_counts={l:counts[l] for l in lex.LABELS},
                           argmax_shares={l:counts[l]/n for l in lex.LABELS})
    return results,dict(n_contexts=n,group_ids=sorted(groups),scope=effects,conditions=conditions,
                        four_way_consistency=lex.proportion(sum(r["four_way"] for r in results),n),
                        non_target_invariance={f"T{t}":lex.proportion(sum(r[f"invariance_T{t}"] for r in results),n)
                                               for t in (0,1)})


def tests():
    result={k:mod.self_test() for k,mod in (("lexical",lex),("matrix",matrix),("reversal",order))}
    fixture=[]
    for c,(t,n) in order.CONDITIONS.items():
        label="CT-" if t else "CT+"
        fixture.append(dict(group_id="x",document_id="x",mention_id="x",condition=c,expected_label=label,
                            predicted_label=label,correct=1,p_ct_plus=1-t,p_ct_minus=t,p_ps_plus=0,p_ps_minus=0,p_uu=0))
    _,s=original_scope(fixture)
    require(s["scope"]["A"]["ci95"]==[2,2] and s["scope"]["B"]["mean"]==0 and
            s["four_way_consistency"]["count"]==1,"Original-only scope fixture")
    result["scope"]=["original-only factorial, bootstrap and four-way consistency"]
    return result


def frozen_protocol(recorded):
    draft=(DATA/"protocol.md").read_text(encoding="ascii")
    stats=draft[draft.index("## Dataset L"):draft.index("## Approval gate")]
    ids="\n".join(f"- {key}: "+", ".join(v) for key,v in recorded["proposed_group_ids"].items())
    hashes="\n".join(f"- {p}_contrasts.csv SHA-256: {h}" for p,h in LOCK.items())
    return f"""# C+06 frozen Stage B protocol

The researcher approved the revised stimuli, exact eligibility, and CUDA scoring
after independent computational and linguistic review. Linguistic review is
researcher-approved AI-assisted review. Independent human annotation and
inter-annotator agreement were not established.

{hashes}

Approved memberships:
{ids}

Use exactly 224 distinct approved inputs (108 L, 116 S), with 112 CT+, 98 CT-
and 14 unlabeled TRIED. Retain all 320 historical rows. Six documents and six
mentions are shared across pools, leaving 25 distinct documents and mentions.

{stats}## Scoring and interpretation

Use the original tokenizer and frozen epoch-2 models/roberta-full-v1 on CUDA,
batch size 16, maximum length 192, model.eval(), inference mode and
masking.predict_probs. One pass in table order. Reuse overlapping conditions.
Validate hashes, sources, membership, markers, Unicode, label IDs and lengths.
Record exact lexical-span offset alignment of scope cues, in first-subword
index differences including special tokens and markers in the input.

Report both effect directions and ties. Report P(CT+) + P(PS+) descriptively
for matrix cells. Compare original versus reversed on only the 12 matched
groups, separately from the 17-context original scope analysis. Compare
descriptively with C3, C+04, C+03, C2 and C+02, keeping estimates separate.
These are new-source contexts in Official Validation with the same model.
Do not infer independent-model or independent-dataset replication, equivalence,
distance-independent scope, or training causation.
"""


def csv_output(name,rows):
    with (OUT/name).open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def json_output(name,data):
    with (OUT/name).open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


def compare(analysis,rows):
    archived={k:json.loads(p.read_text(encoding="utf-8")) for k,p in ARCHIVES.items()}
    pairs=defaultdict(dict)
    for r in rows:
        if r["pool"]=="lexical" and r["condition"] in ("MANAGED","FAILED"):
            pairs[r["group_id"]][r["condition"]]=r
    changes=[(c["MANAGED"]["p_ct_plus"]-c["MANAGED"]["p_ct_minus"])
             -(c["FAILED"]["p_ct_plus"]-c["FAILED"]["p_ct_minus"]) for c in pairs.values()]
    return dict(
        interpretation="Descriptive comparisons, with original and new-source estimates kept separate.",
        C3=dict(archived=archived["C_v2"]["C3"],new_source=dict(
            n_contexts=len(changes),mean_polarity_shift=mean(changes),
            direction=lex.proportion(sum(x>0 for x in changes),len(changes)),
            contrast_consistency=lex.proportion(sum(all(r["correct"] for r in c.values()) for c in pairs.values()),len(changes)),
            accuracy={k:analysis["lexical"]["conditions"][k]["accuracy"] for k in ("MANAGED","FAILED")})),
        C2=dict(archived=archived["C_v2"]["C2"],new_source=analysis["scope"]),
        **{a:dict(archived=archived[a]["full_set"],new_source=analysis[b])
           for a,b in (("Cplus04","lexical"),("Cplus03","matrix"),("Cplus02","reversal"))})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    synthetic=tests()
    print("Synthetic checks passed:",sum(map(len,synthetic.values())),flush=True)
    if args.self_test:return
    require(not OUT.exists(),f"Refusing to overwrite {OUT}")
    rows,recorded=preflight()
    protocol=frozen_protocol(recorded)
    protocol.encode("ascii")
    files=[*DATA.glob("*"),*ARCHIVES.values(),lex.VALID,lex.CHECKPOINT/"config.json",
           lex.CHECKPOINT/"tokenizer.json",*(Path(__file__).with_name(p) for p in
           ("cplus04_eval.py","cplus03_eval.py","cplus02_eval.py","masking.py"))]
    inputs={p.as_posix():lex.sha(p) for p in files}
    import torch
    import transformers
    from masking import predict_probs
    from transformers import AutoConfig,AutoTokenizer,AutoModelForSequenceClassification
    require(torch.cuda.is_available(),"CUDA unavailable")
    lex.validate_mapping(AutoConfig.from_pretrained(lex.CHECKPOINT,local_files_only=True))
    tokenizer=AutoTokenizer.from_pretrained(lex.CHECKPOINT,local_files_only=True)
    lengths=lex.token_lengths(tokenizer,rows)
    idx=[i for i,r in enumerate(rows) if r["pool"]=="scope"]
    order.tokenizer_cues(tokenizer,[rows[i] for i in idx],[lengths[i] for i in idx])
    print(f"Preflight passed: {len(rows)} inputs, token lengths {min(lengths)}-{max(lengths)}",flush=True)
    OUT.mkdir(exist_ok=False)
    with (OUT/"protocol_frozen.md").open("x",encoding="ascii") as f:f.write(protocol)
    device=torch.device("cuda")
    model=AutoModelForSequenceClassification.from_pretrained(lex.CHECKPOINT,local_files_only=True)
    lex.validate_mapping(model.config)
    model.to(device).eval()
    with torch.inference_mode():
        vectors=predict_probs([r["text"] for r in rows],tokenizer,model,device,lex.BATCH_SIZE,lex.MAX_LENGTH)
    scored=lex.score_rows(rows,vectors,lengths)
    csv_output("predictions.csv",scored)
    sample=parts(scored)
    lg=lex.context_metrics(sample["lexical"]);mg=matrix.context_metrics(sample["matrix"])
    sg,scope=original_scope(sample["scope"]);rg=order.grouped_metrics(sample["reversal"])
    for key,groups in (("lexical",lg),("matrix",mg),("scope",sg),("reversal",rg)):
        csv_output(key+"_group_metrics.csv",groups)
    lexical=lex.summarize(sample["lexical"],lg)
    mat=matrix.summarize(sample["matrix"],mg)
    for effects,groups in ((lexical["paired_effects"],lg),(mat["effects"],mg)):
        for k,stats in effects.items():
            stats["negative"]=lex.proportion(sum(r[k]<0 for r in groups),len(groups))
    mat["positive_class_probability"]={c:r["mean_probability"]["CT+"]+r["mean_probability"]["PS+"]
                                        for c,r in mat["conditions"].items()}
    analysis=dict(lexical=lexical,matrix=mat,scope=scope,reversal=order.summarize(sample["reversal"],rg))
    json_output("replication_comparison.json",compare(analysis,scored))
    summary=dict(analyses=analysis,input_hashes=inputs,script_sha256=lex.sha(Path(__file__)),
        output_hashes={p.name:lex.sha(p) for p in sorted(OUT.iterdir())},membership=recorded["proposed_group_ids"],
        label2id=lex.LABEL2ID,checkpoint=lex.CHECKPOINT.as_posix(),device=torch.cuda.get_device_name(0),
        torch=torch.__version__,transformers=transformers.__version__,batch_size=lex.BATCH_SIZE,
        max_length=lex.MAX_LENGTH,token_length_range=[min(lengths),max(lengths)],scored_inputs=len(scored),
        analysis_rows={k:len(v) for k,v in sample.items()},label_counts=dict(Counter(r["expected_label"] or "unlabeled" for r in scored)),
        tokenizer_cue_alignment_rows=len(idx),bootstrap_draws=lex.DRAWS,bootstrap_seed=lex.SEED,synthetic_checks=synthetic,
        cross_pool_exact_mention_overlap=6,cross_pool_document_overlap=6,distinct_documents_and_mentions=25,
        review="researcher-approved AI-assisted linguistic review")
    json_output("summary.json",summary)
    with (OUT/"run_notes.md").open("x",encoding="utf-8") as f:
        f.write("\n".join(["# C+06 frozen replication run notes","",COMMAND+" --self-test",COMMAND,"",
            "All synthetic checks passed. One CUDA scoring run used 224 approved inputs. "
            "Preflight checked candidate and historical hashes, source IDs, membership, labels, markers, Unicode, "
            f"token lengths {min(lengths)}-{max(lengths)} and scope cue offsets for 116 inputs.",
            "Compare new-source contexts within one corpus and one unchanged model. Six mentions and documents "
            "overlap between the two analysis pools. Historical outputs were read for descriptive comparison only.",
            "",f"Summary SHA-256: {lex.sha(OUT/'summary.json')}",""]))
    print(f"Saved {len(scored)} predictions; analysis rows {summary['analysis_rows']}",flush=True)


if __name__=="__main__":
    main()
