"""Reproduce C+06 v1 draws and preview the bounded supplementary batch."""

import csv
import json
import random
from collections import defaultdict
from pathlib import Path


V1 = Path("outputs/cplus06_v1")
SOURCE = Path("data/processed/valid.jsonl")
BLOCK = set("was were is are be been being has have had did does do said says reported claimed suggested believed knew know thought seemed appeared became remained included contained consisted meant represented owned called named known based born located considered expected estimated recognized".split())
CUES = set("not never neither nor no if unless would could might may should must cannot".split())
INITIAL = set("he she they it his her their its this these that those there we i".split())
FRAMES = set("after before when while although because since despite during following".split())
FORMS = dict((past, (base, gerund)) for past, base, gerund in [
    ("accepted","accept","accepting"), ("advanced","advance","advancing"), ("announced","announce","announcing"),
    ("arrived","arrive","arriving"), ("arrested","arrest","arresting"), ("attacked","attack","attacking"),
    ("built","build","building"), ("captured","capture","capturing"), ("collected","collect","collecting"),
    ("completed","complete","completing"), ("conducted","conduct","conducting"),
    ("defeated","defeat","defeating"), ("delivered","deliver","delivering"), ("destroyed","destroy","destroying"),
    ("entered","enter","entering"), ("escaped","escape","escaping"), ("evacuated","evacuate","evacuating"),
    ("formed","form","forming"), ("gained","gain","gaining"), ("held","hold","holding"),
    ("invaded","invade","invading"), ("joined","join","joining"), ("launched","launch","launching"),
    ("led","lead","leading"), ("left","leave","leaving"), ("moved","move","moving"),
    ("obtained","obtain","obtaining"), ("opened","open","opening"), ("organized","organize","organizing"),
    ("paid","pay","paying"), ("played","play","playing"), ("published","publish","publishing"),
    ("reached","reach","reaching"), ("received","receive","receiving"), ("recorded","record","recording"),
    ("recaptured","recapture","recapturing"), ("reclaimed","reclaim","reclaiming"),
    ("recommenced","recommence","recommencing"), ("released","release","releasing"),
    ("removed","remove","removing"), ("repelled","repel","repelling"), ("rescued","rescue","rescuing"),
    ("retreated","retreat","retreating"), ("returned","return","returning"), ("ran","run","running"),
    ("saved","save","saving"), ("scattered","scatter","scattering"), ("scored","score","scoring"),
    ("secured","secure","securing"), ("seized","seize","seizing"), ("sent","send","sending"),
    ("signed","sign","signing"), ("started","start","starting"), ("stopped","stop","stopping"),
    ("surprised","surprise","surprising"), ("surrounded","surround","surrounding"),
    ("took","take","taking"), ("turned","turn","turning"), ("visited","visit","visiting"),
    ("won","win","winning"), ("withdrew","withdraw","withdrawing"),
    ("began","begin","beginning"), ("ended","end","ending"), ("covered","cover","covering"),
    ("concluded","conclude","concluding"), ("blamed","blame","blaming"),
])
SCOPE_ONLY = {"began", "ended", "moved", "turned", "started", "stopped"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def source_identity(row):
    return row["document_id"], row["mention_id"]


def recruit():
    old = {k:read(V1/f"{k}_candidates.csv") for k in ("lexical","scope")}
    old_log = {(r["pool"],r["draw_rank"]):r for r in read(V1/"screening_log.csv")}
    prior = {r["document_id"] for r in read(V1/"excluded_documents.csv")}
    if len(prior) != 103 or len(old_log) != 80:
        raise ValueError("Unexpected v1 source exclusion or screening count")
    doc_rows = defaultdict(list)
    buckets = {k:defaultdict(list) for k in old}
    with SOURCE.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            d = row["document_id"]
            doc_rows[d].append(row)
            t, a, b = row["tokens"], row["trigger_start"], row["trigger_end"]
            lo = [x.casefold() for x in t]
            if (d in prior or row["label"] != "CT+" or not 7 <= len(t) <= 32 or b != a+1
                    or a < 1 or not t[a].isalpha() or lo[a] in BLOCK
                    or not lo[a].endswith(("ed","t","d","n","w","e","g","k","ame","an","un"))
                    or set(lo) & CUES or any(x.endswith("n't") for x in lo)
                    or set(t) & {"?",";","``","''",'"'} or lo[0] in INITIAL):
                continue
            buckets["lexical"][d].append(row)
            if len(t) <= 27 and not set(lo[:a]) & FRAMES:
                buckets["scope"][d].append(row)
    rng = random.Random(42)
    orders = {}
    for k,n in (("lexical",50),("scope",30)):
        order = sorted(buckets[k])
        rng.shuffle(order)
        original = [rng.choice(sorted(buckets[k][d],key=lambda r:r["mention_id"])) for d in order[:n]]
        if list(map(source_identity,original)) != list(map(source_identity,old[k])):
            raise ValueError(f"Original {k} draws failed reconstruction")
        for saved, row in zip(old[k],original,strict=True):
            review = old_log[k,saved["draw_rank"]]
            if (row["text"] != saved["source_text"] or row["label"] != saved["label"]
                    or row["trigger_start"] != int(saved["trigger_start"])
                    or row["trigger_end"] != int(saved["trigger_end"])
                    or row["tokens"] != json.loads(saved["tokens"])
                    or row["evidence_indices"] != json.loads(saved["evidence_indices"])
                    or any(saved[f] != val for f,val in review.items())):
                raise ValueError(f"Original source or review mismatch: {source_identity(row)}")
        orders[k] = order
    # The supplementary procedure makes no further random draws. Both v1 pools
    # stay reserved during supplementation, including cross-pool historic draws.
    reviewed = {r["document_id"] for rows in old.values() for r in rows}
    extra = {k:[] for k in old}
    for k,order in orders.items():
        for position,d in enumerate(order,1):
            if d in reviewed:
                continue
            candidate_rows = sorted(buckets[k][d],key=lambda r:r["mention_id"])
            candidates = [r for r in candidate_rows if precise(r,k)]
            if candidates:
                extra[k].append((position,candidates[0]))
                if len(extra[k]) == 40:
                    break
    return old, extra, orders, prior, doc_rows


def precise(row,pool):
    tokens = row["tokens"]
    a = row["trigger_start"]
    trigger = tokens[a].casefold()
    subject = {t.casefold() for t in tokens[:a]}
    return (
        2 <= a <= 9 and 7 <= len(tokens) <= 22 and tokens[0][0].isupper()
        and tokens[-1] == "." and trigger in FORMS
        and (pool == "scope" or trigger not in SCOPE_ONLY)
        and not subject & (INITIAL | FRAMES | {"was","were","had","been","to","of","and","or","that","who","which"})
        and not set(tokens) & {",","(",")","–","—",":","!","?",";"}
    )


if __name__ == "__main__":
    old, extra, _, prior, _ = recruit()
    print(f"Verified exclusion union: {len(prior)}")
    for pool,rows in extra.items():
        print(pool, len(rows))
        for rank,(position,row) in enumerate(rows,1):
            print(rank,position,row["text"])
