"""Download CADEC and ADE-Corpus-v2 from their publishers and build data/gold/{cadec,ade}.jsonl.

    python setup_data.py

The two corpora are not redistributed in this kit: you fetch them from the source, about 25 MB. The build is
deterministic, so every team gets identical dev splits. It stops with an error if the result differs.

Record: {id, corpus, split, text, drugs:[{start,end,text,canonical}], adrs:[{spans:[[s,e],...],text}],
         other:[{type,spans,text}], relations:[{drug,adr}]}     drug = canonical name, adr = index into adrs
Splits: "dev" is what you report on. Every other record ("test", "rest") is yours to train and tune on.
"""
import io
import json
import random
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from adrkit.lexicon import Lexicon  # noqa: E402

RAW, GOLD = HERE / "data" / "raw", HERE / "data" / "gold"
SEED = 13
HF = "https://huggingface.co/datasets/ade-benchmark-corpus/ade_corpus_v2/resolve/main"
SOURCES = {
    "CADEC.v2.zip": "https://data.csiro.au/dap/ws/v2/collections/17190/data/48639771",
    "drug_ade_relation.parquet": f"{HF}/Ade_corpus_v2_drug_ade_relation/train-00000-of-00001.parquet",
    "classification.parquet": f"{HF}/Ade_corpus_v2_classification/train-00000-of-00001.parquet",
}
EXPECTED = {"cadec": (1250, 150), "ade": (1200, 200)}          # records, dev records
CADEC_SUBJECT = {
    "LIPITOR": "atorvastatin", "ARTHROTEC": "diclofenac / misoprostol", "VOLTAREN": "diclofenac",
    "VOLTAREN-XR": "diclofenac", "CATAFLAM": "diclofenac", "DICLOFENAC-SODIUM": "diclofenac",
    "DICLOFENAC-POTASSIUM": "diclofenac", "ZIPSOR": "diclofenac", "PENNSAID": "diclofenac",
    "CAMBIA": "diclofenac", "SOLARAZE": "diclofenac", "FLECTOR": "diclofenac",
}


def fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        out = RAW / name
        if out.exists() and out.stat().st_size > 10000:
            continue
        print("downloading", name, flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 course-kit"})
        with urllib.request.urlopen(req, timeout=600) as r:
            data = r.read()
        out.write_bytes(data)
    with zipfile.ZipFile(RAW / "CADEC.v2.zip") as z:
        z.extractall(RAW / "cadec")


def parse_ann(path):
    ents = []
    for line in open(path, encoding="utf-8"):
        if line.startswith("T"):
            _, mid, text = line.rstrip("\n").split("\t")
            typ, rng = mid.split(" ", 1)
            ents.append({"type": typ, "spans": [[int(a), int(b)] for a, b in (r.split() for r in rng.split(";"))],
                         "text": text})
    return ents


def cadec(lex):
    root = next((RAW / "cadec").rglob("original")).parent
    recs = []
    for f in sorted((root / "text").glob("*.txt")):
        pid = f.stem
        text = f.read_text(encoding="utf-8")
        ents = parse_ann(root / "original" / f"{pid}.ann")
        for e in ents:      # a few CADEC offsets are off by a character or two: re-anchor to a unique occurrence
            got = " ".join(text[s:x] for s, x in e["spans"])
            if re.sub(r"\s+", " ", got) != re.sub(r"\s+", " ", e["text"]):
                hits = [m.start() for m in re.finditer(re.escape(e["text"]), text)]
                if len(hits) == 1:
                    e["spans"] = [[hits[0], hits[0] + len(e["text"])]]
        subject = CADEC_SUBJECT[pid.rsplit(".", 1)[0]]
        adrs = [{"spans": e["spans"], "text": e["text"]} for e in ents if e["type"] == "ADR"]
        recs.append({"id": f"cadec:{pid}", "corpus": "cadec", "text": text, "subject_drug": subject,
                     "subject_name": pid.rsplit(".", 1)[0].replace("-", " ").title(),
                     "drugs": [{"start": e["spans"][0][0], "end": e["spans"][-1][1], "text": e["text"],
                                "canonical": lex.drug_canonical(e["text"]) or e["text"].lower()}
                               for e in ents if e["type"] == "Drug"],
                     "adrs": adrs,
                     "other": [e for e in ents if e["type"] in ("Disease", "Symptom", "Finding")],
                     "relations": [{"drug": subject, "adr": i} for i in range(len(adrs))]})
    random.Random(SEED).shuffle(recs)
    for i, r in enumerate(recs):
        r["split"] = "dev" if i < 150 else "test" if i < 650 else "rest"
    return sorted(recs, key=lambda r: r["id"])


def ade(lex):
    rel = pd.read_parquet(RAW / "drug_ade_relation.parquet")
    cls = pd.read_parquet(RAW / "classification.parquet")
    pos = {}
    for r in rel.itertuples():
        rec = pos.setdefault(r.text, {"drugs": {}, "adrs": {}, "pairs": set()})
        loc = {}
        for key, surface in (("drug", r.drug), ("effect", r.effect)):
            st = r.indexes[key]["start_char"]
            if len(st):
                loc[key] = (int(st[0]), int(r.indexes[key]["end_char"][0]))
            else:
                i = r.text.find(surface)
                loc[key] = (i, i + len(surface)) if i >= 0 else None
        if None in loc.values():
            continue
        rec["drugs"][loc["drug"]] = r.drug
        rec["adrs"][loc["effect"]] = r.effect
        rec["pairs"].add((loc["drug"], loc["effect"]))
    neg = sorted(set(cls[cls.label == 0].text) - set(pos))
    rng = random.Random(SEED)
    keys = sorted(pos)
    rng.shuffle(keys)
    rng.shuffle(neg)
    recs = []
    for i, t in enumerate(keys[:600]):
        p = pos[t]
        dk, ak = sorted(p["drugs"]), sorted(p["adrs"])
        canon = {k: lex.drug_canonical(p["drugs"][k]) or p["drugs"][k].lower() for k in dk}
        recs.append({"id": f"ade:pos{i}", "corpus": "ade", "split": "dev" if i < 100 else "test", "text": t,
                     "drugs": [{"start": s, "end": e, "text": p["drugs"][(s, e)], "canonical": canon[(s, e)]} for s, e in dk],
                     "adrs": [{"spans": [[s, e]], "text": p["adrs"][(s, e)]} for s, e in ak], "other": [],
                     "relations": [{"drug": d, "adr": a} for d, a in sorted({(canon[d], ak.index(a)) for d, a in p["pairs"]})]})
    for i, t in enumerate(neg[:600]):
        recs.append({"id": f"ade:neg{i}", "corpus": "ade", "split": "dev" if i < 100 else "test", "text": t,
                     "drugs": [], "adrs": [], "other": [], "relations": []})
    return recs


def main():
    fetch()
    lex = Lexicon.load()
    for name, build in (("cadec", cadec), ("ade", ade)):
        recs = build(lex)
        n, nd = len(recs), sum(r["split"] == "dev" for r in recs)
        if (n, nd) != EXPECTED[name]:
            raise SystemExit(f"{name}: built {n} records / {nd} dev, expected {EXPECTED[name]}. Ask on the course site.")
        with open(GOLD / f"{name}.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {n} records, {nd} dev")
    print("data ready")


if __name__ == "__main__":
    main()
