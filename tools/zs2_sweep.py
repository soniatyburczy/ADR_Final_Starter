"""Compare zero-shot variants on drugscom, cadec and ade dev in one run (each model loaded once).

    python3 tools/zs2_sweep.py                       # GLiNER medium + biomed base, NLI, GLiREL
    python3 tools/zs2_sweep.py --models medium biomed-base biomed-large
    python3 tools/zs2_sweep.py --no-glirel           # skip GLiREL (if it will not install)

For every GLiNER model and label set it finds candidates once (threshold 0.1, keeping scores), runs the NLI
verifier with "the writer" and with "someone", runs GLiREL once, then scores every combination of thresholds.
Prints the top rows by drugscom F1 (the hidden test's genre) with cadec and ade alongside, plus the current
system's row for reference.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from adrkit.evalu import score  # noqa: E402
from adrkit.lexicon import Lexicon  # noqa: E402
from systems.zeroshot import ZeroShot  # noqa: E402

MODELS = {"medium": "urchade/gliner_medium-v2.1",
          "biomed-base": "Ihor/gliner-biomed-base-v1.0",
          "biomed-large": "Ihor/gliner-biomed-large-v1.0"}
LABEL_SETS = {"symptom+side effect": (["symptom", "side effect"], ["disease", "drug"]),
              "adverse event+symptom": (["adverse drug event", "symptom"], ["disease", "drug"])}
CORPORA = ["drugscom", "cadec", "ade"]

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["medium", "biomed-base"], choices=list(MODELS))
ap.add_argument("--no-glirel", action="store_true")
args = ap.parse_args()

lex = Lexicon.load()
golds = {}
for c in CORPORA:
    p = Path(f"data/gold/{c}.jsonl")
    if p.exists():
        recs = [json.loads(l) for l in p.open(encoding="utf-8")]
        golds[c] = [r for r in recs if r.get("split", "dev") == "dev"]
print("dev records:", {c: len(v) for c, v in golds.items()}, flush=True)

use_glirel = not args.no_glirel
zs = ZeroShot(model=MODELS[args.models[0]], relation="glirel" if use_glirel else None)


def preds_for(corpus, cands, drugs, keep_fn):
    out = {}
    for g in golds[corpus]:
        text, subject, kept = g["text"], g.get("subject_name"), []
        for i, (s, t, _) in enumerate(cands[g["id"]]):
            if keep_fn(g["id"], i):
                kept.append((s, t))
        rels = []
        for s, t in kept:
            drug = subject or ZeroShot._nearest_drug(text, drugs[g["id"]], s)
            if drug:
                rels.append({"drug": drug, "adr_start": s, "adr_end": t, "adr_text": text[s:t]})
        out[g["id"]] = {"id": g["id"], "drugs": [], "adrs": [], "relations": rels}
    return out


def f1s(cands, drugs, keep_fn):
    return [score(golds[c], preds_for(c, cands[c], drugs[c], keep_fn), lex, kinds=("rel",))["rel"]["F1"]
            if c in golds else float("nan") for c in CORPORA]


rows = []
for mname in args.models:
    if MODELS[mname] != MODELS[args.models[0]]:
        from gliner import GLiNER
        zs.gliner = GLiNER.from_pretrained(MODELS[mname])
        zs.gliner.eval()
    for lname, (adr, dec) in LABEL_SETS.items():
        t0 = time.time()
        zs.set_labels(adr, dec)
        cands, drugs = {}, {}
        for c, recs in golds.items():
            cands[c], drugs[c] = {}, {}
            for g in recs:
                cands[c][g["id"]] = zs.candidate_spans(g["text"])
                drugs[c][g["id"]] = sorted(set(zs._drug_spans))
        nli = {}
        for who in ("the writer", "someone"):
            zs.who = who
            nli[who] = {c: {g["id"]: (zs.adr_scores(g, cands[c][g["id"]]) if cands[c][g["id"]] else [])
                            for g in recs} for c, recs in golds.items()}
        rel = None
        if use_glirel:
            rel = {c: {g["id"]: (zs.relation_scores(g, cands[c][g["id"]], drugs[c][g["id"]])
                                 if cands[c][g["id"]] else []) for g in recs} for c, recs in golds.items()}
        print(f"{mname} / {lname}: scored in {time.time() - t0:.0f}s", flush=True)

        def cand_ok(c, gid, i, gt):
            return cands[c][gid][i][2] >= gt

        for gt in (0.1, 0.2, 0.3):
            def mk(nli_who=None, nt=None, rt=None, gt=gt):
                def per_corpus(c):
                    def keep(gid, i):
                        if not cand_ok(c, gid, i, gt):
                            return False
                        if nli_who is not None:
                            p, w = nli[nli_who][c][gid][i]
                            if not (w and p >= nt):
                                return False
                        if rt is not None:
                            sc, w = rel[c][gid][i]
                            if not w or (sc is not None and sc < rt):
                                return False
                        return True
                    return keep
                return per_corpus

            def run(label, fn):
                vals = []
                for c in CORPORA:
                    if c not in golds:
                        vals.append(float("nan"))
                        continue
                    keep = fn(c)
                    vals.append(score(golds[c], preds_for(c, cands[c], drugs[c], keep), lex,
                                      kinds=("rel",))["rel"]["F1"])
                rows.append((f"{mname} | {lname} | gliner>={gt} | {label}", *vals))

            run("no verifier", mk())
            for who in ("the writer", "someone"):
                for nt in (0.3, 0.5, 0.7):
                    run(f"NLI({who})>={nt}", mk(nli_who=who, nt=nt))
            if use_glirel:
                for rt in (0.0, 0.3, 0.5):
                    run(f"GLiREL>={rt}", mk(rt=rt))
                    for who in ("the writer", "someone"):
                        run(f"NLI({who})>=0.5 + GLiREL>={rt}", mk(nli_who=who, nt=0.5, rt=rt))

current = [r for r in rows if r[0] == "medium | symptom+side effect | gliner>=0.1 | NLI(the writer)>=0.5"]
rows.sort(key=lambda r: -r[1])
print(f"\n{'config':78s} drugscom  cadec    ade")
for r in rows[:20]:
    print(f"{r[0]:78s} {r[1]:.3f}    {r[2]:.3f}   {r[3]:.3f}")
if current:
    r = current[0]
    print(f"\ncurrent system: {r[0]:62s} {r[1]:.3f}    {r[2]:.3f}   {r[3]:.3f}")
best_ade = max(rows, key=lambda r: r[3])
print(f"best on ade:    {best_ade[0]:62s} {best_ade[1]:.3f}    {best_ade[2]:.3f}   {best_ade[3]:.3f}")
