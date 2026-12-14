"""Sweep the zero-shot system on drugscom dev, loading the models once and scoring each NLI pair once.

    python3 tools/zs_sweep.py
"""
import json
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from adrkit.evalu import score  # noqa: E402
from adrkit.lexicon import Lexicon  # noqa: E402
from systems.zeroshot import ZeroShot  # noqa: E402

lex = Lexicon.load()
golds = [json.loads(l) for l in open("data/gold/drugscom.jsonl", encoding="utf-8")]
zs = ZeroShot(candidates="both", threshold=0.1)

# candidates once, remembering where each came from (GLiNER score, or 1.0 for a dictionary hit)
src = {}
zs.candidates = "gliner"
g_c = {g["id"]: zs.candidate_spans(g["text"]) for g in golds}
zs.candidates = "lexicon"
l_c = {g["id"]: zs.candidate_spans(g["text"]) for g in golds}
zs.candidates = "both"
b_c = {g["id"]: zs.candidate_spans(g["text"]) for g in golds}
print("candidates: gliner %d, lexicon %d, both %d" % tuple(sum(len(v) for v in c.values()) for c in (g_c, l_c, b_c)),
      flush=True)


def f1(keep):
    preds = {g["id"]: {"id": g["id"], "drugs": [], "adrs": [], "relations": [
        {"drug": g["subject_name"], "adr_start": s, "adr_end": t, "adr_text": g["text"][s:t]} for s, t in keep[g["id"]]]}
        for g in golds}
    r = score(golds, preds, lex, kinds=("rel",))["rel"]
    return r["P"], r["R"], r["F1"]


rows = []
for name, cs in (("gliner", g_c), ("lexicon", l_c), ("both", b_c)):
    rows.append((f"{name:7s} no NLI", *f1({k: [(s, t) for s, t, _ in v] for k, v in cs.items()})))

for name, cs in (("gliner", g_c), ("lexicon", l_c), ("both", b_c)):
    for ctx, mode in product((True, False), ("labels", "single")):
        zs.context, zs.mode = ctx, mode
        sc = {g["id"]: zs.adr_scores(g, cs[g["id"]]) if cs[g["id"]] else [] for g in golds}
        for nt in (0.2, 0.35, 0.5, 0.65, 0.8):
            keep = {gid: [(s, t) for (s, t, _), (p, w) in zip(cs[gid], sc[gid])
                          if p >= nt and (w or mode == "single")] for gid in cs}
            rows.append((f"{name:7s} ctx={ctx!s:5s} {mode:6s} nli>={nt}", *f1(keep)))
        print(f"done {name} ctx={ctx} {mode}", flush=True)

rows.sort(key=lambda r: -r[3])
print(f"\n{'config':45s}    P      R      F1")
for r in rows[:15]:
    print(f"{r[0]:45s}  {r[1]:.3f}  {r[2]:.3f}  {r[3]:.3f}")
print("...\nno-NLI rows:")
for r in rows:
    if "no NLI" in r[0]:
        print(f"{r[0]:45s}  {r[1]:.3f}  {r[2]:.3f}  {r[3]:.3f}")
