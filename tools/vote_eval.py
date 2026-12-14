"""Score votes across the three LLM prompt variants already on disk (no model calls).

    python3 tools/vote_eval.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from adrkit.evalu import score  # noqa: E402
from adrkit.lexicon import Lexicon  # noqa: E402

FILES = {"main": "submission/predictions/llm__{c}__dev.jsonl",
         "nofewshot": "submission/experiments/llm_nofewshot__{c}__dev.jsonl",
         "nocondition": "submission/experiments/llm_nocondition__{c}__dev.jsonl"}
lex = Lexicon.load()


def load(path):
    return {json.loads(l)["id"]: json.loads(l) for l in open(path, encoding="utf-8")}


def ov(a, b):
    return a["adr_start"] < b["adr_end"] and b["adr_start"] < a["adr_end"]


def vote(runs, rid, k, base="main"):
    """Spans from all runs, grouped by overlap; keep a group found by >= k runs. Prefer the main run's span."""
    order = [base] + [n for n in runs if n != base]
    kept = []
    for n in order:
        for r in runs[n].get(rid, {}).get("relations", []):
            if any(ov(r, x) for x in kept):
                continue
            support = sum(any(ov(r, y) for y in runs[m].get(rid, {}).get("relations", [])) for m in runs)
            if support >= k:
                kept.append(r)
    return {"id": rid, "drugs": [], "adrs": [], "relations": kept}


for c in ("drugscom", "cadec"):
    golds = [json.loads(l) for l in open(f"data/gold/{c}.jsonl", encoding="utf-8")]
    golds = [g for g in golds if g.get("split") == "dev"]
    runs = {n: load(p.format(c=c)) for n, p in FILES.items()}
    print(f"\n{c}")
    for n in runs:
        r = score(golds, runs[n], lex, kinds=("rel",))["rel"]
        print(f"  {n:22s} P={r['P']:.3f} R={r['R']:.3f} F1={r['F1']:.3f}")
    for k, name in ((1, "union (>=1 of 3)"), (2, "majority (>=2 of 3)"), (3, "unanimous (3 of 3)")):
        preds = {g["id"]: vote(runs, g["id"], k) for g in golds}
        r = score(golds, preds, lex, kinds=("rel",))["rel"]
        print(f"  {name:22s} P={r['P']:.3f} R={r['R']:.3f} F1={r['F1']:.3f}")
