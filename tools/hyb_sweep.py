"""Sweep hybrid vetoes / additions on drugscom AND cadec dev. Loads everything once; LLM replies come from cache.

    python3 tools/hyb_sweep.py            # vetoes only (fast)
    python3 tools/hyb_sweep.py --zs       # also test rules+zero-shot agreement additions (runs zero-shot)
LLM verification calls are cached too, so a second run is instant.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from adrkit.evalu import score  # noqa: E402
from adrkit.lexicon import Lexicon  # noqa: E402
from systems.hybrid import ALL_VETOES, Hybrid  # noqa: E402

use_zs = "--zs" in sys.argv
lex = Lexicon.load()
h = Hybrid(veto=(), add="agree" if use_zs else "none")
data = {}
for corpus in ("drugscom", "cadec"):
    golds = [json.loads(l) for l in open(f"data/gold/{corpus}.jsonl", encoding="utf-8")]
    golds = [g for g in golds if g.get("split") == "dev"]
    parts = {g["id"]: h.parts(g) for g in golds}
    data[corpus] = (golds, parts)
    print(f"{corpus}: {len(golds)} dev records loaded", flush=True)


def run(veto, add):
    h.veto, h.add = set(veto), add
    out = []
    for corpus in ("drugscom", "cadec"):
        golds, parts = data[corpus]
        preds = {g["id"]: h.combine(g, *parts[g["id"]]) for g in golds}
        out.append(score(golds, preds, lex, kinds=("rel",))["rel"]["F1"])
    return out


rows = []
adds = ("none", "verify", "agree") if use_zs else ("none", "verify")
for add in adds:
    for k in range(0, 3):
        for veto in combinations(ALL_VETOES, k):
            d, c = run(veto, add)
            rows.append((d, c, add, "+".join(veto) or "-"))
    d, c = run(ALL_VETOES, add)
    rows.append((d, c, add, "ALL"))

rows.sort(key=lambda r: -(r[0] + r[1]))
print(f"\n{'drugscom':>9} {'cadec':>7}  add    veto")
for d, c, add, v in rows[:15]:
    print(f"{d:9.3f} {c:7.3f}  {add:6s} {v}")
print("\nreference: LLM alone =", [f"{x:.3f}" for x in run((), "none")])
