"""How much of each system's drugscom F1 is lost to gold drug-naming quirks?

    python3 tools/quirk_f1.py

Gold names a drug the way the review writes it ("fetizma", "reclipsen", "the pill"). When that name is not in the
lexicon, it cannot match the reviewed drug's ingredients, so a correct reaction counts as both a false positive and
a miss. This script re-scores every system with those gold drug names mapped to the reviewed drug (subject_name),
only where the lexicon does not know the gold name at all, plus brands checked by hand to be the reviewed drug
(SAME_DRUG_BRANDS). Real generic names (paroxetine, clonazepam) are left alone: there gold rightly blames another drug. It prints the
relabelled gold relations so the change can be checked by hand.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from adrkit.evalu import drug_key, score  # noqa: E402
from adrkit.lexicon import Lexicon  # noqa: E402

# brands the lexicon lists only as themselves, checked by hand to be the reviewed drug in these reviews
SAME_DRUG_BRANDS = {"reclipsen"}          # Reclipsen = desogestrel / ethinyl estradiol

lex = Lexicon.load()
golds = [json.loads(l) for l in (ROOT / "data/gold/drugscom.jsonl").open(encoding="utf-8")]

fixed, changed = [], []
for g in golds:
    g2 = json.loads(json.dumps(g))
    subj = g.get("subject_name")
    if subj:
        subj_key = drug_key(lex, subj)
        canon = " / ".join(sorted(subj_key))
        for r in g2["relations"]:
            d = r["drug"]
            unknown = lex.drug_canonical(d) is None or d.lower().strip() in SAME_DRUG_BRANDS
            if unknown and not (drug_key(lex, d) & subj_key):
                changed.append((g["id"], d, subj, g["adrs"][r["adr"]]["text"]))
                r["drug"] = canon
    fixed.append(g2)

print(f"relabelled {len(changed)} of {sum(len(g['relations']) for g in golds)} gold relations:")
for gid, d, s, t in changed:
    print(f"  {gid:16s} {d!r:14s} -> {s:32s} ({t})")

print(f"\n{'system':10s} {'F1 as graded':>13s} {'without quirks':>15s} {'change':>8s}")
for system in ("baseline", "rules", "zeroshot", "llm", "hybrid"):
    p = ROOT / "submission/predictions" / f"{system}__drugscom__dev.jsonl"
    if not p.exists():
        continue
    preds = {json.loads(l)["id"]: json.loads(l) for l in p.open(encoding="utf-8")}
    a = score(golds, preds, lex, kinds=("rel",))["rel"]["F1"]
    b = score(fixed, preds, lex, kinds=("rel",))["rel"]["F1"]
    print(f"{system:10s} {a:13.3f} {b:15.3f} {b - a:+8.3f}")
