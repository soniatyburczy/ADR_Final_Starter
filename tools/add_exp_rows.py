"""Fill submission/experiments/experiments.csv from the experiment prediction files on disk.

    python3 tools/add_exp_rows.py

Scores every <exp_id>__cadec__dev.jsonl / <exp_id>__drugscom__dev.jsonl pair (relation F1), keeps the description
of rows already in the CSV, adds rows for the experiments listed in CHANGES, and drops rows whose files are gone.
Needs data/gold/cadec.jsonl (run setup_data.py once).
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from adrkit.evalu import score  # noqa: E402
from adrkit.lexicon import Lexicon  # noqa: E402

EXP = ROOT / "submission" / "experiments"
CSV = EXP / "experiments.csv"
FIELDS = ["exp_id", "family", "baseline", "change", "f1_cadec", "f1_drugscom"]
CHANGES = {
    "rules_nolay": ("rules", "removed the lay-phrase regex layer"),
    "rules_nocondition": ("rules", "removed the condition/indication filter"),
    "llm_nofewshot": ("llm", "removed the three few-shot examples"),
    "llm_nocondition": ("llm", "removed the condition line from the prompt"),
    "zs_noglirel": ("zeroshot", "removed the GLiREL relation check"),
    "zs_writer": ("zeroshot", "NLI hypotheses say 'the writer' instead of 'someone'"),
}

lex = Lexicon.load()
golds = {}
for c in ("cadec", "drugscom"):
    p = ROOT / "data" / "gold" / f"{c}.jsonl"
    if not p.exists():
        sys.exit(f"{p} is missing: run python setup_data.py first")
    golds[c] = [g for g in (json.loads(l) for l in p.open(encoding="utf-8")) if g.get("split", "dev") == "dev"]

old = {}
if CSV.exists():
    with CSV.open(newline="", encoding="utf-8") as f:
        old = {r["exp_id"]: r for r in csv.DictReader(f) if r.get("exp_id")}

rows = []
for exp_id in sorted({p.name.split("__")[0] for p in EXP.glob("*__dev.jsonl")}):
    f1 = {}
    for c in ("cadec", "drugscom"):
        p = EXP / f"{exp_id}__{c}__dev.jsonl"
        if not p.exists():
            break
        preds = {json.loads(l)["id"]: json.loads(l) for l in p.open(encoding="utf-8")}
        f1[c] = score(golds[c], preds, lex, kinds=("rel",))["rel"]["F1"]
    if len(f1) < 2:
        print(f"skip {exp_id}: needs both cadec and drugscom files")
        continue
    family, change = CHANGES.get(exp_id, (None, None))
    if exp_id in old:
        family, change = old[exp_id]["family"], old[exp_id]["change"]
    if family is None:
        print(f"skip {exp_id}: add it to CHANGES with its family and a one-line description")
        continue
    rows.append({"exp_id": exp_id, "family": family, "baseline": f"system:{family}", "change": change,
                 "f1_cadec": f"{f1['cadec']:.3f}", "f1_drugscom": f"{f1['drugscom']:.3f}"})

order = list(CHANGES)
rows.sort(key=lambda r: order.index(r["exp_id"]) if r["exp_id"] in order else len(order))
with CSV.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f"{r['exp_id']:20s} {r['f1_cadec']}  {r['f1_drugscom']}  {r['change']}")
dropped = set(old) - {r["exp_id"] for r in rows}
if dropped:
    print("dropped rows with no files:", ", ".join(sorted(dropped)))
