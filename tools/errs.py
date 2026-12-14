"""Print false positives and misses of one prediction file against drugscom/cadec/ade dev gold.

    python3 tools/errs.py submission/predictions/llm__drugscom__dev.jsonl drugscom
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from adrkit.evalu import errors  # noqa: E402
from adrkit.lexicon import Lexicon  # noqa: E402

path, corpus = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "drugscom")
lex = Lexicon.load()
gold = {}
for l in open(f"data/gold/{corpus}.jsonl", encoding="utf-8"):
    r = json.loads(l)
    gold[r["id"]] = r
fp, fn = [], []
for l in open(path, encoding="utf-8"):
    p = json.loads(l)
    if p["id"] not in gold:
        continue
    e = errors(gold[p["id"]], p, lex)
    fp += [(p["id"], x) for x in e["false_pos"]]
    fn += [(p["id"], x) for x in e["missed"]]
print(f"{len(fp)} false positives")
for i, x in fp:
    print(f"  {i}  {x}")
print(f"\n{len(fn)} missed")
for i, x in fn:
    print(f"  {i}  {x}")
