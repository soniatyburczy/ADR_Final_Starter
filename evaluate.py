"""Score every prediction file on dev, print the table and write submission/results.json.

    python evaluate.py
    python evaluate.py --file submission/experiments/llm_nofewshot__cadec__dev.jsonl --corpus cadec

Works on partial files. A partial file scores missing records as "predicted nothing", so its recall is a floor.
"""
import argparse
import json
from pathlib import Path

from adrkit.checks import SYSTEMS, dev_scores, lex, pred_path, read_preds
from adrkit.data import DEV_CORPORA, load
from adrkit.evalu import score

SUB = Path(__file__).resolve().parent / "submission"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    ap.add_argument("--corpus")
    a = ap.parse_args()
    if a.file:
        print(json.dumps(score(load(a.corpus, "dev"), read_preds(a.file), lex(), boot=1000), indent=1, default=float))
        return
    results = {}
    print(f"{'system':10s} {'corpus':9s} {'done':>8s}    P      R      F1")
    for s in SYSTEMS + ("baseline",):
        for c in DEV_CORPORA:
            p = read_preds(pred_path(SUB, s, c, "dev"))
            if not p:
                continue
            n = len(load(c, "dev"))
            r = dev_scores(p, c)
            print(f"{s:10s} {c:9s} {len(p):4d}/{n:<4d} {r['P']:.3f}  {r['R']:.3f}  {r['F1']:.3f}" + ("  PARTIAL" if len(p) < n else ""))
            results.setdefault(s, {})[c] = r
    (SUB / "results.json").write_text(json.dumps(results, indent=1))
    print("->", SUB / "results.json")


if __name__ == "__main__":
    main()
