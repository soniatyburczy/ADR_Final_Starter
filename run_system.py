"""Run one system over one corpus. One line per record, written as it is produced, and resumable.

    python run_system.py --system rules --corpus cadec --split dev
    python run_system.py --system llm --corpus testpool --split test
    python run_system.py --system llm --corpus cadec --split dev --options '{"fewshot": false}' --exp llm_nofewshot

Output: submission/predictions/<system>__<corpus>__<split>.jsonl, or with --exp
        submission/experiments/<exp>__<corpus>__<split>.jsonl
Watch it with: wc -l <output>. A crash on one record is recorded in that row's "error" field and the run goes on.
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from adrkit.data import load  # noqa: E402
from systems import build  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--options", default="{}")
    ap.add_argument("--exp", help="experiment id: write under submission/experiments/")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--input", help="explicit input jsonl (records with id, text, subject_name)")
    ap.add_argument("--output", help="explicit output path")
    a = ap.parse_args()
    if a.input:
        recs = [json.loads(l) for l in open(a.input, encoding="utf-8")]
    else:
        recs = load(a.corpus, a.split)
    recs = recs[:a.limit] if a.limit else recs
    if a.output:
        out = Path(a.output)
    elif a.exp:
        out = HERE / "submission/experiments" / f"{a.exp}__{a.corpus}__{a.split}.jsonl"
    else:
        out = HERE / "submission/predictions" / f"{a.system}__{a.corpus}__{a.split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if out.exists() else set()
    todo = [r for r in recs if r["id"] not in done]
    print(f"{a.system} {a.corpus}/{a.split}: {len(done)} done, {len(todo)} to go -> {out}", flush=True)
    if not todo:
        return
    system = build(a.system, **json.loads(a.options))
    t0 = time.time()
    with open(out, "a", buffering=1, encoding="utf-8") as f:
        for i, r in enumerate(todo, 1):
            try:
                p = system(r)
            except Exception as e:
                p = {"id": r["id"], "drugs": [], "adrs": [], "relations": [], "error": repr(e)[:300]}
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}  {(time.time() - t0) / i:.2f}s/rec", flush=True)
    print(f"finished in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
