"""Corpora as lists of records. Corpus names: cadec, ade, drugscom (gold) and testpool (no labels)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEV_CORPORA = ("cadec", "ade", "drugscom")


def load(corpus, split=None):
    path = ROOT / "data" / ("test_pool.jsonl" if corpus == "testpool" else f"gold/{corpus}.jsonl")
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run: python setup_data.py")
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    return [r for r in recs if split is None or r["split"] == split]


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
