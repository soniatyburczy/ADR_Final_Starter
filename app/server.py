"""Your GUI. Run it with:  python -m uvicorn app.server:app --port 8863   then open http://127.0.0.1:8863

The endpoints below are a contract: the grader calls them.
Systems are built through systems.build(name), on first use, and kept loaded. Only rules (and baseline) are
meant to run live; the model-based systems are built only if asked and their libraries are installed.
"""
import json
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "data" / "gold"
PRED = ROOT / "submission" / "predictions"
RESULTS = ROOT / "submission" / "results.json"
SYSTEMS = ["rules", "baseline", "zeroshot", "llm", "hybrid"]
CORPORA = ["drugscom", "cadec", "ade"]

app = FastAPI(title="ADR extractor")
_built = {}


@lru_cache(maxsize=1)
def _lex():
    from adrkit.lexicon import Lexicon
    return Lexicon.load()


def _system(name):
    if name not in _built:
        from systems import build
        _built[name] = build(name)
    return _built[name]


@lru_cache(maxsize=None)
def _dev(corpus):
    """Dev records of a corpus, in file order."""
    path = GOLD / f"{corpus}.jsonl"
    if not path.exists():
        return []
    recs = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    return [r for r in recs if r.get("split", "dev") == "dev"]


@lru_cache(maxsize=None)
def _stored(system, corpus):
    """{id: prediction} from the stored dev prediction file, or {} if that file does not exist."""
    path = PRED / f"{system}__{corpus}__dev.jsonl"
    if not path.exists():
        return {}
    out = {}
    for l in path.open(encoding="utf-8"):
        if l.strip():
            p = json.loads(l)
            out[p["id"]] = p
    return out


@app.get("/", response_class=HTMLResponse)
def page():
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/api/systems")
def systems():
    return {"systems": SYSTEMS}


@app.post("/api/extract")
def extract(body: dict):
    """{"text", "subject_name" (optional), "system"} -> one prediction (adrkit/schema.py). Unknown system -> 404."""
    name = body.get("system") or "rules"
    if name not in SYSTEMS:
        raise HTTPException(404, f"unknown system {name!r}; choose one of {SYSTEMS}")
    text = body.get("text") or ""
    if not text.strip():
        raise HTTPException(422, "text is empty")
    rec = {"id": "live", "text": text}
    if body.get("subject_name"):
        rec["subject_name"] = body["subject_name"].strip()
    try:
        system = _system(name)
    except Exception as e:                      # model libraries or weights not available here
        raise HTTPException(503, f"{name} is not available live here ({type(e).__name__}); try rules")
    pred = system(rec)
    pred["id"] = "live"
    return pred


@app.get("/api/docs")
def docs(corpus: str):
    """{"docs": [{"id", "preview", "n_gold"}]}: every DEV record of a corpus (cadec, ade, drugscom)."""
    if corpus not in CORPORA:
        raise HTTPException(404, f"unknown corpus {corpus!r}; choose one of {CORPORA}")
    return {"docs": [{"id": r["id"],
                      "preview": " ".join(r["text"].split())[:110],
                      "n_gold": len(r.get("relations", []))} for r in _dev(corpus)]}


@app.get("/api/doc/{doc_id}")
def doc(doc_id: str, system: str = "rules"):
    """{"id", "text", "gold": {adrs, relations}, "prediction": the STORED dev prediction of that system,
    "score": {"tp", "pred", "gold"}} where score comes from adrkit.evalu.score_record(...)["rel"]."""
    from adrkit.evalu import score_record
    if system not in SYSTEMS:
        raise HTTPException(404, f"unknown system {system!r}")
    corpus = doc_id.split(":", 1)[0]
    rec = next((r for r in _dev(corpus) if r["id"] == doc_id), None) if corpus in CORPORA else None
    if rec is None:
        raise HTTPException(404, f"no dev record {doc_id!r}")
    stored = _stored(system, corpus)
    pred = stored.get(doc_id) or {"id": doc_id, "drugs": [], "adrs": [], "relations": []}
    tp, n_pred, n_gold = score_record(rec, pred, _lex())["rel"]
    return {"id": doc_id, "text": rec["text"], "subject_name": rec.get("subject_name"),
            "condition": rec.get("condition"),
            "gold": {"drugs": rec.get("drugs", []), "adrs": rec.get("adrs", []),
                     "relations": rec.get("relations", [])},
            "prediction": pred, "has_prediction": bool(stored),
            "score": {"tp": tp, "pred": n_pred, "gold": n_gold}}


@app.get("/api/scores")
def scores():
    """{"rows": [{"system", "corpus", "P", "R", "F1"}]}: the table in submission/results.json."""
    if not RESULTS.exists():
        return {"rows": []}
    data = json.loads(RESULTS.read_text())
    rows = []
    for system, by_corpus in data.items():
        for corpus, m in by_corpus.items():
            rows.append({"system": system, "corpus": corpus, "P": m["P"], "R": m["R"], "F1": m["F1"]})
    return {"rows": rows}
