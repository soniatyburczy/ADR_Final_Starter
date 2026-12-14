"""Your GUI. Run it with:  python -m uvicorn app.server:app --port 8863   then open http://127.0.0.1:8863

The endpoints below are a contract: the grader calls them. /api/systems is done as an example.
Build every system through systems.build(name). Load models on first use and keep them loaded.
"""
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="ADR extractor")


@app.get("/", response_class=HTMLResponse)
def page():
    return (Path(__file__).parent / "static" / "index.html").read_text()


@app.get("/api/systems")
def systems():
    return {"systems": ["baseline", "rules", "zeroshot", "llm", "hybrid"]}


@app.post("/api/extract")
def extract(body: dict):
    """{"text", "subject_name" (optional), "system"} -> one prediction (adrkit/schema.py). Unknown system -> 404."""
    raise NotImplementedError


@app.get("/api/docs")
def docs(corpus: str):
    """{"docs": [{"id", "preview", "n_gold"}]}: every DEV record of a corpus (cadec, ade, drugscom)."""
    raise NotImplementedError


@app.get("/api/doc/{doc_id}")
def doc(doc_id: str, system: str = "rules"):
    """{"id", "text", "gold": {adrs, relations}, "prediction": the STORED dev prediction of that system,
    "score": {"tp", "pred", "gold"}} where score comes from adrkit.evalu.score_record(...)["rel"]."""
    raise NotImplementedError


@app.get("/api/scores")
def scores():
    """{"rows": [{"system", "corpus", "P", "R", "F1"}]}: the table in submission/results.json."""
    raise NotImplementedError
