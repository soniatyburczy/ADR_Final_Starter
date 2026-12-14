"""Every automatic check that does not need the hidden gold. The instructor's grader imports this same file, so
what check_submission.py reports here is what the grader computes for these parts.

Each check returns (points, max_points, notes). Points are in the assignment's 100-point scale.
"""
import csv
import json
import re
from pathlib import Path

from .data import DEV_CORPORA, load, read_jsonl
from .evalu import errors as list_errors, score, score_record
from .lexicon import Lexicon
from .schema import validate

SYSTEMS = ("rules", "zeroshot", "llm", "hybrid")
EXP_FAMILIES = {"rules": 2, "zeroshot": 2, "llm": 2}
EXP_CORPORA = ("cadec", "drugscom")
ERROR_CATEGORIES = {"indication", "benefit", "negated", "not_experienced", "loss_of_efficacy", "preexisting",
                    "wrong_drug", "span_boundary", "lay_phrasing", "misspelling", "gold_questionable", "other"}
REPORT_SECTIONS = ("Problem and data", "Systems", "Results", "Experiments", "Error analysis", "Responsible use",
                   "AI Usage Statement", "Contributions")
MATCH_TOL = 0.002


_lex = None


def lex():
    global _lex
    if _lex is None:
        _lex = Lexicon.load()
    return _lex


def pred_path(sub, system, corpus, split):
    return Path(sub) / "predictions" / f"{system}__{corpus}__{split}.jsonl"


def read_preds(path):
    """id -> prediction, or None when the file is missing or a line does not parse."""
    try:
        return {p["id"]: p for p in read_jsonl(path)}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def dev_scores(preds, corpus):
    golds = load(corpus, "dev")
    r = score(golds, preds, lex())["rel"]
    return {"P": round(r["P"], 4), "R": round(r["R"], 4), "F1": round(r["F1"], 4)}


def compute_results(sub):
    """The table evaluate.py writes to submission/results.json: relation P/R/F1 on every dev corpus."""
    out = {}
    for s in SYSTEMS:
        out[s] = {}
        for c in DEV_CORPORA:
            p = read_preds(pred_path(sub, s, c, "dev"))
            if p:
                out[s][c] = dev_scores(p, c)
    return out


# ── part A: format, 5 points ──
def check_format(sub):
    notes, ok = [], 0
    try:
        team = json.load(open(Path(sub) / "team.json"))
        members = team["members"]
        assert 1 <= len(members) <= 2 and all(m.get("name") and m.get("emplid") for m in members)
        assert team.get("llm_model") and team.get("zeroshot_model")
        assert not any(m["name"] == "Your Name" or str(m["emplid"]) == "00000000" for m in members), "still the template"
        ok += 1
    except Exception as e:
        notes.append(f"team.json invalid: {e!r}. It needs members (1 or 2, name + emplid), llm_model, zeroshot_model")
    pool = {r["id"]: r for r in load("testpool", "test")}
    for s in SYSTEMS:
        p = read_preds(pred_path(sub, s, "testpool", "test"))
        if p is None:
            notes.append(f"{s}: test pool predictions missing or unreadable")
            continue
        cover = len(set(p) & set(pool)) / len(pool)
        problems = [x for i, r in p.items() if i in pool for x in validate(r, pool[i]["text"])]
        failed = sum(1 for r in p.values() if r.get("error"))
        if cover < 0.99 or problems or failed > 0.05 * len(pool):
            notes.append(f"{s}: {cover:.1%} of the pool covered, {len(problems)} invalid spans, {failed} failed rows "
                         f"(need >=99% covered, 0 invalid, <=5% failed)"
                         + (f"; first: {problems[0]}" if problems else ""))
            continue
        if s == "llm" and sum(1 for r in p.values() if r.get("raw")) < 0.95 * len(p):
            notes.append("llm: fewer than 95% of rows carry the model's reply in \"raw\"")
            continue
        ok += 1
    return ok, 5, notes


# ── part C: self-reported numbers, 5 points ──
def check_dev_numbers(sub):
    notes, right, total = [], 0, 0
    try:
        declared = json.load(open(Path(sub) / "results.json"))
    except Exception as e:
        return 0, 5, [f"results.json unreadable: {e!r}. Run: python evaluate.py"]
    for s in SYSTEMS:
        for c in DEV_CORPORA:
            total += 1
            p = read_preds(pred_path(sub, s, c, "dev"))
            if p is None:
                notes.append(f"{s}/{c}: dev predictions missing")
                continue
            have = set(p) & {r["id"] for r in load(c, "dev")}
            if len(have) < len(load(c, "dev")):
                notes.append(f"{s}/{c}: only {len(have)} dev records predicted")
                continue
            d = declared.get(s, {}).get(c, {}).get("F1")
            if d is None or abs(d - dev_scores(p, c)["F1"]) > MATCH_TOL:
                notes.append(f"{s}/{c}: results.json says {d}, recomputed {dev_scores(p, c)['F1']}")
                continue
            right += 1
    return round(5 * right / total, 2), 5, notes


# ── part D: experiments, 15 points ──
def _exp_f1(sub, exp, corpus):
    if exp.startswith("system:"):
        p = read_preds(pred_path(sub, exp[7:], corpus, "dev"))
    else:
        p = read_preds(Path(sub) / "experiments" / f"{exp}__{corpus}__dev.jsonl")
    if p is None:
        return None, None
    gold = load(corpus, "dev")
    if len(set(p) & {r["id"] for r in gold}) < len(gold):
        return None, None
    return score(gold, p, lex())["rel"]["F1"], p


def _rel_set(p):
    return {(r["drug"].lower(), r["adr_start"], r["adr_end"]) for r in p.get("relations", [])}


def check_experiments(sub):
    """Six valid single-change experiments: 2 per family. Each row names its baseline; predictions must exist on
    both corpora, must differ from the baseline's, and the declared F1 must match the recomputed one."""
    path = Path(sub) / "experiments" / "experiments.csv"
    if not path.exists():
        return 0, 15, ["experiments/experiments.csv is missing"]
    notes, valid = [], {f: 0 for f in EXP_FAMILIES}
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    known = {r.get("exp_id") for r in rows}
    for row in rows:
        eid, fam, base = row.get("exp_id", ""), row.get("family", ""), row.get("baseline", "")
        if fam not in EXP_FAMILIES or not row.get("change", "").strip():
            notes.append(f"{eid}: family must be one of {sorted(EXP_FAMILIES)} and change must say what changed")
            continue
        if not (base.startswith("system:") or base in known) or base == eid:
            notes.append(f"{eid}: baseline must be system:<name> or another exp_id")
            continue
        good = True
        for c in EXP_CORPORA:
            f1, p = _exp_f1(sub, eid, c)
            bf1, bp = _exp_f1(sub, base, c)
            if p is None or bp is None:
                notes.append(f"{eid}/{c}: predictions missing or incomplete (experiment or baseline)")
                good = False
                break
            if sum(1 for x in p.values() if x.get("error")) > 0.1 * len(p):
                notes.append(f"{eid}/{c}: more than 10% of its rows carry an error, so the experiment did not run")
                good = False
                break
            try:
                declared = float(row[f"f1_{c}"])
            except (KeyError, ValueError):
                declared = None
            if declared is None or abs(declared - f1) > MATCH_TOL:
                notes.append(f"{eid}/{c}: declared f1_{c}={row.get(f'f1_{c}')}, recomputed {f1:.4f}")
                good = False
                break
            if c == "cadec" and all(_rel_set(p[i]) == _rel_set(bp[i]) for i in p if i in bp):
                notes.append(f"{eid}: predictions are identical to its baseline, so nothing was changed")
                good = False
                break
        if good:
            valid[fam] += 1
    n = sum(min(valid[f], need) for f, need in EXP_FAMILIES.items())
    if n < 6:
        notes.append(f"valid experiments per family: {valid}; need {EXP_FAMILIES}")
    return round(15 * n / 6, 2), 15, notes


# ── part E: error analysis, 5 points ──
def check_errors(sub):
    """At least 40 real errors of your hybrid system on dev, each tagged with a category. Every row is verified to
    be an actual false positive or false negative under the scorer."""
    path = Path(sub) / "errors.jsonl"
    if not path.exists():
        return 0, 5, ["errors.jsonl is missing"]
    try:
        rows = read_jsonl(path)
    except ValueError:
        return 0, 5, ["errors.jsonl does not parse"]
    golds = {r["id"]: r for c in DEV_CORPORA for r in load(c, "dev")}
    preds = {}
    for c in DEV_CORPORA:
        preds.update(read_preds(pred_path(sub, "hybrid", c, "dev")) or {})
    seen, real, notes = set(), {"false_positive": 0, "false_negative": 0}, []
    cats = set()
    for r in rows:
        did, kind, item, cat = r.get("doc_id"), r.get("kind"), r.get("error"), r.get("category")
        if did not in golds or did not in preds or kind not in real or cat not in ERROR_CATEGORIES:
            continue
        e = list_errors(golds[did], preds[did], lex())
        pool = e["false_pos"] if kind == "false_positive" else e["missed"]
        if item in pool and (did, kind, item) not in seen:
            seen.add((did, kind, item))
            real[kind] += 1
            cats.add(cat)
    n = sum(real.values())
    if n < 40:
        notes.append(f"{n} verified errors; need 40. Take the exact strings from adrkit.evalu.errors()")
    if min(real.values()) < 10:
        notes.append(f"need at least 10 of each kind, have {real}")
    if len(cats) < 5:
        notes.append(f"{len(cats)} categories used; need at least 5")
    pts = 5 * min(n, 40) / 40
    if min(real.values()) < 10 or len(cats) < 5:
        pts = min(pts, 2.5)
    return round(pts, 2), 5, notes


# ── part H: report, 5 points ──
def check_report(sub):
    path = Path(sub) / "report.md"
    if not path.exists():
        return 0, 5, ["report.md is missing"]
    text = path.read_text(encoding="utf-8", errors="replace")
    words = len(text.split())
    heads = [h.strip().lower() for h in re.findall(r"^#+\s*(.+)$", text, flags=re.M)]
    missing = [s for s in REPORT_SECTIONS if not any(s.lower() in h for h in heads)]
    notes, pts = [], 5.0
    if missing:
        notes.append(f"missing sections: {missing}")
        pts -= min(3, len(missing))
    if words < 800:
        notes.append(f"{words} words; must be 800 to 3000 (points scale down below 800)")
        pts *= words / 800
    elif words > 3000:
        notes.append(f"{words} words; must be 800 to 3000")
        pts -= 1
    res = compute_results(sub)
    absent = [f"{s}/{c}={v['F1']:.3f}" for s, d in res.items() for c, v in d.items() if f"{v['F1']:.3f}" not in text]
    if absent:
        notes.append(f"the results table must state these recomputed F1 values to 3 decimals: {absent[:6]}")
        pts -= 1
    return round(max(pts, 0), 2), 5, notes


# ── part G: GUI, 10 points ──
FIXTURES = [("I started Lipitor last month and now I have terrible leg cramps and nausea.", "Lipitor"),
            ("Mirtazapine gave me bad dizziness and weight gain within two weeks.", "Mirtazapine")]


def check_gui(base):
    """Runs against a live server at base (http://127.0.0.1:PORT). Two points per contract group."""
    import requests
    notes, pts = [], 0
    get = lambda p, **k: requests.get(base + p, timeout=120, **k)

    def group(name, fn):
        nonlocal pts
        try:
            fn()
            pts += 2
        except Exception as e:
            notes.append(f"GUI {name}: {type(e).__name__}: {str(e)[:220]}")

    def page():
        h = get("/").text
        for needle in ('id="post-text"', 'id="subject-name"', 'id="run-btn"', 'id="results"', 'id="scores"', 'id="browser"'):
            assert needle in h, f"page has no element {needle}"
        for url in ("/api/extract", "/api/docs", "/api/doc/", "/api/scores"):
            assert url in h, f"the page never calls {url} (keep your script in index.html)"

    def systems():
        s = get("/api/systems").json()["systems"]
        assert "rules" in s, "rules is not listed"

    def extract():
        hits = 0
        for text, subj in FIXTURES:
            r = requests.post(base + "/api/extract", json={"text": text, "subject_name": subj, "system": "rules"}, timeout=300)
            r.raise_for_status()
            p = r.json()
            p.setdefault("id", "x")
            bad = validate(p, text)
            assert not bad, bad[0]
            hits += bool(p["relations"])
        assert hits, "rules found no relation in either fixture sentence"
        r = requests.post(base + "/api/extract", json={"text": "x", "system": "no_such_system"}, timeout=60)
        assert 400 <= r.status_code < 500, f"unknown system must give a 4xx, got {r.status_code}"

    def browse():
        docs = get("/api/docs", params={"corpus": "drugscom"}).json()["docs"]
        assert len(docs) == 60, f"{len(docs)} drugs.com dev records listed, expected 60"
        gold = {r["id"]: r for r in load("drugscom", "dev")}
        for d in docs[:5]:
            x = get(f"/api/doc/{d['id']}", params={"system": "rules"}).json()
            g = gold[d["id"]]
            assert x["text"] == g["text"], "text differs from the gold record"
            c = score_record(g, x["prediction"], lex())["rel"]
            assert [x["score"]["tp"], x["score"]["pred"], x["score"]["gold"]] == list(c), \
                f"{d['id']}: score {x['score']} but the scorer gives tp,pred,gold={c}"

    def scores():
        rows = get("/api/scores").json()["rows"]
        have = {(r["system"], r["corpus"]) for r in rows}
        need = {(s, c) for s in SYSTEMS for c in DEV_CORPORA}
        assert need <= have, f"missing rows, e.g. {sorted(need - have)[:3]}"
        res = json.load(open(Path("submission") / "results.json"))
        for r in rows:
            if r["system"] in res and r["corpus"] in res[r["system"]]:
                assert abs(r["F1"] - res[r["system"]][r["corpus"]]["F1"]) <= MATCH_TOL, f"{r} differs from results.json"

    for name, fn in (("/api/extract", extract), ("/api/docs + /api/doc", browse), ("/api/scores", scores)):
        group(name, fn)
    if pts == 0:                      # the untouched skeleton passes the next two; they only count on a working server
        notes.append("GUI: no working endpoint, so the page and /api/systems earn nothing")
        return 0, 10, notes
    for name, fn in (("page", page), ("/api/systems", systems)):
        group(name, fn)
    return pts, 10, notes
