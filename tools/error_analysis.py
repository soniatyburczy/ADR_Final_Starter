"""Part E: write submission/errors.jsonl from the hybrid's dev errors, with a first-pass category for each.

    python3 tools/error_analysis.py                    # drugscom (+ cadec if its gold is on this machine)
    python3 tools/error_analysis.py --corpora drugscom

kind and error come straight from adrkit.evalu.errors() (false_pos -> false_positive, missed -> false_negative).
The category is a heuristic first pass, reusing the rules system's own detectors on the error's sentence:

    wrong_drug        a prediction and a gold relation share the span but not the drug
    indication        the span is the condition being treated (review's condition / drug's usual uses)
    negated           a negation cue governs the span ("no weight gain")
    loss_of_efficacy  the sentence says the drug stopped working ("not as effective")
    benefit           the sentence describes improvement ("my pain is gone")
    not_experienced   a warning or fear ("can cause", "worried about")
    preexisting       "for my X", "diagnosed with X"
    lay_phrasing      a missed reaction the dictionary has no entry for ("went from a 34 a to a 34 d")
    other             none of the above: read these and re-label (often gold_questionable)

Read the output and fix categories by hand where the heuristic is wrong; the grader checks only that each row is a
real error of the hybrid, but the categories are what make the analysis useful.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from adrkit.evalu import anchor, drug_key, errors  # noqa: E402
from systems.rules import BENEFIT_RE, CONTRAST_RE, EFFICACY_LOSS_RE, Rules  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--corpora", nargs="+", default=["drugscom", "cadec"])
ap.add_argument("--system", default="hybrid")
ap.add_argument("--out", default=str(ROOT / "submission" / "errors.jsonl"))
args = ap.parse_args()

R = Rules()
lex = R.lex


def gold_spans(g):
    out = []
    for r in g["relations"]:
        a = g["adrs"][r["adr"]]
        for s, e in a.get("spans") or [[a["start"], a["end"]]]:
            out.append((s, e, r["drug"], a["text"]))
    return out


def ov(a, b):
    return a[0] < b[1] and b[0] < a[1]


def categorize(g, pred, kind, err):
    text = g["text"]
    drug, _, reaction = err.partition(" -> ")
    doc = R.nlp(text)
    gs = gold_spans(g)
    if kind == "false_positive":
        rel = next((r for r in pred["relations"] if r["adr_text"] == reaction and r["drug"] == drug), None)
        if rel is None:
            return "other"
        span = (rel["adr_start"], rel["adr_end"])
        if any(ov(span, (s, e)) for s, e, _, _ in gs):
            return "wrong_drug"
        a = doc.char_span(span[0], span[1], alignment_mode="expand")
        if a is None:
            return "other"
        sent = a.sent.text
        if R._is_condition(a, R._conditions(g)):
            return "indication"
        if R._is_negated(a):
            return "negated"
        if EFFICACY_LOSS_RE.search(sent):
            return "loss_of_efficacy"
        if BENEFIT_RE.search(sent) and not CONTRAST_RE.search(sent):
            return "benefit"
        if R._is_hypothetical(a):
            return "not_experienced"
        if R._is_preexisting(a):
            return "preexisting"
        return "other"
    # false negative: find the gold span
    keys = set(k.strip() for k in drug.split(" / "))
    cand = [(s, e) for s, e, d, t in gs if t == reaction and set(x.strip() for x in d.split(" / ")) == keys]
    if not cand:
        cand = [(s, e) for s, e, d, t in gs if t == reaction]
    if not cand:
        return "other"
    span = cand[0]
    if any(ov(span, (r["adr_start"], r["adr_end"])) for r in pred["relations"]):
        return "wrong_drug"
    hits = [(doc[i].idx, doc[j - 1].idx + len(doc[j - 1])) for m, i, j in R.matcher(doc)
            if R.nlp.vocab.strings[m] == "ADR"]
    if not any(ov(span, h) for h in hits):
        return "lay_phrasing"
    return "other"


rows = []
for corpus in args.corpora:
    gpath = ROOT / "data" / "gold" / f"{corpus}.jsonl"
    ppath = ROOT / "submission" / "predictions" / f"{args.system}__{corpus}__dev.jsonl"
    if not gpath.exists() or not ppath.exists():
        print(f"skip {corpus}: missing {'gold' if not gpath.exists() else 'predictions'}")
        continue
    golds = [json.loads(l) for l in gpath.open(encoding="utf-8")]
    golds = [g for g in golds if g.get("split", "dev") == "dev"]
    preds = {json.loads(l)["id"]: json.loads(l) for l in ppath.open(encoding="utf-8")}
    for g in golds:
        p = preds.get(g["id"], {"relations": []})
        e = errors(g, p, lex)
        for kind, key in (("false_positive", "false_pos"), ("false_negative", "missed")):
            for err in e[key]:
                rows.append({"doc_id": g["id"], "kind": kind, "error": err,
                             "category": categorize(g, p, kind, err)})

with open(args.out, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

kinds = collections.Counter(r["kind"] for r in rows)
cats = collections.Counter(r["category"] for r in rows)
print(f"{len(rows)} errors -> {args.out}")
print("by kind:", dict(kinds))
print("by category:", dict(cats.most_common()))
ok = len(rows) >= 40 and min(kinds.values(), default=0) >= 10 and len([c for c in cats if c]) >= 5
print("Part E minimums (40 rows, 10 of each kind, 5 categories):", "met" if ok else "NOT met")
