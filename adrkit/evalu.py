"""Scoring: entity and relation precision / recall / F1 against the gold, with document bootstrap CIs.

A prediction for one record is
    {"id": ..., "drugs": [{"start","end","text"}], "adrs": [{"start","end","text"}],
     "relations": [{"drug": <surface or canonical>, "adr_start", "adr_end", "adr_text"}]}
LLM outputs are strings; `anchor()` turns them into character spans first.

Matching (one-to-one, greedy):
  relaxed  a predicted span counts if it OVERLAPS a gold span (CADEC ADRs are often discontinuous phrases
           and annotators disagree on 'bit drowsy' vs 'drowsy'; the literature reports both)
  strict   boundaries must be identical after trimming punctuation and case
  relation = drug match AND ADR span match; drugs match when their ingredient sets intersect after the SAME
             canonicalisation (Lipitor = atorvastatin, Arthrotec = diclofenac / misoprostol) for every system
"""
import re
from collections import defaultdict

import numpy as np

WS = re.compile(r"\s+")


def anchor(text, s, start_hint=None):
    """All (start, end) occurrences of string s in text, case- and whitespace-insensitive. If start_hint is
    given, the occurrence nearest to it comes first."""
    s = s.strip(" .,;:!?\"'")
    if not s:
        return []
    pat = r"\s+".join(re.escape(w) for w in s.split())
    hits = [(m.start(), m.end()) for m in re.finditer(pat, text, flags=re.I)]
    if start_hint is not None:
        hits.sort(key=lambda h: abs(h[0] - start_hint))
    return hits


def _gold_adr_spans(adr):
    return [tuple(x) for x in adr["spans"]]


def _overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def _norm_surface(text, s, e):
    return WS.sub(" ", text[s:e]).strip(" .,;:!?\"'").lower()


def _span_match(text, pred, gold_spans, strict):
    """pred: (s, e); gold_spans: list of (s, e) (discontinuous ADRs have several)."""
    if strict:
        g = " ".join(_norm_surface(text, s, e) for s, e in gold_spans)
        return _norm_surface(text, *pred) == g
    return any(_overlap(pred, g) for g in gold_spans)


def ingredients(canon):
    return {p.strip() for p in canon.split(" / ") if p.strip()}


def drug_key(lex, s):
    """Ingredient set of a drug mention. An unknown multi-part name ('Polyethylene glycol 3350 with electrolytes',
    'Codeine medications') is split on with / and / , / '/', and each part is looked up by its longest known prefix,
    the same rule build_lexicons.py uses for openFDA generic names. Unresolvable parts are kept as written."""
    c = lex.drug_canonical(s) if lex is not None else None
    if c:
        return ingredients(c)
    out = set()
    for part in re.split(r",| with | and |/|;", WS.sub(" ", s.lower()).strip()):
        words = part.strip(" .").split()
        hit = None
        for k in range(len(words), 0, -1):
            hit = lex.drug_canonical(" ".join(words[:k])) if lex is not None else None
            if hit:
                break
        if hit:
            out |= ingredients(hit)
        elif words:
            out.add(" ".join(words))
    return out or {WS.sub(" ", s.lower()).strip()}


def _greedy(preds, golds, ok):
    used, tp = set(), 0
    for p in preds:
        for j, g in enumerate(golds):
            if j not in used and ok(p, g):
                used.add(j)
                tp += 1
                break
    return tp


def score_record(gold, pred, lex, strict=False):
    """Counts {kind: (tp, n_pred, n_gold)} for kinds drug / adr / rel."""
    t = gold["text"]
    out = {}
    # entities
    gd = [[(d["start"], d["end"])] for d in gold["drugs"]]
    pd_ = [(d["start"], d["end"]) for d in pred.get("drugs", [])]
    out["drug"] = (_greedy(pd_, gd, lambda p, g: _span_match(t, p, g, strict)), len(pd_), len(gd))
    ga = [_gold_adr_spans(a) for a in gold["adrs"]]
    pa = [(a["start"], a["end"]) for a in pred.get("adrs", [])]
    out["adr"] = (_greedy(pa, ga, lambda p, g: _span_match(t, p, g, strict)), len(pa), len(ga))
    # relations
    gr = [(ingredients(r["drug"]), ga[r["adr"]]) for r in gold["relations"]]
    seen, pr = set(), []
    for r in pred.get("relations", []):
        k = (frozenset(drug_key(lex, r["drug"])), r["adr_start"], r["adr_end"])
        if k not in seen:                                   # a duplicate prediction is one prediction
            seen.add(k)
            pr.append((set(k[0]), (r["adr_start"], r["adr_end"])))
    out["rel"] = (_greedy(pr, gr, lambda p, g: bool(p[0] & g[0]) and _span_match(t, p[1], g[1], strict)),
                  len(pr), len(gr))
    return out


def prf(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def score(golds, preds, lex, strict=False, kinds=("drug", "adr", "rel"), boot=0, seed=0):
    """Micro P/R/F1 over records. preds: dict id -> prediction (a missing id = predicted nothing).
    boot>0 adds a 95% CI for F1 from a document bootstrap."""
    per = [score_record(g, preds.get(g["id"], {}), lex, strict) for g in golds]
    res = {}
    for k in kinds:
        arr = np.array([c[k] for c in per], dtype=float)
        p, r, f = prf(*arr.sum(0))
        row = {"P": p, "R": r, "F1": f, "tp": int(arr[:, 0].sum()), "pred": int(arr[:, 1].sum()),
               "gold": int(arr[:, 2].sum())}
        if boot:
            rng = np.random.default_rng(seed)
            fs = [prf(*arr[rng.integers(0, len(arr), len(arr))].sum(0))[2] for _ in range(boot)]
            row["F1_lo"], row["F1_hi"] = np.percentile(fs, [2.5, 97.5])
        res[k] = row
    return res


def errors(gold, pred, lex, strict=False):
    """Per-record error listing for the gallery: missed gold relations and false-positive predictions."""
    t = gold["text"]
    ga = [_gold_adr_spans(a) for a in gold["adrs"]]
    gr = [(ingredients(r["drug"]), ga[r["adr"]], gold["adrs"][r["adr"]]["text"]) for r in gold["relations"]]
    pr = []
    for r in pred.get("relations", []):
        pr.append((drug_key(lex, r["drug"]), (r["adr_start"], r["adr_end"]), r["adr_text"], r["drug"]))
    used_g, fps = set(), []
    for p in pr:
        hit = None
        for j, g in enumerate(gr):
            if j not in used_g and p[0] & g[0] and _span_match(t, p[1], g[1], strict):
                hit = j
                break
        if hit is None:
            fps.append(f"{p[3]} -> {p[2]}")
        else:
            used_g.add(hit)
    misses = [f"{' / '.join(sorted(g[0]))} -> {g[2]}" for j, g in enumerate(gr) if j not in used_g]
    return {"missed": misses, "false_pos": fps}


def other_type_of_fp(gold, pred):
    """For each predicted ADR span that matches no gold ADR: which gold type does it overlap, if any?
    (CADEC marks indications as Disease and pre-existing complaints as Symptom.)"""
    t = gold["text"]
    ga = [_gold_adr_spans(a) for a in gold["adrs"]]
    out = defaultdict(int)
    for a in pred.get("adrs", []):
        s = (a["start"], a["end"])
        if any(_span_match(t, s, g, False) for g in ga):
            continue
        typ = next((o["type"] for o in gold.get("other", []) if any(_overlap(s, tuple(x)) for x in o["spans"])),
                   "not annotated")
        out[typ] += 1
    return dict(out)


def _key(t):
    return WS.sub(" ", t.lower()).strip(" .,;:!?\"'")


def dedup_mentions(gold, pred):
    """Concept-style view of one record: a reaction string repeated in the same post counts ONCE, on both sides.
    CADEC annotates every mention ('pain' three times = three gold ADRs) while an LLM lists each reaction once,
    so mention-level recall punishes the LLM for not repeating itself. Returns (gold', pred')."""
    import copy
    g = copy.deepcopy(gold)
    first, keep = {}, []
    for a in g["adrs"]:
        k = _key(a["text"])
        if k not in first:
            first[k] = len(keep)
            keep.append(a)
    idx = {i: first[_key(a["text"])] for i, a in enumerate(g["adrs"])}
    g["relations"] = [{"drug": d, "adr": a} for d, a in sorted({(r["drug"], idx[r["adr"]]) for r in g["relations"]})]
    g["adrs"] = keep
    p = copy.deepcopy(pred)
    seen, rels = set(), []
    for r in p.get("relations", []):
        k = (r["drug"].lower(), _key(r["adr_text"]))
        if k not in seen:
            seen.add(k)
            rels.append(r)
    p["relations"] = rels
    return g, p
