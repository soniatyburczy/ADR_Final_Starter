"""Hybrid: three LLM prompt variants vote, then the rules system vetoes.

1. LLM ensemble. The same local model is run with three prompt variants (the main prompt, the prompt without the
   few-shot examples, the prompt without the condition line). Replies come from the shared cache (cache/llm/), so
   the variants already run for the LLM system and its experiments cost nothing.
2. Vote. A reaction is kept when at least `min_votes` variants give an overlapping span; the main prompt's span
   is preferred. Small models are sensitive to the exact prompt wording, and each variant makes its own mistakes,
   so agreement filters them out.
3. Rules veto. Each surviving reaction is checked with the rules system's filters (systems/rules.py) and dropped
   if one of the enabled filters rejects it: "hypothetical" (warnings, fears), "stoplist" (named diagnoses and
   non-ADR words), and optionally "condition", "negation", "efficacy", "preexisting".

Tried and dropped (drugscom dev): the LLM verifying the rules system's leftover candidates added more false
positives than it recovered (0.737 -> 0.707): asked about one word at a time, the model accepts words it had
correctly skipped when reading the whole review.

Options (run_system.py --options):
    variants    list of LLM option dicts                 default see VARIANTS
    min_votes   variants that must agree                 default 2
    veto        list of rules filters                    default ["hypothetical", "stoplist"]
"""
from adrkit.lexicon import norm
from systems.llm import LLM
from systems.rules import DIAGNOSIS_RE, STOPLIST, Rules

VARIANTS = [{}, {"fewshot": False}, {"use_condition": False}]
DEFAULT_VETO = ("hypothetical", "stoplist")


def _ov(a, b):
    return a["adr_start"] < b["adr_end"] and b["adr_start"] < a["adr_end"]


class Hybrid:
    def __init__(self, variants=None, min_votes=2, veto=DEFAULT_VETO, **_ignored):
        self.llms = [LLM(**v) for v in (variants or VARIANTS)]
        self.min_votes, self.veto = min_votes, set(veto)
        self.rules = Rules()

    def vetoed(self, doc, conds, s, e):
        a = doc.char_span(s, e, alignment_mode="expand")
        if a is None or len(a) == 0:
            return False
        R = self.rules
        checks = {
            "condition": lambda: R._is_condition(a, conds),
            "negation": lambda: R._is_negated(a),
            "efficacy": lambda: R._in_benefit_sentence(a),
            "hypothetical": lambda: R._is_hypothetical(a),
            "preexisting": lambda: R._is_preexisting(a),
            "stoplist": lambda: norm(a.text) in STOPLIST or bool(DIAGNOSIS_RE.search(norm(a.text))),
        }
        return any(checks[n]() for n in self.veto)

    def __call__(self, rec):
        preds = [m(rec) for m in self.llms]
        runs = [p["relations"] for p in preds]
        kept = []
        for run in runs:                                   # main variant first, so its spans are preferred
            for r in run:
                if any(_ov(r, x) for x in kept):
                    continue
                if sum(any(_ov(r, y) for y in other) for other in runs) >= self.min_votes:
                    kept.append(r)
        doc = self.rules.nlp(rec["text"])
        conds = self.rules._conditions(rec)
        rels = [r for r in kept if not self.vetoed(doc, conds, r["adr_start"], r["adr_end"])]
        adrs, seen = [], set()
        for r in rels:
            k = (r["adr_start"], r["adr_end"])
            if k not in seen:
                seen.add(k)
                adrs.append({"start": k[0], "end": k[1], "text": r["adr_text"]})
        raw = "\n---\n".join(p.get("raw", "") for p in preds)
        return {"id": rec["id"], "drugs": [], "adrs": adrs, "relations": rels, "raw": raw}
