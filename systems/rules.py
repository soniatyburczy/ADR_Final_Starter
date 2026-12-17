"""Dictionaries + spaCy + rules. Entirely deterministic.

The baseline's dictionary matcher finds candidate reactions, then a stack of filters removes the
candidates that the guideline says are not ADRs. Every filter can be turned on/off, so each one can be ablated:

    use_condition     drop the reason for taking the drug (review's condition field + drug->condition table)
    use_preexisting   drop reactions introduced as history/indication ("for my X", "diagnosed with X")
    use_negation      drop negated reactions ("no weight gain", "didn't have any nausea")
    use_efficacy      drop reactions in benefit / loss-of-efficacy sentences ("my pain is gone", "not as effective")
    use_hypothetical  drop warnings and fears ("can cause liver damage", "worried about weight gain")
    use_stoplist      drop words that are almost never ADRs in reviews ("pregnancy", "scared") and named diagnoses
    use_lay           add regex hits for lay phrasings the dictionary misses ("gained 15 pounds", "couldn't sleep")
    dedup             predict each reaction string once per review

"""
import csv
import re
from collections import defaultdict
from pathlib import Path

import spacy
from spacy.tokens import Span
from spacy.util import filter_spans

from adrkit.lexicon import Lexicon, norm

LEX_DIR = Path(__file__).resolve().parent.parent / "data" / "lexicons"

# ── cue lists ────────────────────────────────────────────────────────────────────────────────────────────────
NEG_CUES = {"no", "not", "never", "without", "n't", "nor", "none", "zero", "neither", "nothing", "free",
            "didnt", "dont", "doesnt", "havent", "hasnt", "wasnt", "isnt", "lack"}
# a negation cue stops applying once one of these appears between it and the reaction
SCOPE_BREAK = {"but", "however", "although", "though", "except", "yet", "until", ";", ".", "!", "?", "and then"}

INDICATION_CUES = [r"\bfor (my|the|his|her|severe|chronic|bad)?\s*$", r"\bto (treat|help|control|manage|prevent|stop|ease|relieve)( my| the| his| her)?\s*$",
                   r"\b(diagnosed with|suffer(ed|ing)? (from|with)|history of|prescribed (it |this )?for|take (it|this) for|"
                   r"taking (it|this) for|treat(ing|ment of)?|struggl(ed|ing) with|deal(ing|t)? with|battl(ed|ing))\s*(my|the|a|an|severe|chronic|bad)?\s*$"]
INDICATION_RE = [re.compile(p, re.I) for p in INDICATION_CUES]

BENEFIT_RE = re.compile(
    r"\b(gone|went away|go away|disappeared|cleared( up)?|clear(er)?|relie(f|ved?)|helped|helps|helping|"
    r"better|improved?|improvement|cured?|under control|controls?|got rid of|no longer|eliminated|reduced|"
    r"lessened|stopped my|fixed|worked|works|life ?saver|miracle|night and day)\b", re.I)
EFFICACY_LOSS_RE = re.compile(
    r"\b(not as effective|less effective|stopped working|quit working|doesn'?t work|didn'?t work|did not work|"
    r"does not work|no longer work|wore off|wears off|not working|came back|returned|is back|still (have|had|get))\b",
    re.I)
CONTRAST_RE = re.compile(r"\b(but|however|although|though|side effects?|except|unfortunately|downside)\b", re.I)

HYPO_RE = re.compile(
    r"\b(can|could|may|might|would|will) (cause|lead to|give you|result in)|\brisk of|\bwarn(ed|ing|s)?\b|"
    r"\b(worried|afraid|scared|fear|concerned|nervous) (about|of|that)|\bin case\b|\bif (you|i|it|this)\b|"
    r"\bpossible\b|\bpotential\b|\bread (about|that)|\bheard\b|\bprevent\b|\bavoid\b", re.I)

# frequent dictionary hits that in reviews are almost always circumstances, emotions about the drug, or conditions
STOPLIST = {"pregnancy", "pregnant", "infection", "scared", "worry", "worried", "fearing", "fear", "shocked",
            "strain", "tension", "cancer", "injury", "surgery", "stress", "sad", "upset", "sick", "ill",
            "polyps", "disease", "disorder", "condition", "symptoms", "problem", "problems", "issue", "issues"}

# named diagnoses: in reviews these are almost always why the person takes a drug or what they already have
DIAGNOSIS_RE = re.compile(r"(itis|osis)$|\b(disease|syndrome|disorder|cancer|tumou?r|fibromyalgia|gerd|ibs|pms|"
                          r"ulcer|lyme|diabetes|copd|asthma|adhd|bipolar|schizophrenia|polyps|gist)\b", re.I)

# lay phrasings the dictionary misses (recall layer, option use_lay)
LAY_PATTERNS = [
    r"\b(gained|put on|gaining) (about |at least |almost |over |like )?(\d+|a lot of|a little|so much|some|tons of)? ?(pounds|lbs|kgs?|weight)\b",
    r"\b(lost|losing|dropped) (about |at least |almost |over )?\d+( to \d+)? ?(pounds|lbs|kgs?)\b",
    r"\b(killed|lost|kills|no|zero|decreased|lower(ed)?|loss of( my)?) (my |all )?(sex drive|libido)\b",
    r"\bsex drive (has been|is|was) [\w ]{0,20}?(gone|non-?existent|zero|low)\b",
    r"\b(couldn'?t|could not|can'?t|cannot|unable to|not able to|not being able to) (fall )?(sleep|stay asleep)\b",
    r"\b(up all night|keeps? me (up|awake)|kept me (up|awake))\b",
    r"\bhair (has |is |was )?(fallen|falling|fell|coming|came) out\b",
    r"\b(stomach|head|joints?|muscles?|back|chest|legs?|body|everything) (hurts?|hurt|ached|aches)\b",
    r"\b(very |extremely |so |really |more )?(moody|emotional|weepy|irritable)\b",
    r"\b(spotted|spotting|bled|bleeding)( lightly| heavily| constantly| non-?stop)?\b",
    r"\bperiods? (is|are|was|were|got|became) (longer|heavier|irregular|unpredictable)\b",
    r"\b(breaking|broke|broken) out\b",
    r"\b(feel|felt|feeling) like a zombie\b",
    r"\b(no|zero|lost( all)?( of)?( my)?) (energy|motivation)\b",
]
LAY_RE = [re.compile(p, re.I) for p in LAY_PATTERNS]

# words that carry no condition identity when comparing a reaction to a condition name
GENERIC = {"disorder", "disease", "syndrome", "chronic", "acute", "severe", "symptoms", "symptom", "major",
           "the", "of", "and", "with", "in", "a", "an", "pain", "condition", "type", "related", "induced",
           "prevention", "general", "mild", "moderate"}


def _stem(w):
    w = w.lower()
    for suf in ("ies", "es", "s", "ing", "ed"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _content(text):
    return {_stem(w) for w in re.findall(r"[a-z]+", text.lower()) if w not in GENERIC and len(w) > 2}


def to_prediction(rid, drugs, adrs, rels):
    return {"id": rid,
            "drugs": [{"start": d.start_char, "end": d.end_char, "text": d.text} for d in drugs],
            "adrs": [{"start": a.start_char, "end": a.end_char, "text": a.text} for a in adrs],
            "relations": rels}


class Rules:
    def __init__(self, use_condition=True, use_preexisting=True, use_negation=True, use_efficacy=True,
                 use_hypothetical=True, use_stoplist=True, use_lay=True, dedup=True, neg_window=5, max_indications=8,
                 **_ignored):
        self.opt = dict(use_condition=use_condition, use_preexisting=use_preexisting, use_negation=use_negation,
                        use_efficacy=use_efficacy, use_hypothetical=use_hypothetical, use_stoplist=use_stoplist,
                        use_lay=use_lay, dedup=dedup)
        self.neg_window, self.max_ind = neg_window, max_indications
        self.nlp = spacy.load("en_core_web_sm", disable=["ner"])
        self.lex = Lexicon.load()
        self.matcher = self.lex.phrase_matcher(self.nlp)
        self.indications = self._load_indications()

    # ── resources ──
    def _load_indications(self):
        by = defaultdict(list)
        with open(LEX_DIR / "indications.tsv") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                by[r["drug_canonical"]].append((int(r["n_reviews"] or 0), r["condition"]))
        return {d: [c for _, c in sorted(v, reverse=True)] for d, v in by.items()}

    def _conditions(self, rec):
        """Condition names this review's drug is taken for: the record's own field first, then the table."""
        conds = []
        if rec.get("condition"):
            conds.append(rec["condition"])
        canon = self.lex.drug_canonical(rec.get("subject_name") or "")
        if canon:
            conds += self.indications.get(canon, [])[: self.max_ind]
        return conds

    # ── filters: each returns True when the candidate should be dropped ──
    def _is_condition(self, a, conds):
        at = norm(a.text)
        a_can = self.lex.adr_canonical(a.text)
        a_words = _content(a.text)
        for c in conds:
            c_n = norm(c)
            if at == c_n or (a_can and a_can == self.lex.adr_canonical(c)):
                return True
            if a_words and a_words & _content(c):      # "migraine headaches" ~ "Migraine", "chronic constipation"
                return True
            if c_n == "pain" and a_can and "pain" in at:  # pain relievers: any pain is the indication
                return True
        return False

    def _left(self, a, n=8):
        """Lowercased text of the sentence from its start up to the candidate, at most n tokens back."""
        start = max(a.sent.start, a.start - n)
        return a.doc[start:a.start].text.lower()

    def _is_preexisting(self, a):
        left = self._left(a)
        return any(p.search(left) for p in INDICATION_RE)

    def _is_negated(self, a):
        toks = a.doc[max(a.sent.start, a.start - self.neg_window):a.start]
        for t in reversed(toks):                         # walk left from the reaction until a scope break
            low = t.lower_.replace("’", "'")
            if low in SCOPE_BREAK or t.is_punct and low in {".", ";", "!", "?", ","}:
                if low == ",":
                    continue                            # "no nausea, headache or cramps": commas keep the scope
                return False
            if low in NEG_CUES or low.endswith("n't"):
                return True
        # dependency negation: "the drug did not give me nausea"
        head = a.root.head
        return any(c.dep_ == "neg" for c in head.children) and head.i < a.start and head.sent == a.sent

    def _in_benefit_sentence(self, a):
        s = a.sent.text
        if EFFICACY_LOSS_RE.search(s):
            return True
        if BENEFIT_RE.search(s) and not CONTRAST_RE.search(s):
            return True
        return False

    def _is_hypothetical(self, a):
        return bool(HYPO_RE.search(self._left(a, 10)))

    # ── main ──
    def __call__(self, rec):
        text = rec["text"]
        subject = rec.get("subject_name")
        doc = self.nlp(text)
        spans = [Span(doc, s, e, label=m) for m, s, e in self.matcher(doc)]
        if self.opt["use_lay"]:
            for rx in LAY_RE:
                for m in rx.finditer(text):
                    sp = doc.char_span(m.start(), m.end(), label="ADR", alignment_mode="expand")
                    if sp is not None:
                        spans.append(sp)
        spans.sort(key=lambda s: s.label_ != "DRUG")       # drug hits win ties; filter_spans prefers longer spans
        ents = filter_spans(spans)
        drugs = [e for e in ents if e.label_ == "DRUG"]
        cands = [e for e in ents if e.label_ == "ADR"]
        conds = self._conditions(rec) if self.opt["use_condition"] else []

        keep, seen = [], set()
        for a in cands:
            if self.opt["use_stoplist"] and (norm(a.text) in STOPLIST or DIAGNOSIS_RE.search(norm(a.text))):
                continue
            if self.opt["use_condition"] and self._is_condition(a, conds):
                continue
            if self.opt["use_preexisting"] and self._is_preexisting(a):
                continue
            if self.opt["use_negation"] and self._is_negated(a):
                continue
            if self.opt["use_efficacy"] and self._in_benefit_sentence(a):
                continue
            if self.opt["use_hypothetical"] and self._is_hypothetical(a):
                continue
            k = norm(a.text)
            if self.opt["dedup"] and k in seen:
                continue
            seen.add(k)
            keep.append(a)

        rels = []
        for a in keep:
            if subject:
                targets = [subject]
            else:                                          # no reviewed drug: drugs in the same sentence,
                targets = sorted({d.text for d in drugs if d.sent == a.sent})
                if not targets and drugs:                  # else the nearest drug anywhere in the text
                    targets = [min(drugs, key=lambda d: abs(d.start_char - a.start_char)).text]
            for d in targets:
                rels.append({"drug": d, "adr_start": a.start_char, "adr_end": a.end_char, "adr_text": a.text})
        return to_prediction(rec["id"], drugs, keep, rels)
