"""The baseline you must beat: dictionary lookup, every reaction blamed on the reviewed drug.

It finds the words and understands nothing: indications, benefits and negated reactions all come out as ADRs.
Read it, because to_prediction() and the matcher are reusable.
"""
import spacy
from spacy.tokens import Span
from spacy.util import filter_spans

from adrkit.lexicon import Lexicon


def to_prediction(rid, drugs, adrs, subject):
    """spaCy Spans -> prediction dict, relation rule: reaction -> reviewed drug, else every drug in its sentence."""
    rels = []
    for a in adrs:
        targets = [subject] if subject else [d.text for d in drugs if d.sent == a.sent]
        for d in targets:
            rels.append({"drug": d, "adr_start": a.start_char, "adr_end": a.end_char, "adr_text": a.text})
    return {"id": rid,
            "drugs": [{"start": d.start_char, "end": d.end_char, "text": d.text} for d in drugs],
            "adrs": [{"start": a.start_char, "end": a.end_char, "text": a.text} for a in adrs],
            "relations": rels}


class Baseline:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm", disable=["ner"])
        self.lex = Lexicon.load()
        self.matcher = self.lex.phrase_matcher(self.nlp)

    def __call__(self, rec):
        doc = self.nlp(rec["text"])
        spans = [Span(doc, s, e, label=m) for m, s, e in self.matcher(doc)]
        spans.sort(key=lambda s: s.label_ != "DRUG")       # a drug hit beats an ADR hit of the same length
        ents = filter_spans(spans)
        return to_prediction(rec["id"], [e for e in ents if e.label_ == "DRUG"],
                             [e for e in ents if e.label_ == "ADR"], rec.get("subject_name"))
