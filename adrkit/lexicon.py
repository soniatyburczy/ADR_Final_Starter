"""Load the drug / ADR dictionaries and turn them into spaCy matchers.

    lex = Lexicon.load(tier="large", drop_common=True)
    lex.drug_canonical("Lipitor")     -> "atorvastatin"
    lex.adr_canonical("throwing up")  -> "vomiting"
"""
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

LEX_DIR = Path(__file__).resolve().parent.parent / "data" / "lexicons"


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip(" .,;:!?\"'()")


class Lexicon:
    def __init__(self, drugs, adrs, tier, drop_common, drop_ambiguous):
        self.tier, self.drop_common, self.drop_ambiguous = tier, drop_common, drop_ambiguous
        self.drug_map = self._pick(drugs, drop_common)
        self.adr_map = self._pick(adrs, False)    # 'tired', 'pain', 'itching' ARE frequent words and real ADRs
        self.ambiguous = set(self.drug_map) & set(self.adr_map)   # 'anxiety', 'diarrhea' (OTC brand names)

    @classmethod
    def load(cls, tier="large", drop_common=True, drop_ambiguous=True):
        def read(name):
            with open(LEX_DIR / name) as f:
                return list(csv.DictReader(f, delimiter="\t"))
        return cls(read("drugs.tsv"), read("adrs.tsv"), tier, drop_common, drop_ambiguous)

    def _pick(self, rows, drop_common):
        """term -> canonical. A term with several canonicals keeps the one backed by a core source, else the
        most frequent; 'tier=core' drops terms only the noisy sources know."""
        by = defaultdict(list)
        for r in rows:
            if self.tier == "core" and r["tier"] != "core":
                continue
            by[r["term"]].append(r)
        out = {}
        for term, rs in by.items():
            if drop_common and rs[0]["common_word"] == "1":   # drug brands 'Air', 'Dove', 'Degree'...
                continue
            core = [r["canonical"] for r in rs if r["tier"] == "core"]
            out[term] = Counter(core or [r["canonical"] for r in rs]).most_common(1)[0][0]
        return out

    # ── lookups ──
    def drug_canonical(self, text):
        t = norm(text)
        if t in self.drug_map:
            return self.drug_map[t]
        t2 = re.sub(r"[-_]", " ", t)
        return self.drug_map.get(t2)

    def adr_canonical(self, text):
        return self.adr_map.get(norm(text))

    def drug_terms(self):
        return [t for t in self.drug_map if not (self.drop_ambiguous and t in self.ambiguous)]

    def adr_terms(self):
        return list(self.adr_map)

    # ── spaCy ──
    def phrase_matcher(self, nlp):
        """Case-insensitive PhraseMatcher with two labels. Built with nlp.make_doc (tokenizer only) so it is
        fast for ~90K patterns."""
        from spacy.matcher import PhraseMatcher
        m = PhraseMatcher(nlp.vocab, attr="LOWER")
        m.add("DRUG", list(nlp.tokenizer.pipe(self.drug_terms(), batch_size=2000)))
        m.add("ADR", list(nlp.tokenizer.pipe(self.adr_terms(), batch_size=2000)))
        return m

    def __repr__(self):
        return (f"Lexicon(tier={self.tier}, drop_common={self.drop_common}: {len(self.drug_map):,} drug terms, "
                f"{len(self.adr_map):,} ADR terms, {len(self.ambiguous)} ambiguous)")
