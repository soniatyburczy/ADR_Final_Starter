"""Zero-shot system: a pretrained NLI classifier, driven by label names, decides which candidate phrases are ADRs.
Neither model is trained or fine-tuned by us, neither is an LLM.

1. Candidates. GLiNER (span model driven by label names, low threshold) proposes symptom spans. (The kit's
   dictionary can add candidates too, but on drugscom dev that raised recall and lost more precision: 0.446 vs 0.464.)
2. Decision. Zero-shot classification with an NLI model. The premise is the candidate's sentence and the one
   before it, prefixed with the drug and the condition it is taken for. Each candidate is scored against several
   label hypotheses ("{span} is a side effect the writer experienced", "... is the illness being treated", ...).
   It is kept when the side-effect label wins and its entailment probability clears nli_threshold.
   mode="single" instead uses only the side-effect hypothesis with a threshold.

Every reaction is attributed to the reviewed drug (subject_name). Records without one (ADE case-report sentences)
use the drugs GLiNER tags in the text: the nearest one in the same sentence, else the nearest in the record.

Options (run_system.py --options):
    candidates      "gliner", "lexicon" or "both"              default "gliner"
    model           GLiNER id                                  default urchade/gliner_medium-v2.1
    threshold       GLiNER span score                          default 0.1
    nli             verify candidates with NLI                 default True
    nli_model       NLI id                                     default MoritzLaurer/deberta-v3-base-zeroshot-v2.0
    mode            "labels" (pick the best label) or "single"  default "labels"
    nli_threshold   minimum P(entailment) of the side-effect label   default 0.5
    context         put drug + condition in the premise        default True
"""
import re

import spacy
import torch
from gliner import GLiNER
from spacy.tokens import Span
from spacy.util import filter_spans
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from adrkit.lexicon import Lexicon

DEFAULT_MODEL = "urchade/gliner_medium-v2.1"
DEFAULT_NLI = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
ADR_HYP = "{span} is a side effect the writer experienced from the medication."
OTHER_HYPS = ["{span} is the illness the medication is taken to treat.",
              "{span} got better or went away.",
              "The writer did not have {span}."]
GLINER_LABELS = ["symptom", "side effect", "disease", "drug"]
GLINER_KEEP = {"symptom", "side effect"}
MAX_WORDS = 250                     # GLiNER's window is 384 subword tokens; stay well under it
SENT_RE = re.compile(r"[^.!?\n]+[.!?\n]*")


def _chunks(text):
    """(start_offset, chunk_text) pieces made of whole sentences, each under MAX_WORDS words."""
    out, cur_start, cur_end, n = [], None, None, 0
    for m in SENT_RE.finditer(text):
        w = len(m.group().split())
        if cur_start is not None and n + w > MAX_WORDS:
            out.append((cur_start, text[cur_start:cur_end]))
            cur_start, n = None, 0
        if cur_start is None:
            cur_start = m.start()
        cur_end, n = m.end(), n + w
    if cur_start is not None:
        out.append((cur_start, text[cur_start:cur_end]))
    return out


def _context(text, sents, s):
    """The sentence containing offset s, plus the sentence before it."""
    for i, (a, b) in enumerate(sents):
        if a <= s < b:
            start = sents[i - 1][0] if i > 0 else a
            return text[start:b].strip()
    return text.strip()


class ZeroShot:
    def __init__(self, candidates="gliner", model=DEFAULT_MODEL, threshold=0.1, nli=True, nli_model=DEFAULT_NLI,
                 mode="labels", nli_threshold=0.5, context=True, **_ignored):
        torch.manual_seed(0)
        self.candidates, self.threshold = candidates, threshold
        self.nli, self.mode, self.nli_threshold, self.context = nli, mode, nli_threshold, context
        if candidates in ("gliner", "both"):
            self.gliner = GLiNER.from_pretrained(model)
            self.gliner.eval()
        if candidates in ("lexicon", "both"):
            self.nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer", "tagger"])
            self.lex = Lexicon.load()
            self.matcher = self.lex.phrase_matcher(self.nlp)
        if nli:
            self.tok = AutoTokenizer.from_pretrained(nli_model)
            self.clf = AutoModelForSequenceClassification.from_pretrained(nli_model).eval()
            labs = {k.lower(): v for k, v in self.clf.config.label2id.items()}
            self.entail = next(v for k, v in labs.items() if k.startswith("entail"))

    # ── candidates ──
    def candidate_spans(self, text):
        """[(start, end, gliner_score_or_1.0)] without duplicates; longer spans win overlaps."""
        found, self._drug_spans = [], []
        if self.candidates in ("gliner", "both"):
            for off, chunk in _chunks(text):
                if chunk.strip():
                    for e in self.gliner.predict_entities(chunk, GLINER_LABELS, threshold=self.threshold,
                                                          flat_ner=True):
                        if e["label"] in GLINER_KEEP:
                            found.append((off + e["start"], off + e["end"], e["score"]))
                        elif e["label"] == "drug":
                            self._drug_spans.append((off + e["start"], off + e["end"]))
        if self.candidates in ("lexicon", "both"):
            doc = self.nlp(text)
            spans = [Span(doc, s, e, label=m) for m, s, e in self.matcher(doc)]
            spans.sort(key=lambda s: s.label_ != "DRUG")
            for sp in filter_spans(spans):
                if sp.label_ == "ADR":
                    found.append((sp.start_char, sp.end_char, 1.0))
                elif sp.label_ == "DRUG":
                    self._drug_spans.append((sp.start_char, sp.end_char))
        found.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        out, seen = [], set()
        for s, t, sc in found:
            k = text[s:t].lower().strip()
            if not k or k in seen or any(s < t2 and s2 < t for s2, t2, _ in out):
                continue
            seen.add(k)
            out.append((s, t, sc))
        return out

    # ── NLI ──
    def premise(self, rec, sents, s):
        ctx = _context(rec["text"], sents, s)
        if not self.context:
            return ctx
        head = f"A review of {rec.get('subject_name') or 'a medication'}"
        if rec.get("condition"):
            head += f", taken for {rec['condition']}"
        return f"{head}: {ctx}"

    def entail_probs(self, pairs, batch=32):
        out = []
        for i in range(0, len(pairs), batch):
            b = pairs[i:i + batch]
            enc = self.tok([p for p, _ in b], [h for _, h in b], truncation=True, max_length=256,
                           padding=True, return_tensors="pt")
            with torch.no_grad():
                out += self.clf(**enc).logits.softmax(-1)[:, self.entail].tolist()
        return out

    def adr_scores(self, rec, cands):
        """For each candidate: (P(entail) of the side-effect hypothesis, whether that label beats the others)."""
        text = rec["text"]
        sents = [(m.start(), m.end()) for m in SENT_RE.finditer(text)]
        hyps = [ADR_HYP] + (OTHER_HYPS if self.mode == "labels" else [])
        pairs = []
        for s, t, _ in cands:
            prem = self.premise(rec, sents, s)
            span = text[s:t]
            pairs += [(prem, h.format(span=span)) for h in hyps]
        probs = self.entail_probs(pairs)
        k = len(hyps)
        res = []
        for i in range(len(cands)):
            row = probs[i * k:(i + 1) * k]
            res.append((row[0], row[0] >= max(row)))
        return res

    def __call__(self, rec):
        text, subject = rec["text"], rec.get("subject_name")
        cands = self.candidate_spans(text)
        if self.nli and cands:
            scores = self.adr_scores(rec, cands)
            cands = [c for c, (p, wins) in zip(cands, scores) if p >= self.nli_threshold and wins]
        adrs = [{"start": s, "end": t, "text": text[s:t]} for s, t, _ in cands]
        drugs = sorted(set(self._drug_spans))
        rels = []
        for s, t, _ in cands:
            drug = subject or self._nearest_drug(text, drugs, s)
            if drug:
                rels.append({"drug": drug, "adr_start": s, "adr_end": t, "adr_text": text[s:t]})
        return {"id": rec["id"], "drugs": [{"start": a, "end": b, "text": text[a:b]} for a, b in drugs],
                "adrs": adrs, "relations": rels}

    @staticmethod
    def _nearest_drug(text, drugs, s):
        """Text of the drug mention nearest to offset s, preferring one in the same sentence."""
        if not drugs:
            return None
        sents = [(m.start(), m.end()) for m in SENT_RE.finditer(text)]
        sent = next(((a, b) for a, b in sents if a <= s < b), (0, len(text)))
        same = [d for d in drugs if sent[0] <= d[0] < sent[1]]
        a, b = min(same or drugs, key=lambda d: abs(d[0] - s))
        return text[a:b]
