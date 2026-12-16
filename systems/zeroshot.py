"""Zero-shot system: pretrained, label-driven models decide which candidate phrases are ADRs.
None of the models is trained or fine-tuned by us, none is an LLM.

1. Candidates. GLiNER (span model driven by label names, low threshold) proposes symptom spans and tags drugs.
   Any GLiNER checkpoint works, e.g. the general urchade/gliner_medium-v2.1 or the biomedical
   Ihor/gliner-biomed-base-v1.0. (The kit's dictionary can add candidates too: candidates="both".)
2. Decision, with one or both verifiers (a candidate must pass every verifier that is on):
   - NLI zero-shot classification. Premise: the candidate's sentence and the one before it, prefixed with the
     drug and the condition it is taken for. Each candidate is scored against several label hypotheses
     ("{span} is a side effect {who} experienced from the medication", "... the illness ... taken to treat", ...);
     kept when the side-effect label wins and its entailment probability clears nli_threshold.
   - GLiREL zero-shot relation classification (relation="glirel"). Entities: the reviewed drug (prefixed as
     "Review of X:") plus the drugs GLiNER tagged, and the candidate. Kept when, for some drug, the top relation
     drug -> candidate is the side-effect label (rel_labels[0]) with score >= rel_threshold.

Chosen on drugscom/cadec/ade dev (tools/zs2_sweep.py): biomedical GLiNER at 0.3, NLI with "someone", and GLiREL,
all required to agree: drugscom 0.557, cadec 0.711, ade 0.447 (previous medium GLiNER + NLI "the writer": 0.464,
0.743, 0.134). "the writer" assumed the writer is the patient, which is false for case reports (ADE).

Every reaction is attributed to the reviewed drug (subject_name). Records without one (ADE case-report sentences)
use the drugs GLiNER tags in the text: the nearest one in the same sentence, else the nearest in the record.

Options (run_system.py --options):
    model           GLiNER id                                  default Ihor/gliner-biomed-base-v1.0
    threshold       GLiNER span score                          default 0.3
    adr_labels      GLiNER labels that make a candidate        default ["symptom", "side effect"]
    decoys          other GLiNER labels (spans dropped)        default ["disease", "drug"]
    candidates      "gliner", "lexicon" or "both"              default "gliner"
    nli             verify with NLI                            default True
    nli_model       NLI id                                     default MoritzLaurer/deberta-v3-base-zeroshot-v2.0
    mode            "labels" (pick the best label) or "single"  default "labels"
    nli_threshold   minimum P(entailment) of the side-effect label   default 0.5
    context         put drug + condition in the premise        default True
    who             who experienced it, in the hypotheses      default "someone" ("the writer" fails on ADE)
    relation        None or "glirel"                           default "glirel"
    glirel_model    GLiREL id                                  default jackboyla/glirel-large-v0
    rel_labels      relation labels, side-effect label first   default see REL_LABELS
    rel_threshold   minimum score of the side-effect relation  default 0.0
"""
import re

import spacy
import torch
from gliner import GLiNER
from spacy.tokens import Span
from spacy.util import filter_spans

from adrkit.lexicon import Lexicon

DEFAULT_MODEL = "Ihor/gliner-biomed-base-v1.0"
DEFAULT_NLI = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
DEFAULT_GLIREL = "jackboyla/glirel-large-v0"
ADR_HYP = "{span} is a side effect {who} experienced from the medication."
OTHER_HYPS = ["{span} is the illness the medication is taken to treat.",
              "{span} got better or went away.",
              "{Who} did not have {span}."]
REL_LABELS = ["causes side effect", "is used to treat", "prevents"]
MAX_WORDS = 250                     # GLiNER's window is 384 subword tokens; stay well under it
SENT_RE = re.compile(r"[^.!?\n]+[.!?\n]*")
TOKEN_RE = re.compile(r"\w+(?:[-_]\w+)*|\S")   # GLiREL's own tokenizer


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


def _load_glirel(model_id):
    """GLiREL.from_pretrained breaks with newer huggingface_hub (it requires `proxies` and `resume_download`,
    which the hub no longer passes). Download the two files ourselves and load from the local folder."""
    from pathlib import Path
    from glirel import GLiREL
    from huggingface_hub import hf_hub_download
    if not Path(model_id).is_dir():
        hf_hub_download(repo_id=model_id, filename="glirel_config.json")
        model_id = str(Path(hf_hub_download(repo_id=model_id, filename="pytorch_model.bin")).parent)
    return GLiREL._from_pretrained(model_id=model_id, revision=None, cache_dir=None, force_download=False,
                                   proxies=None, resume_download=False, local_files_only=True, token=None)


def _tok_range(toks, s, e):
    """Inclusive token indices [first, last] covering characters [s, e), or None."""
    idx = [i for i, (a, b) in enumerate(toks) if a < e and s < b]
    return [idx[0], idx[-1]] if idx else None


class ZeroShot:
    def __init__(self, model=DEFAULT_MODEL, threshold=0.3, adr_labels=("symptom", "side effect"),
                 decoys=("disease", "drug"), candidates="gliner", nli=True, nli_model=DEFAULT_NLI,
                 mode="labels", nli_threshold=0.5, context=True, who="someone", relation="glirel",
                 glirel_model=DEFAULT_GLIREL, rel_labels=REL_LABELS, rel_threshold=0.0, **_ignored):
        torch.manual_seed(0)
        self.candidates, self.threshold = candidates, threshold
        self.nli, self.mode, self.nli_threshold, self.context, self.who = nli, mode, nli_threshold, context, who
        self.relation, self.rel_labels, self.rel_threshold = relation, list(rel_labels), rel_threshold
        self.set_labels(adr_labels, decoys)
        if candidates in ("gliner", "both"):
            self.gliner = GLiNER.from_pretrained(model)
            self.gliner.eval()
        if candidates in ("lexicon", "both"):
            self.nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer", "tagger"])
            self.lex = Lexicon.load()
            self.matcher = self.lex.phrase_matcher(self.nlp)
        if nli:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(nli_model)
            self.clf = AutoModelForSequenceClassification.from_pretrained(nli_model).eval()
            labs = {k.lower(): v for k, v in self.clf.config.label2id.items()}
            self.entail = next(v for k, v in labs.items() if k.startswith("entail"))
        if relation == "glirel":
            self.glirel = _load_glirel(glirel_model)
            self.glirel.eval()

    def set_labels(self, adr_labels, decoys):
        self.keep = set(adr_labels)
        self.labels = list(adr_labels) + [d for d in decoys if d not in self.keep]
        self.drug_label = "drug" if "drug" in self.labels else None

    # ── candidates ──
    def candidate_spans(self, text):
        """[(start, end, score)] without duplicates (longer spans win overlaps); drugs go to self._drug_spans."""
        found, self._drug_spans = [], []
        if self.candidates in ("gliner", "both"):
            for off, chunk in _chunks(text):
                if chunk.strip():
                    for e in self.gliner.predict_entities(chunk, self.labels, threshold=self.threshold,
                                                          flat_ner=True):
                        if e["label"] in self.keep:
                            found.append((off + e["start"], off + e["end"], e["score"]))
                        elif e["label"] == self.drug_label:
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
        """NLI, for each candidate: (P(entail) of the side-effect hypothesis, whether it beats the other labels)."""
        text = rec["text"]
        sents = [(m.start(), m.end()) for m in SENT_RE.finditer(text)]
        hyps = [ADR_HYP] + (OTHER_HYPS if self.mode == "labels" else [])
        who = self.who
        pairs = []
        for s, t, _ in cands:
            prem = self.premise(rec, sents, s)
            pairs += [(prem, h.format(span=text[s:t], who=who, Who=who[:1].upper() + who[1:])) for h in hyps]
        probs = self.entail_probs(pairs)
        k = len(hyps)
        res = []
        for i in range(len(cands)):
            row = probs[i * k:(i + 1) * k]
            res.append((row[0], row[0] >= max(row)))
        return res

    # ── GLiREL ──
    def relation_scores(self, rec, cands, drug_spans):
        """GLiREL, for each candidate: (best side-effect relation score from any drug, whether side effect is the
        top relation for that drug). Candidates in a chunk with no drug entity get (None, True): no evidence."""
        text, subject = rec["text"], rec.get("subject_name")
        prefix = f"Review of {subject}: " if subject else ""
        res = {}
        for off, chunk in _chunks(text):
            in_chunk = [(i, s, t) for i, (s, t, _) in enumerate(cands) if off <= s < off + len(chunk)]
            if not in_chunk:
                continue
            full = prefix + chunk
            shift = len(prefix) - off                       # review offset -> offset in `full`
            toks = [(m.start(), m.end()) for m in TOKEN_RE.finditer(full)]
            words = [full[a:b] for a, b in toks]
            drugs = []
            if subject:
                r = _tok_range(toks, len("Review of "), len("Review of ") + len(subject))
                if r:
                    drugs.append(r)
            for s, t in drug_spans:
                if off <= s < off + len(chunk):
                    r = _tok_range(toks, s + shift, t + shift)
                    if r and r not in drugs:
                        drugs.append(r)
            cand_rng = {}
            for i, s, t in in_chunk:
                r = _tok_range(toks, s + shift, t + shift)
                if r and not any(r[0] <= d[1] and d[0] <= r[1] for d in drugs):
                    cand_rng[i] = r
            if not drugs:
                res.update({i: (None, True) for i, _, _ in in_chunk})
                continue
            ner = [[a, b, "DRUG", " ".join(words[a:b + 1])] for a, b in drugs] + \
                  [[a, b, "SYMPTOM", " ".join(words[a:b + 1])] for a, b in cand_rng.values()]
            with torch.no_grad():
                rels = self.glirel.predict_relations(words, self.rel_labels, threshold=0.0, ner=ner, top_k=1)
            for i, (a, b) in cand_rng.items():
                best, wins = 0.0, False
                for r in rels:
                    h, tl = r["head_pos"], r["tail_pos"]       # [start, end) token positions
                    if not (tl[0] <= b and a <= tl[1] - 1):
                        continue
                    if not any(h[0] <= d[1] and d[0] <= h[1] - 1 for d in drugs):
                        continue
                    if r["label"] == self.rel_labels[0]:
                        wins = True
                        best = max(best, r["score"])
                res[i] = (best, wins)
        return [res.get(i, (None, True)) for i in range(len(cands))]

    def decide(self, cands, nli_scores=None, rel_scores=None):
        keep = []
        for i, c in enumerate(cands):
            if nli_scores is not None:
                p, wins = nli_scores[i]
                if not (wins and p >= self.nli_threshold):
                    continue
            if rel_scores is not None:
                sc, wins = rel_scores[i]
                if not wins or (sc is not None and sc < self.rel_threshold):
                    continue
            keep.append(c)
        return keep

    def __call__(self, rec):
        text, subject = rec["text"], rec.get("subject_name")
        cands = self.candidate_spans(text)
        drugs = sorted(set(self._drug_spans))
        if cands:
            nli_s = self.adr_scores(rec, cands) if self.nli else None
            rel_s = self.relation_scores(rec, cands, drugs) if self.relation == "glirel" else None
            cands = self.decide(cands, nli_s, rel_s)
        adrs = [{"start": s, "end": t, "text": text[s:t]} for s, t, _ in cands]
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
