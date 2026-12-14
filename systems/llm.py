"""A local LLM through Ollama (adrkit.ollama_client). Every prediction carries the reply in "raw".

The model reads the review and returns the reactions as phrases copied from the text, each with the drug it is
blamed on. adrkit.evalu.anchor() turns each phrase into character offsets; a phrase that cannot be found is
shortened until it can, and dropped otherwise.

Options (run_system.py --options):
    model              Ollama tag                      default env ADR_LLM_MODEL or qwen3.5:4b-nvfp4
    fewshot            include the worked examples     default True
    use_condition      tell the model the review's condition (the reason for taking the drug)   default True
    guideline          include the full not-an-ADR list   default True
    cache              reuse replies stored in cache/llm/  default True (the hybrid reads the same cache)

"""
import hashlib
import json
import os
import re
from pathlib import Path

from adrkit.evalu import anchor, drug_key
from adrkit.lexicon import Lexicon
from adrkit.ollama_client import chat, parse_json

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache" / "llm"
DEFAULT_MODEL = os.environ.get("ADR_LLM_MODEL", "qwen3.5:4b-nvfp4")

SYSTEM = "You are a careful drug-safety analyst. You extract adverse drug reactions from patient reviews and reply with JSON only."

GUIDELINE = """An adverse drug reaction (ADR) is something the writer (or the person they write about) actually experienced and blames on a drug they took.

NOT an ADR, never list these:
- the reason for taking the drug (the condition it treats)
- a benefit or improvement ("my pain is gone", "I sleep better")
- loss of efficacy ("it stopped working", "my anxiety came back", symptoms of the condition getting worse because the drug is not working)
- symptoms that returned after stopping the drug
- warnings or fears about something not experienced ("it can cause liver damage", "I was worried about weight gain")
- things that did not happen ("no side effects", "no weight gain")
- vague side effects with no named reaction ("the side effects were awful")
- complaints the writer had before, or does not blame on any drug
- cost, insurance, dosing, or how the drug is taken

DO list:
- withdrawal symptoms from stopping a drug (blame them on that drug)
- mild or temporary reactions
- each distinct reaction separately: "muscle pain and fatigue" is two reactions
- reactions in everyday words ("couldn't sleep", "felt like a zombie", "gained 15 pounds")
- if a reaction is blamed on a different drug named in the review, give that drug's name"""

SHOT_GUIDE = """Copy each reaction EXACTLY as it is written in the review, as a short phrase (usually 1-6 words): the symptom itself, not the whole sentence. Do not paraphrase, do not fix spelling, do not add words."""

FEWSHOT = [
    {"drug": "Atorvastatin", "condition": "High Cholesterol",
     "text": "Started this for my cholesterol and it dropped 40 points. But within a month I had terrible leg cramps and felt exhausted all the time. No stomach problems at least.",
     "out": {"reactions": [{"text": "terrible leg cramps", "drug": "Atorvastatin"},
                           {"text": "felt exhausted all the time", "drug": "Atorvastatin"}]}},
    {"drug": "Sertraline", "condition": "Depression",
     "text": "Zoloft helped my depression a lot. When my doctor switched me off it too fast I had brain zaps and was dizzy for two weeks. The Wellbutrin she added gave me dry mouth. My anxiety came back after a few months though.",
     "out": {"reactions": [{"text": "brain zaps", "drug": "Sertraline"},
                           {"text": "dizzy", "drug": "Sertraline"},
                           {"text": "dry mouth", "drug": "Wellbutrin"}]}},
    {"drug": "Ibuprofen", "condition": "Back Pain",
     "text": "Works great for my back pain, I can finally get through a workday. I know it can cause stomach ulcers so I take it with food. No side effects so far.",
     "out": {"reactions": []}},
]

LEAD = re.compile(r"^(i|i'm|im|i've|ive|my|me|it|was|had|have|has|got|get|felt|feel|feeling|very|really|so|a|an|the|some|extreme|extremely|bad|severe)\s+", re.I)


def _block(drug, condition, text, use_condition):
    lines = [f"Reviewed drug: {drug or 'unknown'}"]
    if use_condition and condition:
        lines.append(f"Condition it was taken for: {condition}")
    lines.append(f'Review: """{text}"""')
    return "\n".join(lines)


class LLM:
    def __init__(self, model=None, fewshot=True, use_condition=True, guideline=True, cache=True,
                 num_predict=600, **_ignored):
        self.model = model or DEFAULT_MODEL
        self.fewshot, self.use_condition, self.guideline, self.cache = fewshot, use_condition, guideline, cache
        self.num_predict = num_predict
        self.lex = Lexicon.load()
        if cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # ── prompt ──
    def build_prompt(self, rec):
        parts = []
        parts.append(GUIDELINE if self.guideline else
                     "List the adverse drug reactions the writer experienced and blames on a drug.")
        parts.append(SHOT_GUIDE)
        parts.append('Reply with JSON only, in this form: {"reactions": [{"text": "<phrase copied from the review>", "drug": "<drug name>"}]}. '
                     'If there are no adverse reactions, reply {"reactions": []}.')
        if self.fewshot:
            ex = []
            for i, s in enumerate(FEWSHOT, 1):
                ex.append(f"Example {i}\n{_block(s['drug'], s['condition'], s['text'], self.use_condition)}\n"
                          f"Answer: {json.dumps(s['out'])}")
            parts.append("\n\n".join(ex))
        parts.append("Now the real review.\n" + _block(rec.get("subject_name"), rec.get("condition"), rec["text"],
                                                       self.use_condition) + "\nAnswer:")
        return "\n\n".join(parts)

    # ── model call with on-disk cache ──
    def ask(self, prompt):
        key = hashlib.sha256(f"{self.model}\n{prompt}".encode()).hexdigest()
        path = CACHE_DIR / f"{key}.txt"
        if self.cache and path.exists():
            return path.read_text(encoding="utf-8")
        reply = chat(prompt, self.model, system=SYSTEM, num_predict=self.num_predict)
        if self.cache and reply.strip():
            path.write_text(reply, encoding="utf-8")
        return reply

    # ── reply -> spans ──
    @staticmethod
    def locate(text, phrase):
        """Offsets for a phrase. Exact (case/space-insensitive) first, then with leading filler words removed,
        then the longest run of its words that occurs in the text. None if nothing sensible is found."""
        phrase = (phrase or "").strip(" .,;:!?\"'")
        if not phrase:
            return None
        core = phrase
        while LEAD.match(core + " ") and LEAD.sub("", core) != core:
            core = LEAD.sub("", core)
        for cand in (core, phrase):                     # prefer the phrase without "I had", "my", ...
            if cand and len(cand) >= 3:
                hits = anchor(text, cand)
                if hits:
                    return hits[0]
        p = phrase
        while True:
            q = LEAD.sub("", p)
            if q == p:
                break
            p = q
            hits = anchor(text, p) if p else []
            if hits:
                return hits[0]
        words = phrase.split()
        min_n = max(1 if len(words) <= 2 else 2, (len(words) + 1) // 2)
        for n in range(len(words) - 1, min_n - 1, -1):  # longest sub-phrase keeping at least half the words
            for i in range(len(words) - n + 1):
                sub = " ".join(words[i:i + n])
                if len(sub) < 4 or LEAD.match(sub + " "):
                    continue
                hits = anchor(text, sub)
                if hits:
                    return hits[0]
        return None

    def parse(self, rec, reply):
        data = parse_json(reply) or {}
        items = data.get("reactions", []) if isinstance(data, dict) else []
        text, subject = rec["text"], rec.get("subject_name")
        rels, adrs, seen, spans = [], [], set(), []
        for it in items:
            if isinstance(it, str):
                it = {"text": it}
            if not isinstance(it, dict):
                continue
            loc = self.locate(text, it.get("text", ""))
            if loc is None:
                continue
            s, e = loc
            drug = (it.get("drug") or "").strip()
            # trust the model's drug only when it names something that appears in the review; else the subject
            if (not drug or not subject or not anchor(text, drug)
                    or drug_key(self.lex, drug) & drug_key(self.lex, subject)):
                drug = subject or drug                   # "Singulair" for subject Montelukast -> Montelukast
            if not drug:
                continue
            k = (text[s:e].lower(), drug.lower())
            if k in seen or any(s < e2 and s2 < e for _, s2, e2 in spans):
                continue                                 # same reaction again, or overlapping a kept span: one drug per span
            seen.add(k)
            spans.append((drug.lower(), s, e))
            rels.append({"drug": drug, "adr_start": s, "adr_end": e, "adr_text": text[s:e]})
            if (s, e) not in {(a["start"], a["end"]) for a in adrs}:
                adrs.append({"start": s, "end": e, "text": text[s:e]})
        return {"id": rec["id"], "drugs": [], "adrs": adrs, "relations": rels}

    def __call__(self, rec):
        prompt = self.build_prompt(rec)
        reply = self.ask(prompt)
        if parse_json(reply) is None:                    # one retry with a firmer instruction
            reply2 = chat(prompt + "\nReply with valid JSON only.", self.model, system=SYSTEM,
                          num_predict=self.num_predict)
            if parse_json(reply2) is not None:
                reply = reply2
        pred = self.parse(rec, reply)
        pred["raw"] = reply
        return pred