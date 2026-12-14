"""The prediction format every system writes, and a validator.

{"id": "...",
 "drugs": [{"start": 10, "end": 16, "text": "Lipitor"}],              character offsets into the record's text
 "adrs":  [{"start": 25, "end": 35, "text": "leg cramps"}],
 "relations": [{"drug": "Lipitor", "adr_start": 25, "adr_end": 35, "adr_text": "leg cramps"}],
 "raw": "the model's reply"}                                          required for the LLM system

Offsets must slice the record's text to exactly the given string (adrkit.evalu.anchor turns a string into offsets).
"""


def spans_from_relations(rec_text, relations):
    """Fill the "adrs" list from relations when a system only produced relations."""
    seen, out = set(), []
    for r in relations:
        k = (r["adr_start"], r["adr_end"])
        if k not in seen:
            seen.add(k)
            out.append({"start": k[0], "end": k[1], "text": rec_text[k[0]:k[1]]})
    return out


def validate(pred, text):
    """List of problems in one prediction; an empty list means valid."""
    bad = []
    if not isinstance(pred, dict) or "id" not in pred:
        return ["not an object with an id"]
    for key in ("drugs", "adrs"):
        for x in pred.get(key, []):
            try:
                if text[x["start"]:x["end"]] != x["text"]:
                    bad.append(f"{key}: offsets {x['start']},{x['end']} do not slice to {x['text']!r}")
            except (KeyError, TypeError):
                bad.append(f"{key}: malformed item {x!r}")
    if not isinstance(pred.get("relations"), list):
        return bad + ["relations is missing"]
    for r in pred["relations"]:
        try:
            if not r["drug"] or text[r["adr_start"]:r["adr_end"]] != r["adr_text"]:
                bad.append(f"relation offsets do not slice to {r['adr_text']!r}")
        except (KeyError, TypeError):
            bad.append(f"malformed relation {r!r}")
    return bad
