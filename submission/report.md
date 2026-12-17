# Problem and data

The task is to find adverse drug reactions (ADRs) in patient-written text, i.e. given a post and (when known) the drug it reviews, return each reaction the person actually experienced and blames on a drug, as a character span, paired with that drug. The annotation guideline excludes the condition that the drug is taken for itself, benefits, loss of efficacy, warnings about reactions that an individual did not actually have, negated reactions ("no weight gain") and pre-existing complaints. Withdrawal and mild reactions do count. Systems are scored on relation F1: a predicted pair counts when its span overlaps a gold reaction and its drug resolves to the same ingredients.

There are three dev corpora, and they test different abilities:

| Corpus | Text | What it demands | Dev records |
|---|---|---|---|
| CADEC | AskaPatient forum posts written to report side effects | finding reactions | 150 |
| drugs.com | Reviews that mix benefits, indications, other drugs and cost | judging which mentions count | 60 |
| ADE | Clinical case-report sentences about patients | handling a different genre | 200 |

The hidden test is drugs.com reviews, so the drugs.com dev score matters most, but 60 reviews is a small sample. Before writing any code, I read the drugs.com gold.
Reviewers rarely use negation (e.g., "vomiting" rather than "no vomiting"). This is expected given the context: people seldom mention a side effect they didn't experience, whereas negation is common in other domains (like financial text).
The gold names drugs the way the review writes them ("fetizma", "reclipsen", "the pill"), which later turned out to matter for scoring.

# Systems

**Rules** (`systems/rules.py`). Candidate reactions come from two sources: the kit's dictionary of 27,665 reaction terms, matched with a spaCy PhraseMatcher, and about 14 regular expressions for everyday phrasing the dictionary misses ("gained 15 pounds", "couldn't sleep", "lost my sex drive"). Each candidate then passes through six filters, each with an on/off switch:

- **Condition:** drops the condition being treated, using the review's condition field and the drug's usual indications from the kit's table, matched by content words.
- **Negation:** drops a reaction with a negation cue up to five tokens to its left (cut off by "but"), or a spaCy `neg` dependency.
- **Benefit and loss of efficacy:** drops reactions in sentences describing improvement or a drug that stopped working, unless the sentence contains a contrast.
- **Hypotheticals:** drops warnings and fears ("can cause", "worried about").
- **Pre-existing:** drops complaints introduced as history ("for my X", "diagnosed with X").
- **Stoplist:** drops named diagnoses and words that are rarely reactions.

Each remaining reaction is paired with the reviewed drug or, when there is none, the nearest drug in the text. The system is entirely deterministic and processes the 1,500-review pool in about 15 seconds.

**Zero-shot** (`systems/zeroshot.py`). Three pretrained, label-driven models work in sequence; none was trained by me and none is an LLM.

1. **Candidates:** a biomedical GLiNER (`Ihor/gliner-biomed-base-v1.0`) proposes spans for the labels "symptom" and "side effect" scoring at least 0.3. The labels "disease" and "drug" act as decoys, so conditions and drug names have somewhere else to go.
2. **NLI check:** an NLI model (`MoritzLaurer/deberta-v3-base-zeroshot-v2.0`) reads the candidate's sentence and the one before it, prefixed with "A review of {drug}, taken for {condition}". It scores four hypotheses: that the span is a side effect someone experienced, the illness being treated, something that got better, or something someone did not have. The side-effect hypothesis must win and reach 0.5.
3. **Relation check:** GLiREL (`jackboyla/glirel-large-v0`) classifies the relation from each drug (the reviewed drug and any drug GLiNER tagged) to the candidate as "causes side effect", "is used to treat" or "prevents". "Causes side effect" must be the top relation.

A candidate is kept only if it passes both checks.

**LLM** (`systems/llm.py`). Qwen3.5 4B (`qwen3.5:4b-nvfp4`), run locally through Ollama, with thinking off.

- **Prompt:** the annotation guideline rewritten as instructions, plus three invented examples covering an indication, a benefit, a negation, withdrawal, a reaction blamed on a second drug, and an empty answer.
- **Output:** JSON listing phrases copied from the review, each with the drug it is blamed on.
- **Offsets:** code locates each phrase with `adrkit.evalu.anchor()`. If a phrase doesn't match exactly, it strips filler like "I had" or shortens the phrase; if it still can't be found, it is dropped.
- **Caching:** replies are saved on disk by model and prompt, so re-runs and the hybrid reuse them.

**Hybrid** (`systems/hybrid.py`). The LLM's predictions + voting and a rules veto.

1. **Three prompt variants:** the main prompt, the prompt without the examples, and the prompt without the condition line.
2. **Vote:** a reaction is kept when at least two variants give an overlapping span.
3. **Rules veto:** the rules system removes surviving reactions it reads as hypothetical or as a named diagnosis.

Its pool predictions differ from the LLM's on 8.4% of reviews.

# Results

Relation F1 on the dev splits:

| System | CADEC | drugs.com | ADE |
|---|---|---|---|
| Baseline (dictionary) | 0.700 | 0.368 | 0.538 |
| Rules | 0.656 | 0.562 | 0.455 |
| Zero-shot | 0.707 | 0.554 | 0.449 |
| LLM | 0.818 | 0.737 | 0.644 |
| Hybrid | 0.817 | 0.753 | 0.547 |

The LLM-based systems lead everywhere: the LLM on CADEC and ADE, the hybrid on drugs.com. The LLM's gain over rules on drugs.com (+0.18) comes from recall on lay language and from attribution. The hybrid adds +0.016 on drugs.com, all through precision (0.746 to 0.788), and nothing on CADEC.

Two results run against the obvious ranking. Rules beats the plain dictionary only on drugs.com; on CADEC (0.656 vs 0.700) and ADE (0.455 vs 0.538) its filters cut recall more than they raise precision. And zero-shot beats rules on CADEC but not on drugs.com.

The zero-shot system took several rounds. GLiNER alone found symptoms but couldn't tell which ones counted. With a long label, it mostly tagged the words "side effects" (0.19 on drugs.com), and with short labels it plateaued at 0.42 regardless of how I worded them. Adding an NLI check that knew the drug and condition and had to choose between explanations (side effect, illness treated, improvement) only reached 0.46, because neither model could judge whether a symptom was caused by the drug. That version also performed poorly on ADE (0.134), since its hypotheses assumed the writer was the patient.

The final system addresses each problem: a biomedical GLiNER for better candidates, GLiREL to judge the drug–symptom relation, and hypotheses that say "someone". Together they raised drugs.com from 0.464 to 0.554 and ADE from 0.134 to 0.449, at a cost of 0.036 on CADEC. Separately, the biomedical GLiNER and GLiREL each added about 0.03–0.06 on drugs.com, depending on the order they were added in. On CADEC they pulled in opposite directions: the biomedical GLiNER gained 0.05 and GLiREL lost about 0.08. The ADE gain came almost entirely from the wording change; with "the writer", every configuration stayed near 0.13.

# Experiments

| Experiment | Change | CADEC | drugs.com |
|---|---|---|---|
| rules (full) | — | 0.656 | 0.562 |
| rules_nolay | removed the lay-phrase patterns | 0.649 | 0.489 |
| rules_nocondition | removed the condition filter | 0.657 | 0.522 |
| llm (full) | — | 0.818 | 0.737 |
| llm_nofewshot | removed the three examples | 0.806 | 0.738 |
| llm_nocondition | removed the condition line | 0.814 | 0.734 |
| zeroshot (full) | — | 0.707 | 0.554 |
| zs_noglirel | removed the GLiREL check | 0.792 | 0.492 |
| zs_writer | hypotheses say "the writer" instead of "someone" | 0.695 | 0.553 |

The lay patterns are the rules system's largest component on drugs.com (+0.073), and they still help on CADEC, which they were not written from, so they are not just fitted to the 60 dev reviews. The condition filter helps only on drugs.com, since CADEC records have no condition field. The LLM barely depends on its prompt extras: neither the examples nor the condition line moves it by more than 0.012. GLiREL adds 0.062 on drugs.com but costs 0.085 on CADEC, likely because two of CADEC's drugs are painkillers, so "drug → pain" reads as treatment. "The writer" versus "someone" barely matters on reviews (0.553 vs 0.554) and only matters off-genre, where it moved ADE from 0.134 to 0.449.

One change outside these experiments is worth mentioning. Adding a single instruction to the LLM prompt (name each drug as the review writes it) dropped drugs.com F1 from 0.737 to 0.708: the model ignored it, and the new prompt shifted its answers on unrelated reviews, so I reverted it. The hybrid puts this sensitivity to use: each prompt variant makes its own mistakes, so requiring two of three to agree removes them. I tried two other hybrids first. Rules vetoes alone barely fired (±0.003), because the LLM already skips negations and conditions. Having the LLM verify the rules system's leftover candidates made things worse (0.737 → 0.707). When shown one word at a time, it accepted words like "pain" and "cramps" that it had correctly skipped when reading the whole review.

# Error analysis

`submission/errors.jsonl` lists all 61 errors of the hybrid on drugs.com dev: 25 false positives and 36 missed reactions. A script gave each a first category using the rules system's own detectors; 13 were relabelled after reading them in context, and I reviewed every category. By category: wrong_drug 24, lay_phrasing 19, other 11, span_boundary 3, gold_questionable 2, preexisting 1, indication 1.

Most wrong_drug errors are not attribution mistakes. The gold names the drug as written in the review: "fetizma" (a misspelling of Fetzima, reviewed as levomilnacipran), "reclipsen", "minastrin", "the pill", "champix". The lexicon cannot resolve these to the reviewed drug's ingredients, so a correctly found reaction counts once as a false positive and once as a miss. Re-scoring with those 16 gold relations mapped to the reviewed drug (`tools/quirk_f1.py`) gives:

| System | F1 as graded | Without naming quirks |
|---|---|---|
| Baseline | 0.368 | 0.404 |
| Rules | 0.562 | 0.635 |
| Zero-shot | 0.554 | 0.662 |
| LLM | 0.737 | 0.808 |
| Hybrid | 0.753 | 0.818 |

The mapping is deliberately narrow: real generic names such as paroxetine and clonazepam are left alone, because there the gold correctly blames another drug.

The lay_phrasing errors are reactions no component found, such as "went from a 34 a to a 34 d", "inch from crying" and "elbow starts paining". Voting cannot recover them, since a reaction no variant gives cannot win a vote. Two Milnacipran false positives ("muscle pain was so severe", "fatigue was so bad") are plausible reactions the gold omits. The Levomilnacipran review blames stopping Cymbalta abruptly; by the guideline those withdrawal reactions belong to Cymbalta, but the gold credits all of them to Fetzima.

The broader pattern is that each method has a characteristic hole, and every filter encodes a guess about genre. The rules system's filters were designed from drugs.com errors; on case reports the diagnosis stoplist removes "pancreatitis" and "hepatitis", which there are the ADRs. The hybrid inherits this: with the rules veto turned off its ADE score is 0.631 instead of 0.547, while drugs.com is where the veto helps. The hybrid can only remove predictions, so it improves where the LLM's errors are false positives (drugs.com) and not where they are misses (CADEC).

# Limitations and next steps

**The systems.** The hybrid can only remove predictions, so its next step is a component that adds recall without adding noise. Two options: a larger model (Qwen3.5 9B) as the reviewer in the LLM-verifies-candidates design; or adding a candidate only when the rules and zero-shot systems both find it and the LLM confirms it. The rules veto and the diagnosis stoplist should apply only to review-style text, since on case reports they remove real reactions (ADE 0.631 → 0.547). GLiREL needs the same treatment on painkiller reviews, where it reads side-effect pain as the indication. Finally, matching drug names to the lexicon with fuzzy or brand-aware lookup would recover the naming-quirk errors on the system side.

**The evaluation.** The benchmark's scores can only show so much. The dev set for the hidden test's genre has just 60 reviews, and many of the design choices here were decided by differences of a review or two. With so few reviews, a gap that small could come from which reviews happened to be in the set rather than from the choice itself. The gold comes from a single annotation process (three LLM passes with two-of-three agreement), so a score measures agreement with that process. The naming-quirk analysis shows that 16 of 129 gold relations, about 12%, move every system's F1 by 0.04 to 0.11 without changing what the system found. F1 also weights a missed rare, serious reaction the same as a missed mild one. Different reasonable designs will land at different points depending on how they handle these conventions, so a fixed threshold on one score says less about a system's ability than it appears to. Reporting per-corpus scores, confidence intervals and agreement with a human-adjudicated sample would make the comparison more informative.

# Responsible use

A system like this could help pharmacovigilance teams triage large volumes of patient posts, but its output should not be treated as a count of adverse events, because its errors are not random. It misses reactions described in everyday language, so patients who write informally, in a second language or indirectly are systematically under-counted. Confusing the condition being treated with a reaction would, in aggregate, make a drug look as if it causes the illness it treats. Accuracy also varies by genre: the same zero-shot design scored 0.743 on forum posts and 0.134 on case reports before one wording change, so any new source needs its own annotated evaluation.

A real deployment should keep a human reviewer before any safety decision, report uncertainty rather than single counts, track performance by source and population, and treat extracted pairs as leads back to the original posts. Patient posts are personal health information even when public, so storing and linking them requires care.

# AI Usage Statement

I used Claude (Anthropic) as a coding and writing assistant throughout. It drafted a lot of the code (the four systems, the application and the helper scripts), helped debug environment problems, and produced a first pass of the error categories. It also drafted this report, which I then reviewed and rewrote.

Decisions and the general direction of this project -> me. I read the gold data and chose what to target, ran every system and experiment, and chose between alternatives based on the dev results. That included reverting the prompt change, adopting voting for the hybrid, and pursuing GLiREL and a biomedical GLiNER for the zero-shot system. I decided to measure F1 without the naming quirks. The critique of score-based evaluation reflects my own reading of the results. I can explain and modify every part of the submission.

# Contributions

I worked alone (Sonia Tyburczy) and did all parts of the project: data reading and analysis, the four systems, experiments, error analysis, the application and this report, with AI assistance as described above.
