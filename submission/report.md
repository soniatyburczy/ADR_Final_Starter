# Problem and data

The task is to find adverse drug reactions (ADRs) in patient-written text: given a post and, when known, the drug it reviews, return each reaction the person actually experienced and blames on a drug, as a character span, paired with that drug. The annotation guideline excludes the condition the drug is taken for, benefits, loss of efficacy, warnings about reactions nobody had, negated reactions ("no weight gain") and pre-existing complaints, and includes withdrawal and mild reactions. Systems are scored on relation F1: a predicted pair counts when its span overlaps a gold reaction and its drug resolves to the same ingredients.

There are three dev corpora, and they test different abilities:

| Corpus | Text | What it demands | Dev records |
|---|---|---|---|
| CADEC | AskaPatient forum posts written to report side effects | finding reactions | 150 |
| drugs.com | Reviews that mix benefits, indications, other drugs and cost | judging which mentions count | 60 |
| ADE | Clinical case-report sentences about patients | handling a different genre | 200 |

The hidden test is drugs.com reviews, so the drugs.com dev score matters most, but 60 reviews is a small sample: its bootstrap 95% interval is roughly ±0.1. Before writing any code I read the drugs.com gold. Two observations shaped everything after. First, reviewers rarely negate ("vomiting", not "no vomiting"), so the real traps are indications, benefits and loss of efficacy; a Mexiletine review where "more ventricular tachycardia" follows "the newer doses are not as effective" is correctly empty, because the arrhythmia is the condition coming back. Second, the gold names drugs the way the review writes them ("fetizma", "reclipsen", "the pill"), which later turned out to matter for scoring.

# Systems

**Rules** (`systems/rules.py`). The kit's dictionary (27,665 reaction terms) is matched with a spaCy PhraseMatcher, plus about 14 regular expressions for everyday phrasing the dictionary misses ("gained 15 pounds", "couldn't sleep", "lost my sex drive"). Candidates then pass through filters, each an on/off option: the condition being treated (the review's condition field plus the drug's usual indications from the kit's table, matched by content words), negation (a cue within five tokens to the left, stopped by "but", or a spaCy `neg` dependency), benefit and loss-of-efficacy sentences (unless the sentence contains a contrast), hypotheticals ("can cause", "worried about"), pre-existing complaints ("for my X", "diagnosed with X"), and a stoplist of named diagnoses and non-reaction words. Each reaction is paired with the reviewed drug, or, without one, the nearest drug in the text. The system is deterministic and runs the 1,500-review pool in about 15 seconds on a CPU.

**Zero-shot** (`systems/zeroshot.py`). Three pretrained, label-driven models, none trained by me and none an LLM. A biomedical GLiNER (`Ihor/gliner-biomed-base-v1.0`) proposes spans for the labels "symptom" and "side effect" (with "disease" and "drug" as decoy labels) above a score of 0.3. Each candidate must then pass two verifiers. An NLI model (`MoritzLaurer/deberta-v3-base-zeroshot-v2.0`) reads the candidate's sentence and the one before it, prefixed with "A review of {drug}, taken for {condition}", and scores four hypotheses: that the span is a side effect someone experienced, the illness being treated, something that got better, or something someone did not have. The side-effect hypothesis must win and reach 0.5. GLiREL (`jackboyla/glirel-large-v0`) classifies the relation from each drug entity (the reviewed drug and drugs GLiNER tagged) to the candidate among "causes side effect", "is used to treat" and "prevents"; "causes side effect" must be the top relation.

**LLM** (`systems/llm.py`). Qwen3.5 4B (`qwen3.5:4b-nvfp4`) through Ollama, thinking off. The prompt is the annotation guideline rewritten as instructions plus three invented examples covering an indication, a benefit, a negation, withdrawal, a reaction blamed on a second drug and an empty answer. The model returns JSON phrases copied from the review with a drug for each; code finds their offsets with `adrkit.evalu.anchor()`, stripping filler like "I had" or shortening a phrase that does not match, and dropping it otherwise. Replies are cached on disk by model and prompt.

**Hybrid** (`systems/hybrid.py`). The LLM is run with three prompt variants: the main prompt, the prompt without the examples, and the prompt without the condition line. A reaction is kept when at least two variants give an overlapping span. The rules system then vetoes surviving reactions it reads as hypothetical or as a named diagnosis. Its pool predictions differ from the LLM's on 8.4% of reviews.

# Results

Relation F1 on the dev splits, recomputed by `evaluate.py`:

| System | CADEC | drugs.com | ADE |
|---|---|---|---|
| Baseline (dictionary) | 0.700 | 0.368 | 0.538 |
| Rules | 0.656 | 0.562 | 0.455 |
| Zero-shot | 0.707 | 0.554 | 0.449 |
| LLM | 0.818 | 0.737 | 0.644 |
| Hybrid | 0.817 | 0.753 | 0.547 |

Stated individually: rules/cadec=0.656, rules/ade=0.455, rules/drugscom=0.562, zeroshot/cadec=0.707, zeroshot/ade=0.449, zeroshot/drugscom=0.554, llm/cadec=0.818, llm/ade=0.644, llm/drugscom=0.737, hybrid/cadec=0.817, hybrid/ade=0.547, hybrid/drugscom=0.753.

The LLM is best or tied on every corpus. Its gain over rules on drugs.com (+0.18) comes from recall on lay language and from attribution. The hybrid adds +0.016 on drugs.com, all through precision (0.746 to 0.788), and nothing on CADEC.

Two results run against the obvious ranking. Rules beats the plain dictionary only on drugs.com; on CADEC (0.656 vs 0.700) and ADE (0.455 vs 0.538) its filters cut recall more than they raise precision. And zero-shot beats rules on CADEC but not on drugs.com.

The development of the zero-shot system is a result of its own. GLiNER alone with one long label ("adverse drug reaction or side effect") scored 0.19 on drugs.com, because it matched phrases naming the label: five of its eight predictions were the words "side effects". Short labels raised it to 0.42, and six different wordings all scored 0.41 ± 0.01, so wording was not the bottleneck. A single NLI hypothesis traded recall for precision and left F1 unchanged. Giving NLI the drug and condition and making it choose among competing labels raised it to 0.46. That version scored 0.743 on CADEC but 0.134 on ADE, because every hypothesis said "the writer experienced X", which is true of reviews and false of case reports, where a clinician describes a patient. A sweep over the three dev corpora (`tools/zs2_sweep.py`) then chose the final system: the biomedical GLiNER, GLiREL, and hypotheses that say "someone". It moved drugs.com from 0.464 to 0.554 and ADE from 0.134 to 0.449, at a cost of 0.036 on CADEC.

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

The lay patterns are the rules system's largest component on drugs.com (+0.073) and still help on CADEC, a corpus they were not written from, which is some evidence they are not just fitted to the 60 dev reviews. The condition filter helps only on drugs.com; CADEC records have no condition field, so there it relies on the indication table alone. The LLM barely depends on its prompt extras; neither the examples nor the condition line moves it by more than 0.012. GLiREL adds 0.062 on drugs.com but costs 0.085 on CADEC (0.792 without it). A likely reason is that two of CADEC's three drugs, Voltaren and Arthrotec, are taken for pain, so a drug-to-pain relation reads as "is used to treat" even when the pain is a side effect; I kept GLiREL because the hidden test is drugs.com, but it is another filter whose value depends on the genre. "The writer" versus "someone" makes little difference on reviews (0.553 vs 0.554 on drugs.com, 0.695 vs 0.707 on CADEC), which is the point: the wording only matters off-genre, where it moved ADE from 0.134 to 0.449.

One change I made outside these experiments is worth reporting. Adding a single instruction to the LLM prompt, to name each drug as the review writes it, dropped drugs.com F1 from 0.737 to 0.708. The model ignored the instruction, and the changed prompt reshuffled its answers on unrelated reviews. I reverted it. The constructive side of this sensitivity is the hybrid: because each prompt variant makes its own mistakes, requiring two of three to agree removes them. Before settling on voting I tried two other hybrids. Rules vetoes alone barely fired (±0.003), because the LLM already skips negations and conditions. Having the LLM verify the rules system's leftover candidates made drugs.com worse (0.737 to 0.707): asked about one word at a time, the model accepted words such as "pain" and "cramps" that it had correctly skipped when reading the whole review.

# Error analysis

`submission/errors.jsonl` lists all 61 errors of the hybrid on drugs.com dev: 25 false positives and 36 missed reactions. A script gave each a first category using the rules system's own detectors, and I relabelled 13 after reading them in context. By category: wrong_drug 24, lay_phrasing 19, other 11, span_boundary 3, gold_questionable 2, preexisting 1, indication 1.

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

# Responsible use

A system like this could help pharmacovigilance teams triage large volumes of patient posts for signals worth a closer look, but its output should not be treated as a count of adverse events. Its errors are not random. It misses reactions described in everyday language, so patients who write informally, write in a second language or describe symptoms indirectly are systematically under-counted. It can confuse the condition being treated with a reaction, which in aggregate makes a drug look as if it causes the illness it treats. Its accuracy varies by genre: the same zero-shot design scored 0.743 on forum posts and 0.134 on case reports before one wording change. A team applying it to a new source should expect a different error profile than the dev scores suggest and should measure it on annotated samples from that source. A missed rare, serious reaction matters far more than a missed common, mild one, and a single F1 weights them equally.

Any real deployment should keep a human reviewer between the system and any safety decision, report uncertainty rather than single counts, track performance separately by source and population, and treat the extracted pairs as hypotheses that point back to the original posts. Patient posts are personal health information even when public; storing and linking them requires care.

Finally, the evaluation itself deserves caution. The hidden gold was produced by three passes of an LLM with two-of-three agreement, so the score measures agreement with that annotation process, which may favour LLM-style judgments. The naming-quirk analysis above shows that 16 of 129 gold relations, about 12%, can move every system's F1 by 0.04 to 0.11 without any change to what the system found. Different reasonable designs will land at different points depending on how they handle such conventions, so a fixed numeric threshold on this test says less about a system's ability than it appears to.

# AI Usage Statement

I used Claude (Anthropic) throughout this project as a coding and analysis assistant. It drafted most of the code in `systems/` (rules filters, the LLM prompt and anchoring, the zero-shot pipeline, the hybrid), the web application in `app/`, and the helper scripts in `tools/` (sweeps, error listing, error analysis, the naming-quirk re-scoring), and it helped debug environment problems (tokenizer and library version conflicts). It also helped draft the presentation slides and this report. I read the gold data and decided what to target, ran every system and experiment on my own machine, chose between alternatives based on the dev results, decided to revert the prompt change, to adopt voting for the hybrid and to switch the zero-shot system after the sweep, reviewed and corrected the error categories, and checked the numbers reported here against `evaluate.py`. I can explain and modify every part of the submission. The ideas of using the drug-to-condition table, NLI-based zero-shot classification and prompt-variant voting were discussed with the assistant; the error analysis and the critique of score-based evaluation reflect my own reading of the results.

# Contributions

I worked alone (Sonia Tyburczy) and did all parts of the project: data reading and analysis, the four systems, experiments, error analysis, the application and this report, with AI assistance as described above.
