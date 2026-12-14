# ADR final assignment: starter kit

The assignment itself is `ADR_Final_Assignment.pdf`. Due **Wednesday, December 16, 2026, 11:59 PM New York time**.

## Set up (Python 3.10 or newer)

```
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python setup_data.py
python run_system.py --system baseline --corpus drugscom --split dev
python evaluate.py
```

The last command should show `baseline drugscom 60/60` with F1 0.368. If it does not, your setup differs from the grader's.

For the LLM system install [Ollama](https://ollama.com) and pull a model that fits your machine, for example `ollama pull qwen3.5:4b-nvfp4` on Apple Silicon or `ollama pull qwen3.5:4b` elsewhere.

## What is where

| Path | What | May you change it? |
|---|---|---|
| `systems/rules.py`, `zeroshot.py`, `llm.py`, `hybrid.py` | Your four systems | Yes: this is the work |
| `systems/baseline.py` | Dictionary baseline to beat | Read it, copy from it |
| `app/server.py`, `app/static/index.html` | Your application | Yes, within the contract in the assignment |
| `submission/` | Everything you hand in besides code | Yes |
| `adrkit/` | Scorer, lexicon, formats, Ollama client, checks | No: the grader uses its own copy |
| `run_system.py`, `evaluate.py`, `check_submission.py`, `package_submission.py` | Tools | No: the grader uses its own copy |
| `data/` | Lexicons, gold, unlabelled test pool | No: not submitted |

## The daily loop

```
python run_system.py --system rules --corpus drugscom --split dev     # writes submission/predictions/, resumes if rerun
python evaluate.py                                                    # table + submission/results.json
python check_submission.py --gui                                      # your points on everything except B and F
```

`run_system.py` skips records already in its output file, so delete the file after you change a system. Options reach your system's constructor: `--options '{"threshold": 0.3}'` calls `ZeroShot(threshold=0.3)`.

Before you submit, run each of the four systems with `--corpus testpool --split test`, then `python package_submission.py`.

Data sources: CADEC v2 (CSIRO), ADE-Corpus-v2, UCI Drug Review dataset (CC BY 4.0), RxNorm (NLM), openFDA, SIDER 4.1 (CC BY-NC-SA), Consumer Health Vocabulary. For course use only.
