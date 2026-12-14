#!/bin/bash
# Hybrid: dev files + pool. The main LLM prompt is cached already; the pool run sends the two other prompt
# variants (~2 x the LLM pool time). Run from the repo root:
#   nohup bash tools/run_hyb_all.sh > hyb_all.log 2>&1 &
set -x
source .venv/bin/activate 2>/dev/null
rm -f submission/predictions/hybrid__*.jsonl
python3 run_system.py --system hybrid --corpus drugscom --split dev
python3 run_system.py --system hybrid --corpus cadec --split dev
python3 run_system.py --system hybrid --corpus ade --split dev
python3 run_system.py --system hybrid --corpus testpool --split test
python3 evaluate.py
echo ALL DONE
