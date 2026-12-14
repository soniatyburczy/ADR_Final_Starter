#!/bin/bash
# Everything the LLM needs after tuning, one job after another (never two LLM jobs at once).
# Run from the repo root:   nohup bash tools/run_llm_all.sh > llm_all.log 2>&1 &
# Watch:                     tail -f llm_all.log
set -x
source .venv/bin/activate 2>/dev/null
python3 run_system.py --system llm --corpus drugscom --split dev
python3 run_system.py --system llm --corpus cadec --split dev
python3 run_system.py --system llm --corpus ade --split dev
python3 run_system.py --system llm --corpus cadec --split dev --options '{"fewshot": false}' --exp llm_nofewshot
python3 run_system.py --system llm --corpus drugscom --split dev --options '{"fewshot": false}' --exp llm_nofewshot
python3 run_system.py --system llm --corpus cadec --split dev --options '{"use_condition": false}' --exp llm_nocondition
python3 run_system.py --system llm --corpus drugscom --split dev --options '{"use_condition": false}' --exp llm_nocondition
python3 run_system.py --system llm --corpus testpool --split test
python3 evaluate.py
echo ALL DONE
