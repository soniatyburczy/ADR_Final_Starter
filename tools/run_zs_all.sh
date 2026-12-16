#!/bin/bash
# Zero-shot (biomed GLiNER + NLI + GLiREL): dev files, two experiments, pool. Run from the repo root:
#   nohup bash tools/run_zs_all.sh > zs_all.log 2>&1 &
set -x
source .venv/bin/activate 2>/dev/null
rm -f submission/predictions/zeroshot__*.jsonl submission/experiments/zs_*.jsonl
python3 run_system.py --system zeroshot --corpus drugscom --split dev
python3 run_system.py --system zeroshot --corpus cadec --split dev
python3 run_system.py --system zeroshot --corpus ade --split dev
for c in cadec drugscom; do
  python3 run_system.py --system zeroshot --corpus $c --split dev --options '{"relation": null}' --exp zs_noglirel
  python3 run_system.py --system zeroshot --corpus $c --split dev --options '{"who": "the writer"}' --exp zs_writer
done
python3 run_system.py --system zeroshot --corpus testpool --split test
python3 evaluate.py
echo ALL DONE
