#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
MODEL="EleutherAI/pythia-2.8b"
python -u run_audit.py --model "$MODEL" --dtype float16 \
    --in-dir data/qasc_examples --out method_rule_parser/results/audit.json
python -u prune_eval.py --model "$MODEL" --dtype float16 \
    --in-dir data/qasc_examples \
    --results method_rule_parser/results/audit.json \
    --out method_rule_parser/results/pruning.jsonl
