#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
MODEL="EleutherAI/pythia-2.8b"
python -u run_audit.py --model "$MODEL" --dtype float16 \
    --in-dir data/qasc_examples --limit 200 \
    --llm-parser --parser-model openai/gpt-oss-120b --parser-budget 900 \
    --out method_llm_parser/results/audit.json
python -u prune_eval.py --model "$MODEL" --dtype float16 \
    --in-dir data/qasc_examples \
    --results method_llm_parser/results/audit.json \
    --out method_llm_parser/results/pruning.jsonl
