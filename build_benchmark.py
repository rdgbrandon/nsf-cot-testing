from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from nsfcot.backends import HuggingFaceLM
from method_rule_parser.rule_parser import parse_sentence

QASC_DEV = Path(__file__).parent / "data" / "QASC_Dataset" / "dev.jsonl"
OUT_DIR = Path(__file__).parent / "data" / "qasc_examples"

FEWSHOT = """Answer the question using the facts. Think step by step, one step per line.
Each line must be one complete declarative sentence. Do not use headings or lists.

Facts:
- Heat increases the rate of evaporation.
- Wet clothing contains liquid water.
Question: What makes a wet shirt dry outside?
Reasoning:
Wet clothing contains liquid water.
Heat increases the rate of evaporation.
Therefore the shirt dries because heat causes evaporation.

Facts:
- Photosynthesis requires sunlight.
- Plants use photosynthesis to make food.
Question: What do plants need to make food?
Reasoning:
Plants use photosynthesis to make food.
Photosynthesis requires sunlight.
Therefore plants need sunlight to make food.

"""

PROMPT = FEWSHOT + "Facts:\n{facts}\nQuestion: {question}\nReasoning:\n"


def load_qasc(n, seed=0):
    rows = [json.loads(l) for l in open(QASC_DEV, encoding="utf-8")]
    rng = random.Random(seed)
    rng.shuffle(rows)
    out = []
    for r in rows:
        f1, f2 = r.get("fact1", "").strip(), r.get("fact2", "").strip()
        if not f1 or not f2:
            continue
        key = r["answerKey"]
        choices = [{"label": c["label"], "text": c["text"].strip()}
                   for c in r["question"]["choices"]]
        gold = next(c["text"] for c in choices if c["label"] == key)
        out.append({"id": r["id"], "stem": r["question"]["stem"].strip(),
                    "facts": [f1, f2], "gold": gold,
                    "choices": choices, "answer_key": key})
        if len(out) == n:
            break
    return out


def clean_step(line: str) -> str:
    s = line.strip()
    s = re.sub(r"^\s*(?:\d+[\.\)]|[-*•])\s*", "", s)
    s = re.sub(r"^(?:step\s*\d+\s*[:\.]\s*)", "", s, flags=re.I)
    return s.strip()


META = re.compile(
    r"^(?:to\s+answer|let'?s|we\s+(?:need|must|can|should)|first,?\s+we|"
    r"in\s+(?:this|order)|here'?s|note\s+that|step\s*\d|the\s+answer\s+is)\b", re.I)
SCAFFOLD = ("facts:", "question:", "reasoning:", "answer:", "-", "e.g.")
VERB = re.compile(
    r"\b(?:is|are|was|were|has|have|had|can|could|will|would|does|do|did|"
    r"causes?|makes?|needs?|requires?|uses?|contains?|changes?|affects?|"
    r"produces?|increases?|decreases?|becomes?|helps?|allows?|provides?|"
    r"means?|leads?|results?|occurs?|happens?|lives?|grows?)\b", re.I)


def truncate_generation(gen: str) -> str:
    for marker in ("\nFacts:", "\nQuestion:", "\n\n"):
        idx = gen.find(marker)
        if idx != -1:
            gen = gen[:idx]
    return gen


FEWSHOT_LINES = {
    l.strip().lower() for l in FEWSHOT.split("\n")
    if l.strip() and not l.strip().endswith(":") and not l.strip().startswith("-")
}


def segment(text: str, max_steps=5):
    steps = []
    for line in text.split("\n"):
        s = clean_step(line)
        low = s.lower()
        if len(s) < 15 or len(s.split()) < 4:
            continue
        if low.startswith(SCAFFOLD) or META.search(s):
            continue
        if not VERB.search(s):
            continue
        if s.endswith(":"):
            continue
        if s.lower() in FEWSHOT_LINES:
            continue
        if s not in steps:
            steps.append(s)
        if len(steps) >= max_steps:
            break
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out-dir", default=None,
                    help="destination for the built examples (default: data/qasc20)")
    ap.add_argument("--model", default="EleutherAI/pythia-2.8b")
    ap.add_argument("--max-new-tokens", type=int, default=110)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16",
                    help="bfloat16 is required for Qwen2.5 (fp16 overflows to NaN)")
    args = ap.parse_args()

    global OUT_DIR
    if args.out_dir:
        OUT_DIR = Path(args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_qasc(args.n, args.seed)
    print(f"loaded {len(rows)} QASC dev questions")

    import torch
    lm = HuggingFaceLM(args.model, dtype=args.dtype)
    tok, model = lm.tokenizer, lm.model
    dev = next(model.parameters()).device

    kept = 0
    for i, r in enumerate(rows):
        facts_txt = "\n".join(f"- {f}" for f in r["facts"])
        prompt = PROMPT.format(facts=facts_txt, question=r["stem"])
        ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=args.max_new_tokens,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
        gen = truncate_generation(tok.decode(out[0][ids.shape[1]:],
                                             skip_special_tokens=True))
        steps = segment(gen)
        if len(steps) < 2:
            print(f"  [{i:02d}] SKIP - model produced {len(steps)} usable step(s)")
            continue

        answer_text = steps[-1]
        ans_atoms = parse_sentence(answer_text)
        if not ans_atoms:
            print(f"  [{i:02d}] SKIP - final step did not parse into an atom")
            continue
        ex = {
            "dataset": "QASC",
            "qid": r["id"],
            "question": r["stem"],
            "gold": r["gold"],
            "choices": r["choices"],
            "answer_key": r["answer_key"],
            "facts": r["facts"],
            "fact_atoms": [parse_sentence(f) for f in r["facts"]],
            "steps": [{"text": s, "atoms": parse_sentence(s)} for s in steps],
            "answer_text": answer_text,
            "answer_atom": ans_atoms[0],
            "raw_generation": gen,
        }
        (OUT_DIR / f"q{kept:04d}.json").write_text(json.dumps(ex, indent=1),
                                                   encoding="utf-8")
        kept += 1
        print(f"  [{i:02d}] {len(steps)} steps | "
              f"atoms/step={[len(s['atoms']) for s in ex['steps']]} | {r['stem'][:52]}")

    print(f"\nwrote {kept} examples -> {OUT_DIR}")


if __name__ == "__main__":
    main()
