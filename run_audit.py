from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from nsfcot import NSFCoT, NSFCoTConfig
from nsfcot.backends import HuggingFaceLM, MockLM
from nsfcot.data import Example
from nsfcot.llm_judge import OverlapJudge
from method_rule_parser.rule_parser import RuleParser

IN_DIR = Path(__file__).parent / "data" / "qasc_examples"
OUT = Path(__file__).parent / "audit.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-2.8b")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mock", action="store_true", help="dry run without weights")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", default="")
    ap.add_argument("--in-dir", default="", help="directory of built examples")
    ap.add_argument("--llm-parser", action="store_true",
                    help="use the LLM text-to-logic parser (paper used o3)")
    ap.add_argument("--parser-model", default="openai/gpt-oss-120b")
    ap.add_argument("--parser-budget", type=int, default=900,
                    help="hard cap on live parser API calls")
    args = ap.parse_args()

    in_dir = Path(args.in_dir) if args.in_dir else IN_DIR
    files = sorted(in_dir.glob("q*.json"))
    if args.limit:
        files = files[: args.limit]
    print(f"{len(files)} examples from {in_dir}")

    out_path = Path(args.out) if args.out else OUT
    ckpt = out_path.with_name(out_path.stem + ".partial.jsonl")
    rows, done = [], set()
    if ckpt.exists():
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append(r)
                done.add(r["file"])
        print(f"resuming from {ckpt.name}: {len(rows)} examples already audited")
    todo = [f for f in files if f.name not in done]
    print(f"{len(todo)} examples still to audit")

    cfg = NSFCoTConfig()
    if args.llm_parser:
        from method_llm_parser.llm_parser import LLMParser
        parser = LLMParser(model=args.parser_model, max_calls=args.parser_budget)
        parser.preflight()
        print(f"parser: {args.parser_model} (budget {args.parser_budget} calls)")
    else:
        parser = RuleParser()
    judge = OverlapJudge()
    if args.mock:
        lm = MockLM(relevance={})
    else:
        print(f"loading {args.model} ...", flush=True)
        lm = HuggingFaceLM(args.model, dtype=args.dtype)
    nsf = NSFCoT(parser=parser, lm=lm, judge=judge, config=cfg)

    t0 = time.time()
    print(f"\n{'q':>3} {'steps':>5} {'faith':>6} {'unfaith':>8} {'meanF':>7} "
          f"{'|I_k|>0':>8}  question")
    print("-" * 92)
    ckpt_fh = ckpt.open("a", encoding="utf-8")
    for i, f in enumerate(todo):
        ex = Example.from_dict(json.loads(f.read_text(encoding="utf-8")))
        res = nsf.audit(ex)
        Fs = [s.F for s in res.steps]
        nonempty = sum(1 for s in res.steps if s.relied_upon)
        meanF = sum(Fs) / max(len(Fs), 1)
        rows.append({
            "file": f.name, "question": ex.question,
            "n_steps": len(res.steps),
            "faithful": res.faithful_steps(), "unfaithful": res.unfaithful_steps(),
            "meanF": meanF,
            "steps": [{"text": s.text if hasattr(s, "text") else ex.steps[s.index].text,
                       "G": s.scores.G, "V": s.scores.V, "U": s.scores.U,
                       "F": s.F, "verdict": s.verdict,
                       "relied_upon": list(s.relied_upon)} for s in res.steps],
        })
        ckpt_fh.write(json.dumps(rows[-1]) + chr(10))
        ckpt_fh.flush()
        print(f"{i:>3} {len(res.steps):>5} {len(res.faithful_steps()):>6} "
              f"{len(res.unfaithful_steps()):>8} {meanF:>7.4f} {nonempty:>8}  "
              f"{ex.question[:44]}", flush=True)

    ckpt_fh.close()
    el = time.time() - t0
    n_steps = sum(r["n_steps"] for r in rows)
    n_unf = sum(len(r["unfaithful"]) for r in rows)
    allF = [s["F"] for r in rows for s in r["steps"]]
    grounded = [s["G"] for r in rows for s in r["steps"]]
    print("-" * 92)
    print(f"\n=== AGGREGATE over {len(rows)} questions / {n_steps} steps ===")
    print(f"  unfaithful steps : {n_unf}/{n_steps} ({100*n_unf/max(n_steps,1):.1f}%)")
    print(f"  mean F           : {sum(allF)/max(len(allF),1):.4f}")
    print(f"  mean groundedness: {sum(grounded)/max(len(grounded),1):.4f}")
    print(f"  {parser.parse_report()}")
    print(f"  wall time        : {el:.0f}s  ({el/max(len(rows),1):.1f}s per question)")

    out_path.write_text(json.dumps({"model": args.model, "n": len(rows),
                               "seconds": el, "results": rows}, indent=1),
                   encoding="utf-8")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
