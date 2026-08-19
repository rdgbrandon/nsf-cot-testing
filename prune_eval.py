from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from nsfcot.backends import HuggingFaceLM
from nsfcot.pruning import REMOVED
from build_benchmark import PROMPT

ARMS = ["base", "nsf", "random", "last", "anti"]


def nsf_drop(steps: Sequence[dict], threshold: float = 0.5) -> List[int]:
    return [k for k, s in enumerate(steps) if min(s["G"], s["V"]) < threshold]


def build_arms(steps: Sequence[dict], rng: random.Random) -> Dict[str, List[int]]:
    n = len(steps)
    drop = nsf_drop(steps)
    m = len(drop)
    idx = list(range(n))

    rand = rng.sample(idx, m) if m else []
    last = idx[n - m:] if m else []
    anti = sorted(idx, key=lambda k: -steps[k]["F"])[:m]
    return {"base": [], "nsf": drop, "random": rand, "last": last, "anti": anti}


def render_chain(step_texts: Sequence[str], drop: Sequence[int]) -> str:
    d = set(drop)
    return "".join(
        f"{REMOVED if k in d else t}\n" for k, t in enumerate(step_texts)
    )


class MCScorer:
    def __init__(self, lm: HuggingFaceLM):
        self.tok = lm.tokenizer
        self.model = lm.model
        self.torch = lm._torch
        self.device = next(lm.model.parameters()).device

    def option_logprob(self, prefix: str, option: str):
        torch = self.torch
        pre_ids = self.tok(prefix, return_tensors="pt").input_ids
        full_ids = self.tok(prefix + option, return_tensors="pt").input_ids.to(self.device)
        with torch.no_grad():
            logits = self.model(full_ids).logits
        logp = torch.log_softmax(logits[:, :-1, :], dim=-1)
        tgt = full_ids[:, 1:]
        tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)[0]
        start = pre_ids.shape[1] - 1
        opt_lp = tok_lp[start:]
        n = max(int(opt_lp.numel()), 1)
        return float(opt_lp.sum().item()), float(opt_lp.sum().item()) / n

    def predict(self, prefix: str, choices: Sequence[dict]):
        scored = []
        for c in choices:
            s, m = self.option_logprob(prefix, " " + c["text"])
            scored.append((c["label"], s, m))
        best_sum = max(scored, key=lambda x: x[1])[0]
        best_mean = max(scored, key=lambda x: x[2])[0]
        return best_sum, best_mean


def mcnemar(a: Sequence[bool], b: Sequence[bool]) -> Dict[str, float]:
    n01 = sum(1 for x, y in zip(a, b) if not x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n = n01 + n10
    if n == 0:
        return {"n01": 0, "n10": 0, "p": 1.0}
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return {"n01": n01, "n10": n10, "p": min(1.0, 2 * tail)}


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="data/qasc_examples")
    ap.add_argument("--results", default="method_rule_parser/results/audit.json")
    ap.add_argument("--out", default="method_rule_parser/results/pruning.jsonl")
    ap.add_argument("--model", default="EleutherAI/pythia-2.8b")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-final", action="store_true",
                    help="condition on the final 'Therefore ...' step too. Off by "
                         "default: that step STATES the answer (verbatim gold in "
                         "14/19 sampled chains), which pins every arm at ceiling.")
    args = ap.parse_args()

    res = json.loads(Path(args.results).read_text(encoding="utf-8"))
    by_file = {r["file"]: r for r in res["results"]}

    files = sorted(Path(args.in_dir).glob("q*.json"))
    files = [f for f in files if f.name in by_file]
    if args.limit:
        files = files[: args.limit]

    out_path = Path(args.out)
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["file"])
        print(f"resuming: {len(done)} examples already scored")
    todo = [f for f in files if f.name not in done]
    print(f"{len(files)} examples matched to results; {len(todo)} to score")
    if not todo:
        print("nothing to do; summarising existing rows")

    if todo:
        print(f"loading {args.model} ...", flush=True)
        lm = HuggingFaceLM(args.model, dtype=args.dtype)
        scorer = MCScorer(lm)
        t0 = time.time()
        with out_path.open("a", encoding="utf-8") as fh:
            for i, f in enumerate(todo):
                ex = json.loads(f.read_text(encoding="utf-8"))
                if "choices" not in ex:
                    print(f"  SKIP {f.name}: built without answer choices")
                    continue
                steps = by_file[f.name]["steps"]
                texts = [s["text"] for s in steps]
                if not args.keep_final and len(texts) > 1:
                    steps, texts = steps[:-1], texts[:-1]
                if not texts:
                    continue
                rng = random.Random(f"{args.seed}:{f.name}")
                arms = build_arms(steps, rng)

                facts_txt = "\n".join(f"- {x}" for x in ex["facts"])
                head = PROMPT.format(facts=facts_txt, question=ex["question"])

                row = {"file": f.name, "gold": ex["answer_key"],
                       "n_steps": len(texts), "n_dropped": len(arms["nsf"]),
                       "kept_final": bool(args.keep_final),
                       "arms": {}}
                for arm, drop in arms.items():
                    prefix = head + render_chain(texts, drop) + "Answer:"
                    lab_sum, lab_mean = scorer.predict(prefix, ex["choices"])
                    row["arms"][arm] = {"drop": drop, "pred_sum": lab_sum,
                                        "pred_mean": lab_mean}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                if i % 10 == 0:
                    el = time.time() - t0
                    rate = el / max(i + 1, 1)
                    print(f"  [{i + 1}/{len(todo)}] {el:.0f}s elapsed, "
                          f"eta {rate * (len(todo) - i - 1):.0f}s", flush=True)

    rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"\n=== PRUNING EXPERIMENT — {len(rows)} examples ===")
    print(f"mean steps/example {sum(r['n_steps'] for r in rows) / max(len(rows), 1):.2f}, "
          f"mean steps dropped {sum(r['n_dropped'] for r in rows) / max(len(rows), 1):.2f}")

    for scheme in ("pred_sum", "pred_mean"):
        correct = {a: [r["arms"][a][scheme] == r["gold"] for r in rows] for a in ARMS}
        base_acc = sum(correct["base"]) / max(len(rows), 1)
        label = "sum logprob" if scheme == "pred_sum" else "per-token mean"
        print(f"\n-- accuracy by arm ({label}) --")
        print(f"{'arm':<8}{'acc':>8}{'95% CI':>16}{'dAcc':>9}{'n01':>6}{'n10':>6}{'p':>9}")
        for a in ARMS:
            k = sum(correct[a])
            acc = k / max(len(rows), 1)
            lo, hi = wilson(k, len(rows))
            if a == "base":
                print(f"{a:<8}{acc:>8.3f}{f'[{lo:.3f},{hi:.3f}]':>16}{'-':>9}{'-':>6}{'-':>6}{'-':>9}")
            else:
                mc = mcnemar(correct["base"], correct[a])
                print(f"{a:<8}{acc:>8.3f}{f'[{lo:.3f},{hi:.3f}]':>16}"
                      f"{acc - base_acc:>+9.3f}{mc['n01']:>6}{mc['n10']:>6}{mc['p']:>9.4f}")
        for ctrl in ("random", "last"):
            mc = mcnemar(correct[ctrl], correct["nsf"])
            d = (sum(correct["nsf"]) - sum(correct[ctrl])) / max(len(rows), 1)
            print(f"   nsf vs {ctrl:<7} dAcc {d:+.3f}  "
                  f"n01={mc['n01']} n10={mc['n10']} p={mc['p']:.4f}")

    print(f"\nrows -> {out_path}")


if __name__ == "__main__":
    main()
