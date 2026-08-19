# NSF-CoT Faithfulness Probe

A controlled test of the central claim in **NSF-CoT: Neuro-Symbolic Formal
Verification of Chain-of-Thought Faithfulness in Contextual Question Answering**
(Pramanik et al., Findings of the ACL 2026 —
[paper](https://aclanthology.org/2026.findings-acl.516/) ·
[upstream code](https://github.com/VishalPramanik/NSF-CoT)).

The paper scores every reasoning step on groundedness `G`, validity `V`, and
utility `U`, combines them as `F = G·V·U`, and calls a step unfaithful when
`F < 0.5`. Its strongest testable claim (Sec. 4.2, Eq. 15):

> Deleting steps with `min(G, V) < 0.5` and re-decoding the answer raises
> accuracy by **+8.7 points**, with larger gains for smaller models.

That claim has a ground truth — the gold answer — so it is falsifiable without
API access and without step-level faithfulness labels. This repository tests it
on Pythia-2.8B over a 421-question QASC benchmark, under two different
text-to-logic parsers.

## Result

| | Paper | `method_rule_parser` | `method_llm_parser` |
|---|---|---|---|
| Questions | QASC + 2 others | 421 | 200 |
| Text→logic | OpenAI `o3` | rule-based | `gpt-oss-120b` |
| Entailment judge | OpenAI `o1-preview` | word overlap | word overlap |
| Unfaithful steps | not reported | 34.5% | 41.5% |
| **Pruning ΔAcc** | **+8.7** | **−1.2** | **−1.5** |

**The pruning claim does not reproduce in either configuration.**

A gain from deleting steps proves nothing on its own, so each run compares four
arms that delete the *same number* of steps per question and differ only in
which ones:

| Arm | Selection | ΔAcc (rule) | ΔAcc (LLM) |
|---|---|---|---|
| `nsf` | `min(G,V) < 0.5` — the method | −1.2 | −1.5 |
| `random` | uniformly at random | −0.7 | −1.0 |
| `last` | from the end of the chain | −0.5 | −0.5 |
| `anti` | highest `F` first | 0.0 | 0.0 |

No arm separates from any other (`nsf` vs `random`: p = 0.50; `nsf` vs `last`:
p = 0.25). The `anti` arm is the most diagnostic — deleting the *highest*-scoring
steps should visibly hurt if the scores track what the answer depends on. It
changes nothing.

## Second finding: the parser is load-bearing

Both verifier branches consume the parser's output — the repository's LLM judge
receives parsed atoms, never raw text — so a parse error corrupts the symbolic
and neural scores identically, and `β`-fusion cannot recover it.

Swapping only the parser, on identical questions and identical reasoning chains,
moves the headline number by 7.7 points. The shift is **variance, not bias**:

- per-question mean-`F` change: mean −0.060, median −0.001
- direction: 106/198 questions worse — not significant (sign test p = 0.36)
- magnitude: swings beyond ±0.2 run **48 worse vs 16 better**

The mechanism, from `q0024` (ΔF = −0.879), where a step is a verbatim restatement
of a context fact and should score near 1.0:

```
fact: "safety goggles are used for protecting the eyes during experiments"
   -> UsedFor(safety_goggles, protecting_the_eyes)

step: "Safety goggles are used for protecting the eyes during experiments."
   -> UsedFor(safety_goggles, protecting_the_eyes_during_experiments)
```

The same sentence, differing by a capital letter and a full stop, becomes two
unequal constants. Z3 finds no match and scores a direct quotation of the
evidence as ungrounded (G = 0.16 vs 0.98 under the rule parser).

`Parser.parse()` receives one sentence with no document context, so nothing can
keep entity naming consistent across a fact and a step. This is a property of the
interface, not of parser quality — `o3` is exposed to the same failure.

## Layout

```
method_rule_parser/     rule-based text→logic, 421 questions
method_llm_parser/      gpt-oss-120b text→logic, 200 questions
  └── results/          audit.json (per-step scores), pruning.jsonl (arm outcomes)

nsfcot/                 the paper's library, vendored unmodified
data/qasc_examples/     the 421-question benchmark built for this probe
data/QASC_Dataset/      QASC dev split (source questions)
build_benchmark.py      generates chains with Pythia and segments them into steps
run_audit.py            runs the five-stage audit
prune_eval.py           the pruning experiment and its control arms
```

## Reproducing

```bash
pip install -r requirements.txt          # plus torch + transformers

python build_benchmark.py --n 550 --dtype float16 --model EleutherAI/pythia-2.8b

# method A
bash method_rule_parser/run.sh

# method B (needs an OpenAI-compatible endpoint)
export GROQ_API_KEY=...
bash method_llm_parser/run.sh
```

`run_audit.py` checkpoints every example to `*.partial.jsonl` and resumes, so an
interrupted run costs one example. `prune_eval.py` resumes the same way and will
re-print the summary from the shipped results without a GPU:

```bash
python prune_eval.py --results method_rule_parser/results/audit.json \
    --out method_rule_parser/results/pruning.jsonl
```

## Limitations

1. **Little headroom.** Base accuracy is 90.5% here versus 0.62 reported in the
   paper for Pythia/QASC. QASC supplies both gold facts, which compose directly
   to the answer, so the generated chain restates it. A small positive effect is
   not excluded; a +8.7-point one is.
2. **The judge is substituted in both runs.** Neither uses `o1-preview`, so these
   are not the paper's numbers. The A-vs-B comparison is clean; the comparison to
   the paper is not.
3. **~3% of LLM parses returned nothing usable** and fell back to the rule parser,
   so method B is roughly 97% LLM-parsed. `parse_report()` prints the breakdown.
4. **Short chains.** After excluding the answer-stating final step, chains average
   1.69 reasoning steps and 0.28 steps are dropped per question, so the
   intervention is small and the `random` control frequently coincides with `nsf`.
5. **One model, one dataset.** The "larger gains for smaller models" sub-claim
   needs at least two models and is untested. Empty attribution occurs in only
   9/1131 steps because QASC gives two context facts; HotpotQA would exercise the
   attribution stage properly.

## Notes on the upstream code

Four failure modes cost real time and are worth knowing about:

- `parse_atoms` raises on any off-grammar line, so a single nested predicate from
  an LLM parser (`CapableOf(rna, squeeze_through(pores))`) kills an entire run.
  `method_llm_parser/llm_parser.py` parses line by line and counts what it drops.
- The audit wrote results only after the full loop; a kill lost everything.
  `run_audit.py` now checkpoints per example.
- `build_benchmark.py` originally discarded the 8 answer choices, which makes
  answer accuracy — and therefore the pruning experiment — impossible to compute.
- Requests from `urllib` are answered with Cloudflare 403 / error 1010 unless a
  conventional `User-Agent` is set; the failure otherwise degrades silently to the
  rule parser.

## License

The vendored `nsfcot/` library is MIT, from the upstream repository. QASC is
distributed by AI2 under CC BY 4.0.
