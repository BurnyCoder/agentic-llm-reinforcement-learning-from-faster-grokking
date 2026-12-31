# Can a coding agent speed up grokking?

A small transformer learns to add pairs of numbers on a clock with 113 positions. It can memorize its examples long before it gets new pairs right. That delay gives a coding agent a concrete research problem. Can it discover a better training method, and does reinforcement learning make it better at that search?

The agent inspects code, edits it, runs development trials and submits one method. A separate evaluator trains a fresh transformer and checks every held-out example. The only reward comes from the time spent training that transformer to the target. An agent that spends longer thinking earns the same reward for the same method. Its extra time consumes the local research budget.

**Stage** · [Run status and resources](reports/progress.md) · [Preregistration](reports/preregistration.md) · [Plan](reports/plan.md) · [Implementation gates](reports/implementation.md) · [Scoring examples](docs/scoring.html)

## What would show learning?

Experiment 1 compares a trained and frozen [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-2B) inside [Pi](https://pi.dev/) using equal search budgets. They edit code between runs using general-purpose methods. For a held-out pair of episodes, subtract the trained policy's capped transformer seconds from the frozen policy's. Count failures at the full cap and show the failed attempts. A shorter time in successful trials alone could conceal more failures.

A generalization trial ends at the first scheduled check with at least 99% validation accuracy. A grokking trial also requires an earlier check with at least 99% training accuracy and at most 10% validation accuracy. Four later studies require three consecutive validation successes. For example, 75 + 60 wraps to 22. Predicting the separator token is incorrect.

## Independent experiments

Read down each column before moving right. The [ledger](reports/runs.md) defines every phase. Matched comparisons share prompts and tools, keeping each harness’s agent loop. Native comparisons keep the harness's own interface. Agents start fresh, then get a separate frozen evaluation with and without a research journal.

| Method and edit timing | Target | Pi native | Pi matched | Custom native | Custom matched |
| --- | --- | --- | --- | --- | --- |
| General-purpose · between runs | Generalization | 1 | 14 | 27 | 40 |
| General-purpose · between runs | Grokking | 2 | 15 | 28 | 41 |
| Task-specific · between runs | Generalization | 3 | 16 | 29 | 42 |
| Task-specific · between runs | Grokking | 4 | 17 | 30 | 43 |
| Unrestricted · between runs | Generalization | 5 | 18 | 31 | 44 |
| Unrestricted · between runs | Grokking | 6 | 19 | 32 | 45 |
| General-purpose · during training | Generalization | 7 | 20 | 33 | 46 |
| General-purpose · during training | Grokking | 8 | 21 | 34 | 47 |
| Task-specific · during training | Generalization | 9 | 22 | 35 | 48 |
| Task-specific · during training | Grokking | 10 | 23 | 36 | 49 |
| Unrestricted · during training | Generalization | 11 | 24 | 37 | 50 |
| Unrestricted · during training | Grokking | 12 | 25 | 38 | 51 |
| General-purpose · between runs | Three checks | 13 | 26 | 39 | 52 |

## Evidence and reproduction

* The [literature review](reports/literature-review.md) traces the task to [Nanda et al.](https://arxiv.org/abs/2301.05217). We follow their one-layer model, four attention heads, 128 hidden dimensions, 512 ReLU units, 30% random training split and full-batch AdamW.
* The [state-of-the-art review](reports/state-of-the-art-review.md) motivates comparisons to tuned optimizers, random search, a fixed patch and stronger published methods. The [methods review](reports/standardized-methods-review.md) lists the controls for leakage, timing and selection.
* [Pi training evidence](reports/pi-evidence.md) and [Hugging Face’s study](https://huggingface.co/blog/harness-adapters-at-scale) motivate a separate low-rank adapter per agent. Generate four sessions on unchanged weights. Subtract their mean reward and update the policy from its own sampled actions. Exclude observations from the direct loss.
* Start with Linux or WSL 2, the local CUDA GPU, Python 3.12 and [uv](https://docs.astral.sh/uv/). Run `uv sync --frozen --python 3.12` and copy `.env.example` to an ignored `.env` with a local shared model cache. The registration commit contains the study design. Subsequent implementation releases supply commands, tests and measured progress.

## Work remaining

- [ ] Verify both agent loops against controlled transcripts, score boundaries and isolation.
- [ ] Measure memory and throughput through an update and checkpoint reload.
- [ ] Complete Experiment 1, its matched controls and a separate memory study.
- [ ] Proceed in registered order. Publish results, negative findings and incomplete work separately.
