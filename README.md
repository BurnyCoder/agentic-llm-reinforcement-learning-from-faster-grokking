# Can a coding agent speed up grokking?

A small transformer learns to add pairs of numbers on a clock with 113 positions. It can memorize its examples long before it gets new pairs right. That delay gives a coding agent a concrete research problem. Can it discover a better training method, and does reinforcement learning make it better at that search?

The agent inspects code, edits it, runs development trials and submits one method. A separate evaluator trains a fresh transformer and checks every held-out example. The only reward comes from the time spent training that transformer to the target. An agent that spends longer thinking earns the same reward for the same method. Its extra time consumes the local research budget.

**Stage** · [Run status and resources](reports/progress.md) · [Preregistration](reports/preregistration.md) · [Plan](reports/plan.md) · [Implementation gates](reports/implementation.md) · [Scoring examples](docs/scoring.html)

[Read the protocol paper](reports/paper.pdf) · [Open the dashboard](https://burnycoder.github.io/agentic-llm-reinforcement-learning-from-faster-grokking/) · [Reproduce the pilot](docs/reproduction.md) · [Research archive](https://huggingface.co/collections/BurnyCoder/agentic-rl-for-faster-grokking-6b36ebb1c0115c85f6f7bf03)

```mermaid
flowchart LR
  Q[Qwen3.5 + LoRA] --> P[Pi coding session]
  P --> F[Edit method.py]
  F --> D[Development split]
  D -->|Trial feedback| P
  F -->|Submit once| A[Review frozen code]
  A --> T[Fresh CUDA transformer]
  T -->|Predictions| V[Host scores validation]
  V -->|Time reward across four sessions| U[One adapter update if rewards differ]
  U --> Q
```

## What would show learning?

**First Pi sessions** · The agent edited the optimizer twice in the first session and ran out of calls. In the second it submitted a [duplicated comment](results/pilot-checks/835d687f13c5dff55aa0b321543ffcc0a2358e9b3fdf70739b750a21afb1541f.diff). The transformer eventually generalized, earning a positive reward even though the executable program stayed the same. The [development table](reports/measurements.md) includes the first failure at full cost. A policy speedup remains untested.

![One reference-equivalent submission showing early memorization and later generalization](docs/first-crossing.svg)

**First hardware checks** · The [calibration table](reports/measurements.md) shows that the reference transformer classified every training pair correctly after 400 updates on each split, while validation accuracy stayed below 5% at that check. The [Qwen replay trace](results/checks/replay.jsonl) covers a short response to a scripted edit history. Neither check measures an improvement from reinforcement learning.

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
* Start with WSL 2, a local CUDA GPU, Python 3.12, [uv](https://docs.astral.sh/uv/) and Node. The [setup and test guide](docs/reproduction.md) covers the pinned environment and the local prompt and accuracy monitor. The public site reads only released data.

## What runs today

The [development entry point](src/grok/__main__.py) targets the first cell. It measures the time allowance on discarded development runs, then attempts a group of four Pi sessions. Each starts from a clean file. The [worker](src/grok/task/worker.py) measures synchronized training segments inside the evaluator's bounds. The scorer excludes message handling, validation, initialization, discarded warmup, Qwen and Pi. These timings depend on the machine. One group can produce no update if all rewards tie.

An [admission check](src/grok/pilot.py) automatically accepts only the reference program and structurally equivalent changes to bounded AdamW settings. Other code is preserved for review by digest. Record a decision and its rationale in the matching local `.review` file with `accept` or `reject` on line one. Inspect the training path, state changes, labels, task knowledge and timing first. Never automatically approve arbitrary Python. Isolation and timing checks cannot independently prove eligibility. Running the same command resumes completed slots and frozen submissions. A pause during a development tool call restarts that unfinished session from its seed.

The other cells are registered. Their live interventions, knowledge-specific admission rules, journal and formal evaluation are pending.

## Work remaining

- [x] Verify both agent loops against controlled transcripts, score boundaries and isolation. See the [test records and limitations](reports/reviews/pilot-code.md).
- [ ] Measure memory and throughput through an update and checkpoint reload.
- [ ] Complete Experiment 1, its matched controls and a separate memory study.
- [ ] Proceed in registered order. Publish results, negative findings and incomplete work separately.
