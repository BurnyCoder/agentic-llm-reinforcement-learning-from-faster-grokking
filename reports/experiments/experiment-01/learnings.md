# Experiment 1 · Decisions before measurement

**1 January 2027.** No pilot findings are recorded here. These are the reasons for the initial choices and the questions to resolve in development. [Experiment protocol](experiment.md) · [Study decisions](../learnings.md)

## Why these settings

* The [reference implementation](../../standardized-methods-review.md#reference-transformer) fixes the starting optimizer, warmup and split. Holding them fixed at the start of every episode makes an agent's edits identifiable. Preserve the submitted source and compare it with the original before attributing a speedup.
* The [pilot settings](../../preregistration.md#pilot-and-locking-rule) constrain memory and search cost on one local GPU. Low-rank adapters train only a small subset of parameters. Serial sampling and replay reduce simultaneous allocations. Rank, learning rate, context length and group size are provisional engineering choices. Measure peak usage during both generation and backward passes before deciding whether this model fits.
* A [group-centered update](../../../src/grok/training.py) compares attempts made on one scenario. If all rewards are equal, subtracting their mean gives zero for every attempt. A completed group alone therefore supplies no evidence that the policy changed. Record the rewards, whether a step occurred and whether restoring the checkpoint reproduces the intended state.

## What to inspect first

| Observation to look for | Interpretation and response |
|---|---|
| No accepted submissions | Inspect rendered prompts, tool calls, the edit review and stop reasons. Separate an actual agent failure from missing capture. |
| Four consecutive groups with no reward differences | Follow the [registered diagnostic rule](../../preregistration.md#pilot-and-locking-rule). Inspect submission quality, timing allowance and trace completeness. Document any amended pilot before rerunning. |
| A much faster submission | Compare update count with seconds per update. Check initialization, shuffled labels, disabled learning, source eligibility and whether training occurred outside the measured interval. |
| A higher success rate among completed attempts only | Recompute with every validly recorded failure charged the full cap. Compare paired savings and hit rates together. |
| A changed rank or missing earlier gap after subsampling checks | Apply the [cadence decision](../../preregistration.md) to the same learning paths before freezing formal evaluation. |

Future entries should identify the exact run, logs, code revision, observed failure or result, decision and follow-up evidence. Retain unsuccessful attempts and distinguish planned checks from post hoc explanations.
