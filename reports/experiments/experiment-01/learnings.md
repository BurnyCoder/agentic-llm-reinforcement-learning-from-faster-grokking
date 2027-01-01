# Experiment 1 · Decisions and pilot observations

**1 January 2027.** [Experiment protocol](experiment.md) · [Study decisions](../learnings.md)

The [calibration](../../measurements.md) reproduced the training and validation gap. The [short Qwen trace](../../../results/checks/replay.jsonl) established that we can load the agent, sample and backpropagate through a scripted example. The first [real Pi action sequence](../../../results/pilot-checks/paused.jsonl) reached an edit and trial. The agent removed the scheduler and changed the return contract. The [review](../../../results/pilot-checks/09c832c5f6aa89aa90ec7e3e00ca5aaa350b4bfcc471cd0c6e6589ada4293cfc.review) permitted isolated execution without repairing the code. No score, trial observation or policy update had occurred when review paused execution.

The first implementation lacked a durable sample until submission. Preserve this interrupted run and restart the entire first development group with identical seeds. Compare its initial decoded actions to the recorded digests. The revised runner saves each completed action and trial reply with its request digest and generator state, and checks Pi's turn count. A recovery is development evidence only. Do not use partial durations in forecasts.

## First policy trajectory

The [same-seed restart](../../../results/pilot-checks/recovered-prefix.jsonl) reproduced every recorded decoded action in the [interrupted prefix](../../../results/pilot-checks/paused.jsonl). This verifies equal decoded text up to the first trial. It does not show token-wise probability or optimizer equivalence. The [first edit](../../../results/pilot-checks/09c832c5f6aa89aa90ec7e3e00ca5aaa350b4bfcc471cd0c6e6589ada4293cfc.diff) produced a [worker exception](../../../results/pilot-checks/trial-1.log). The [next edit](../../../results/pilot-checks/5735d31bfe67ff11b9095f53e2144ba95f2fdd69c1f161b4d387f3a2cb076114.diff) supplies two return values but leaves the scheduler absent. Both edits met the knowledge and timing restrictions. Development failures are observations for the model. Only its submitted method is scored.

The [second trial](../../../results/pilot-checks/trial-2.log) failed at the still-present scheduler call. The [last tool](../../../results/pilot-checks/episode-1.jsonl) was a read, so the agent ran out of calls. The [outcome](../../../results/pilot.jsonl#L4) counts as no submission. Its reported elapsed duration covers only the final process after review. Do not use it to forecast duration. A candidate that changes an optimizer must preserve both its return interface and the assumptions made in the update step. That is a diagnosis of this failure, not evidence of why other sessions might fail.

## Second policy trajectory

The [next agent](../../../results/pilot-checks/episode-2.jsonl) submitted a [comment-only edit](../../../results/pilot-checks/835d687f13c5dff55aa0b321543ffcc0a2358e9b3fdf70739b750a21afb1541f.diff). Comparing the parsed Python syntax trees confirmed identical code. It passed the [first-crossing rule](../../measurements.md#first-successful-pilot-submission) after an earlier high-training, low-validation observation. The positive reward shows that the original method can succeed on this split. It gives no evidence that the agent improved the algorithm. We retain this result and the failed first session. Success under the registered rule is distinct from faster performance than a control.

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
