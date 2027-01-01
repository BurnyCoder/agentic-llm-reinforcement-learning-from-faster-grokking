# Experiment index

**Prerelease record · 1 January 2027.** All study IDs are pending. The [run matrix](../runs.md) fixes their numbering and order. The [progress log](../progress.md) tracks resources and execution. This index distinguishes design decisions, development checks and evidence from locked comparisons.

The coding agent edits how a small transformer learns addition on a clock with 113 positions. The transformer sees a random subset of the addition table. A separate evaluator times its training and counts how many remaining answers it gets right. Faster correct training earns more reward. We ask whether this feedback helps the coding agent find better methods than the same agent before reinforcement learning.

| Study or comparator | Learner and intervention | Evaluation | Status |
|---|---|---|---|
| [01 · Pi native](experiment-01/experiment.md) | Qwen3.5 with trainable low-rank adapters edits general training code between runs | First scheduled check at 99% validation accuracy | [Calibrated](../measurements.md) |
| Frozen comparator for 01 | Same starting policy, native tools and search allowance, unchanged weights | Paired capped seconds on hidden scenarios | Pending |
| Reference and [controls](../implementation.md#controls-and-ablations) | Original transformer, fixed edits, tuned methods, random search, disabled learning and shuffled labels | Separate search quality, method quality and shortcuts | Pending |
| [02–52](../runs.md) | Independent agents vary knowledge, timing, objective, harness or interface | First crossing, earlier memorization requirement or three consecutive hits | Planned |

The [starting transformer](../../src/grok/task/method.py) has one causal layer, four heads, width 128 and 512 ReLU units. Full-batch AdamW trains it on [3,830 ordered pairs](../../src/grok/task/data.py). The remaining 8,939 form the validation set. Each episode starts from fresh code and toy weights. The policy can learn across episodes. A later journal comparison tests whether supplying a written research history helps a frozen agent.

The [study mapping](../../src/grok/study.py) defines all 52 conditions. The [initial agent path](../../src/grok/harness.py) covers general-purpose edits between runs targeting the first crossing. A defined study ID is a plan for a separate training job. Calibration, scripted tool responses and isolated development trials cannot fill a study result.

For each executed condition, attach the model and code revisions, split and seed records, budget, intervention, success and failure counts, eligibility review, timing distributions, resource measurements, uncertainty and limitations. Preserve invalidated infrastructure attempts separately. See [design lessons](learnings.md), [Experiment 1 notes](experiment-01/learnings.md) and [reproduction instructions](../../docs/reproduction.md).
