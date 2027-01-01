# Can a coding agent learn to speed up generalization in a small transformer?

**Preregistered protocol · 1 January 2027 · [Development results](measurements.md) · Policy comparison pending**

The first development session ended without a submission. Its [two failed edits](experiments/experiment-01/learnings.md#first-policy-trajectory) reveal an interface mismatch between the optimizer and the method that calls it. This observation alone cannot estimate agent performance.

The second submission [reached the target](measurements.md#first-successful-pilot-submission) with no executable change. It provides an example of delayed generalization and shows why reward alone cannot demonstrate that the agent found a better method.

The [paper](paper.pdf) describes two learners. A small transformer learns to add pairs of numbers modulo 113. A [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) coding agent edits how that transformer learns. The experiment asks whether rewarding faster training helps the agent find better edits than the same model with frozen weights. The task follows [Nanda et al.](https://arxiv.org/pdf/2301.05217#page=3) and their [reference implementation](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/transformers.py#L437-L473).

## What counts as a success?

In [Experiment 1](preregistration.md), both agents use Pi’s native editing tools. They can test general-purpose changes between runs and each submit one method. A separate evaluator starts a fresh transformer and records the first scheduled check with at least 99% validation accuracy. Only time spent training that transformer earns or loses reward. We will report agent inference, tool use and total elapsed time separately.

For a valid hit before the common time limit, the agent earns the fraction of that allowance left. Failures, timeouts and invalid edits receive zero and count as the full allowance in the comparison. The [training protocol](implementation.md) uses four independent sessions on the same scenario per group and one adapter update when their rewards differ.

Fast generalization alone says little about [grokking](https://arxiv.org/pdf/2201.02177#page=3). Separate experiments require an earlier snapshot with at least 99% training accuracy and at most 10% validation accuracy. Four later follow-ups measure time to the third consecutive check at or above 99% validation accuracy.

## How will we judge the evidence?

The [registered analysis](preregistration.md#inference-and-reporting) pairs identical unseen scenarios and subtracts the trained policy’s capped training time from the frozen policy’s. Positive values mean seconds saved. The practical threshold is 10% of the shared allowance. A paired 95% interval wholly above zero supports improvement for the tested policy. An upper bound below the practical threshold rules out that size of gain. A shortfall against the planned sample size makes the comparison exploratory.

The [controls](implementation.md#controls-and-ablations) include the original transformer, tuned and random search alternatives, fixed edits, shuffled labels, disabled learning and component removals. A speedup could come from cheaper updates, fewer updates or more frequent successes. We will report these separately. Repeating the same finite task on fresh splits cannot establish transfer to other problems.

The [run matrix](runs.md) covers 52 independent policies across Pi and Python, native and matched interfaces, different knowledge restrictions, and edits before or during training. Experiment 1 takes priority. The [progress log](progress.md) tracks execution separately from this protocol. The [paper source](paper.typ) contains both vector diagrams and the pending comparison table.
