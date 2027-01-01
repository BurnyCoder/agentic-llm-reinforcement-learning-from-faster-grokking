# Experiment 1 · General-purpose edits with native Pi

**Development · 1 January 2027.** [Timing calibration](../../measurements.md) and [short replay](../../../results/checks/replay.jsonl) complete. Policy evaluation pending. [Registration](../../preregistration.md) · [Run order](../../runs.md) · [Setup](../../../docs/reproduction.md) · [Decisions](learnings.md)

## Question and prediction

Does reinforcement learning reduce the average time a fresh transformer needs to reach 99% validation accuracy, relative to a frozen copy of the same coding policy? Both agents use native Pi and the same search budget. A positive paired difference means the trained agent saved time. The registered practical gain is 10% of the common time allowance.

This study allows direct generalization. A first crossing does not establish grokking. [Experiment 2](../../runs.md) additionally requires an earlier observation with at least 99% training accuracy and at most 10% validation accuracy. Experiment 13 measures the third consecutive qualifying check.

## What changes during an episode

1. Start a fresh [Pi session](../../../pi/README.md) with the [reference method](../../../src/grok/task/method.py). The agent can inspect and edit this one file, request up to two development trials and submit one method within 12 model calls. It can change general learning methods between runs. Hand-coded modular addition, operand-specific representations and evaluator changes are ineligible. Review [the tool contract](../../../src/grok/harness.py) and record restrictions on which proposed edits were actually runnable.
2. The [pilot](../../../src/grok/pilot.py) caps development trials at 400 updates. Bounded literal changes to AdamW settings can run automatically. Other syntactically valid edits that change the Python syntax tree require a [source decision](../../../docs/reproduction.md#review-a-method-and-resume) before execution. Track reviews and rejections because they can affect which methods get tried.
3. The [host](../../../src/grok/runner.py) prepares a fresh [split](../../../src/grok/task/data.py) and scores predictions. Inputs are ordered triples `(a, b, 113)`, with the last token marking the answer position. The correct answer is `(a + b) mod 113`. Class 113 remains a possible wrong prediction. The unedited [reference model](../../standardized-methods-review.md#reference-transformer) uses full-batch AdamW with learning rate 0.001, betas (0.9, 0.98), decay 1 and a ten-update warmup.
4. Check at initialization and provisionally every 25 full passes. The [verifier](../../../src/grok/evaluation.py) requires at least 8,850 of 8,939 validation answers correct before the budget expires. Accumulate synchronized wall-clock time for training blocks. Exclude evaluation, inference, tool use and setup. Record full elapsed time separately.
5. For a valid hit, use its measured training seconds as cost C. For a timeout, invalid submission or missing submission, use the common allowance B. The terminal reward is `1 − C/B`. A verified infrastructure fault invokes the [retry rule](../../preregistration.md#clock-and-verifier). Preserve the original attempt.

## Policy and verification

Begin with [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc), text only, BF16, thinking off. The [policy implementation](../../../src/grok/qwen.py) uses a context limit of 8,192 tokens, up to 512 generated tokens per call and temperature 0.8. Train rank-8 low-rank adapters on the query and value projections with scale parameter 16 and no dropout. The [registered pilot](../../preregistration.md#pilot-and-locking-rule) starts with seed 42, AdamW at 0.00002, zero adapter weight decay and unit gradient norm limit. The smaller model is a conditional memory fallback. Select a common revision before formal comparisons.

Collect four independent sessions on the same scenario before changing the policy. The [update](../../../src/grok/training.py) subtracts the mean reward, averages over sampled action tokens within each session and averages equally across sessions. A tie yields no step. Check sampling against replay, gradients, memory use and checkpoint restoration before committing to a training duration.

## Evidence needed for a conclusion

Pair trained and frozen submissions on fresh hidden scenarios. Hold the split, initialization, decoding seed and time allowance fixed within each pair. Randomize execution order in balanced blocks. Each policy makes a single final submission before scoring. Compute `D = C_frozen − C_trained` per pair. Report the mean, paired 95% bootstrap interval when defined, all failures, hit rates, update counts, time per update and full elapsed cost.

Under the [analysis rule](../../preregistration.md#inference-and-reporting), an interval wholly above zero supports improvement for these trained weights. An upper bound below `0.1 × B` rules out the proposed practical gain. An interval spanning zero is inconclusive about direction. An underpowered comparison remains exploratory. No pilot observation can substitute for the locked evaluation.
