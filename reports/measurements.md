# Measurements

## Reference transformer timing calibration

**Training allowance for development · 834 seconds.** This calibration measures the unedited transformer. It produces no agent rewards, scored attempts or completed experiments.

The [registered rule](preregistration.md#pilot-and-locking-rule) accepts a set when the longest duration divided by the shortest is at most 1.25. Multiply the accepted median by 200 and round up to the next whole second if needed. The calculation uses unrounded durations.

| Set | Median seconds | Max/min | Decision |
|---:|---:|---:|:---|
| [1](../results/calibration.jsonl#L53) | 4.168344 | 1.193167× | accepted |

Each sample links to its [raw snapshots](../results/calibration.jsonl). Accuracy is measured after 400 full-batch updates. The [worker](../src/grok/task/worker.py) resets PyTorch peak allocation after warmup. Peak MiB is the largest reported tensor allocation in that worker, including any preceding evaluation after the reset. Total device memory use can be higher.

| Set | Sample | Training seconds | Train accuracy | Validation accuracy | Peak MiB |
|---:|:---|---:|---:|---:|---:|
| 1 | [1](../results/calibration.jsonl#L2-L18) | 4.541302 | 100.00% | 4.09% | 213.13 |
| 1 | [2](../results/calibration.jsonl#L19-L35) | 4.168344 | 100.00% | 3.18% | 213.13 |
| 1 | [3](../results/calibration.jsonl#L36-L52) | 3.806091 | 100.00% | 4.54% | 213.13 |

[Recorded cap and durations](../results/calibration.json) · [Calibration code](../src/grok/runner.py) · [Public curves](../docs/data.json)

Regenerate this report and the public curves with `uv run --frozen python scripts/measurements.py`.


## Development pilot · Experiment 1

[Reviewed records](../results/pilot.jsonl) cover 3 distinct slots, 2 scored outcomes and 0 reported optimizer steps. Repeated cached slots count once. Missing outcomes carry no inferred reward. Only scored runs with a recorded outcome contribute curves. These development observations cannot establish an improvement over the frozen policy.

| Slot | Status | Training seconds | Capped seconds | Reward |
|---:|:---|---:|---:|---:|
| [0](../results/pilot.jsonl#L4) | no_submission | 0.000000 | 834.000000 | 0.000000 |
| [1](../results/pilot.jsonl#L327) | hit | 132.569601 | 132.569601 | 0.841044 |

### First successful pilot submission

![Training and validation accuracy](../docs/first-crossing.svg)

| Check | Update | Training seconds | Train | Validation |
|---|---:|---:|---:|---:|
| First gap | 150 | 2.386 | 100.00% | 2.75% |
| Previous check | 7975 | 132.213 | 100.00% | 98.96% |
| First hit | 8000 | 132.570 | 100.00% | 99.34% |

One trajectory, no uncertainty estimate. See the [source review](experiments/experiment-01/learnings.md).
