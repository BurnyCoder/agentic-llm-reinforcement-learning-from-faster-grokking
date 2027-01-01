# Research decisions and open questions

**Development · 1 January 2027.** The [first trajectory](experiment-01/learnings.md#first-policy-trajectory) shows why the evaluator must charge the full allowance for a missing submission. Dropping this session would hide a failure in the editing loop. Initial design decisions follow.

| Evidence | Decision | What still needs to be measured |
|---|---|---|
| [The reference loss helper](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/helpers.py#L105-L114) computes float32 log probabilities despite a float64 comment. The [model review](../standardized-methods-review.md#reference-transformer) also identifies a marker output and trainable biases. | Preserve those behaviors in the [starting method](../../src/grok/task/method.py). | Compare logits, gradients, learning rates and optimizer steps against independent calculations. |
| [Power et al.](https://arxiv.org/pdf/2201.02177) describe delayed generalization. A method that generalizes immediately need never enter the high-train, low-validation regime. | Register distinct first-crossing and earlier-gap objectives. A third, later objective requires repeated hits. | Check whether evaluation frequency hides a qualifying gap or changes method ordering. |
| [Hugging Face’s harness study](https://huggingface.co/blog/harness-adapters-at-scale) and the [Pi evidence review](../pi-evidence.md) motivate measuring how performance depends on the surrounding agent software. | Train independent policies under native and matched interfaces. Retain the exact actions observed at the model boundary. | Audit tool transcripts, policy replay and transfer across harnesses before interpreting differences. |
| The [registered reward](../preregistration.md#clock-and-verifier) distinguishes successful runs by elapsed training time. Four hits can still have different rewards. | Retain unequal rewards, subtract the group mean and skip tied groups. | Count informative groups, failed groups and actual optimizer steps separately. |

See the [Experiment 1 decisions](experiment-01/learnings.md) for what would make a pilot inconclusive or require a protocol amendment. Link later findings to the [experiment index](experiments.md). Keep discoveries made during development separate from tests specified before seeing the data.
