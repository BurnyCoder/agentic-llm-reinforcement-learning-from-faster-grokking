# Training LLM agents to speed up grokking

Approved research design · The [preregistration](preregistration.md) fixes pilot decisions and controls. See the [run ledger](runs.md) for execution status.

Train **52 independent Qwen3.5 agents** to find faster ways to train a small modular-addition transformer. Compare [Pi](https://pi.dev/) with the custom Python harness in two independent studies. A harness manages the conversation, edits and tool calls. One evaluator rewards only the time the toy transformer spends training to reach its target.

**Start with Experiment 1 in Pi.** Use Pi’s own prompt and tools. The agent edits code between runs using general-purpose methods. Test whether reinforcement learning helps it reach 99% validation accuracy faster than frozen Qwen3.5 under the same search budget.

[Implementation](implementation.md) · [Literature](literature-review.md) · [Training inside Pi](pi-evidence.md)

# In scope

- Use Qwen3.5 for the coding agents and the frozen LLM baseline.

- Start with the modular addition transformer from [Neel Nanda and colleagues](https://arxiv.org/abs/2301.05217).

- Give the LLM agents open-ended code editing. They can write new model and training code, including architectures, optimizers, losses, curricula and initialization methods. They can observe how the modified transformer learns.

- Study each level of task knowledge as a separate research task. Keep the two reward experiments separate within each task.

- Run all LLM inference, reinforcement learning, toy transformer training and model evaluations on the local GPU. Use no paid or remote compute.

- Finish training, evaluation and controls for each agent before moving on. Keep all 48 main experiments and four later follow-ups in the plan even if the week ends before all finish.

# What prior work changes

**The question is narrower than whether agents can speed up training.** [Tian and Yang](https://arxiv.org/pdf/2609.36393v3#page=33) already trained a Qwen3.5 policy to propose transformer training changes. Their [scorer](https://github.com/MuhangTian/Reward-rate-Policy-Gradient/blob/10f388b83dea83c13e8c5e6a307f4ddae2994fae/nanogpt/speedrun/reward.py#L10-L61) also rewards model quality. [A-Train](https://arxiv.org/pdf/2611.35680#page=3) searches over training algorithms and systems. Here we test whether reinforcement learning helps Qwen3.5 itself find faster methods under the same search budget, with transformer training time as the sole reward.

**Train the model through Pi.** [ShopSimulator](https://huggingface.co/mrzhao13/qwen3.5-2b-shopsimulator-grpo-rl500-1ep/blob/main/README.md#L31-L64) used Pi with Qwen3.5-2B and four attempts per task, after supervised training on demonstrations. [XDE10](https://github.com/XDE10/coding-harness-rl/blob/ab06a4a5dbd38b35a94bae386cf8f29a8eb0d22c/README.md#L67-L87) alternated coding and model updates on one large GPU. These studies support trying this approach. Whether it fits the laptop and learns from transformer training time alone is still open.

**Review first and revisit the evidence when blocked.** Search for existing solutions before choosing a method, starting each new task or fixing a problem. Read the important papers in full, including appendices. Check their math, code, raw evidence and negative results against repositories, model cards, Kaggle work, technical discussions and library documentation.

**Reuse what fits.** Cite the exact source and version for each component. Prefer the original implementation when its license and assumptions fit. Explain any change, predict how it could help and test it against the original. Record disagreements and separate published results from local measurements.

**Proposed stronger comparisons.** Retest the [AngularMuown combination from an earlier screen](https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer/blob/365b5f351e923b0f2ba9c5b3ccfad575908a4a8b/README.md) and [normalization before the feed-forward block](https://arxiv.org/pdf/2602.06702#page=3) under the same timer as the agent. The earlier studies used different clocks or targets. A win over the original transformer alone would leave the value of training Qwen unresolved.

# Which evaluation determines the reward

**Fastest generalization.** For every row marked Generalization, use the first scheduled evaluation with at least 99% validation accuracy. Direct generalization counts, even when the transformer skips memorization.

**Fastest grokking.** For every row marked Grokking, require an earlier evaluation with training accuracy ≥99% and validation accuracy ≤10% at the same time. A single such observation before the first 99% validation result is enough. There is no minimum delay. Count all transformer training before the qualifying result, including training before the gap.

[Nanda et al.](https://arxiv.org/pdf/2301.05217#page=31) distinguish delayed generalization after overfitting from direct learning. The numerical thresholds above are this study’s definition. In [Omnigrok, Figure 7](https://arxiv.org/pdf/2210.01117#page=8), constraining weight norms largely removed the delay. A run that generalizes directly qualifies for the generalization objective only.

**Three checks.** Experiments 13, 26, 39 and 52 reward the training time accumulated by the third consecutive scheduled evaluation with validation accuracy ≥99%. A dip resets the streak. All training time already spent still counts. The 48 main experiments keep the first-crossing rule.

# Two independent harness comparisons

**Native prompts and tools.** Compare Pi’s own system prompt and editing tools with the custom harness’s own prompt and tools. Give both the same task, permissions, information and budgets. This tests each harness as a complete system. For example, compare Experiment 1 with 27.

**Identical prompts and tools.** Give Pi and the custom harness the same system prompt, task text, tool definitions, implementations and result format. Each retains its own agent loop. This tests whether the two loops differ with the same interface. For example, compare Experiment 14 with 40.

**Verify what Qwen sees.** Replay the same history through both matched harnesses and require identical input tokens and tool definitions at the model. [Pi’s prompt override](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/docs/extensions.md#L615-L659) supports this test. Let each agent make its own decisions in real episodes. Record where their histories diverge.

# Experiment order and matched pairs

**Run each column from top to bottom, then move right.** Finish Pi native (1–13) and Pi matched (14–26) before custom native (27–39) and custom matched (40–52). Each column contains 12 main conditions and one later three-check follow-up. Each number identifies a separately trained agent.

Start every agent from the same pretrained Qwen3.5 checkpoint. Keep learned adapters, optimizer state, workspaces, memories and proposed code separate across all 52 experiments. A matched agent starts fresh even if the same harness has finished its native studies.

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

**General-purpose methods.** The agent can invent a new optimizer or architecture without relying on the arithmetic of the task. Whether a method transfers to other tasks remains an empirical question.

**Task-specific knowledge.** Representing each operand as a point on a circle is allowed. The transformer must learn how to combine the operands. [Fourier initialization](https://arxiv.org/pdf/2603.05228#page=6) illustrates how to supply this structure.

**Unrestricted solutions.** The agent may supply the full algorithm, even through [analytically chosen weights](https://arxiv.org/pdf/2301.02679#page=4). Report hardcoded and learned solutions separately. An engineered delay can mimic grokking, so a high score alone cannot establish that the model learned.

## Later follow-up in each column

**Compare 1 with 13, 14 with 26, 27 with 39 and 40 with 52.** Within each pair, hold the harness, prompt, tools, starting checkpoint, general-purpose edits between runs, evaluation schedule, data, deadline and training budget fixed. Change only the success criterion. Evaluate both agents under both criteria on fresh matched runs.

For example, consider successive validation scores of 99.1%, 98.9%, 99.0%, 99.2% and 99.4%. The first-crossing agents in the first row stop at check 1. The three-check agents in the final row stop at check 5 because check 2 broke the streak. Three checks do not guarantee continued accuracy.

# How the two harnesses work

**Experiments 1–26 use Pi.** The [Pi coding-agent SDK](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/docs/sdk.md#L24-L56) runs the agent loop and manages conversation history and tool calls. Qwen3.5 proposes edits using Pi and runs them in an isolated workspace. [Polar, §4.1](https://arxiv.org/pdf/2605.24220#page=10) provides a precedent for training Qwen3.5 through Pi on software tasks.

**Experiments 27–52 use the current harness.** Use the custom Python loop described in the original plan. It sends observations to Qwen3.5, handles tool calls and collects the final method or live edits. Pi plays no part in this loop.

**One evaluator for both.** Keep open-ended editing, development trials, available feedback and enforced limits comparable. Both harnesses use the same local Qwen3.5 model service and training algorithm. Only the evaluator controls hidden data, timing, validation and reward. Every episode earns one speed score. Tool calls, logs and intermediate metrics earn no points.

**Independent episodes first.** Each episode starts from the reference code with a clean workspace and empty history. The agent can inspect its own edits and results within that episode. Across training episodes, only the learned weights and training state carry forward. The full archive remains available to researchers.

**Memory comparison afterward.** After each independent primary evaluation, test trained and frozen Qwen3.5 with and without the same read-only journal of that experiment’s earlier development work. Neither model receives further training. Keep journals separate across all experiments, including native and matched runs on the same harness.

**Between runs.** The agent edits code, trains a new transformer, reviews the results and revises its method. For example, it might inspect the learning curves and change weight decay before restarting. The submitted code must run on its own. [SandMLE](https://arxiv.org/pdf/2604.04872#page=6) illustrates training an agent across multiple actions and observations.

**During training.** The agent observes a running transformer and changes how training proceeds while keeping the state of that run. It could change weight decay when training and validation accuracy diverge. [Interactive Training](https://aclanthology.org/2025.emnlp-demos.65.pdf#page=5) demonstrates live learning rate adjustments.

**Proposed live edits.** Allow open-ended edits to the model and training code at checkpoints. Require the agent to specify how an architecture change carries learned weights forward and how it treats optimizer state. Log any reset. Pause timing while the agent edits. Resume from the accumulated training time and preserve the run history, even after a reset. [Net2Net](https://arxiv.org/abs/1511.05641) illustrates preserving learned behavior when widening a network. [PyTorch](https://docs.pytorch.org/docs/main/generated/torch.optim.Optimizer.state_dict.html) explains why optimizer state needs explicit checks when parameters change.

# Reward only transformer training time

**Count only the toy transformer’s training time.** Sum the wall-clock seconds spent running its training steps in the scored run. Count the training batches, forward passes, loss, backpropagation, optimizer updates and other work the learning method needs to make those updates.

**Pause for everything else.** Exclude setup, initialization, compilation, accuracy checks, live Qwen inference, harness processing, tool overhead, code edits, logging and checkpoint I/O. Earlier development runs and training Qwen itself also stay outside the reward. A training step still counts when a tool launches it.

**Example.** A transformer trains for 15 seconds, pauses for a 60-second agent intervention, then trains for another 30 seconds. Accuracy checks take 5 seconds in total. If the last check is the first qualifying one, the reward uses **45 training seconds**. The full 110 seconds count toward the weekly budget.

**Proposed scoring rule.** Let *T* be accumulated transformer training seconds at the qualifying check and *B* the common limit in training seconds. Return `1 − T/B` for a valid success with `T < B` and zero otherwise. The example earns 0.55 with a limit of 100 training seconds. Record timeouts, invalid runs and wrong learning patterns separately. Retry infrastructure failures without treating them as agent outcomes.

**Accuracy measurement.** Compare unrounded accuracy on the full validation split against the assigned threshold at a fixed schedule controlled by the evaluator. Training accuracy is a diagnostic for the generalization objective. A later accuracy drop cannot change the reward for a first crossing.

**Example using the reference split.** The [original code](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/transformers.py#L437-L444) shuffles all ordered input pairs. With [modulus 113 and a 30% training fraction](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/transformers.py#L27-L54), the transformer trains on 3,830 pairs and the evaluator checks the remaining 8,939. It needs at least 8,850 correct answers. A result of 8,849 rounds to 99% on some displays and does not qualify.

**Stability audit.** [Power et al.](https://arxiv.org/pdf/2201.02177#page=3) used a first crossing at 99%. A [study of Muon on modular arithmetic](https://arxiv.org/pdf/2607.20512#page=4) reports cases where an early lead disappeared when the authors checked stability. In addition to the four later follow-ups, measure subsequent drops in separate evaluation runs. Leave the first recorded rewards intact.

**Initial overfitting on the reference split.** The grokking criterion requires at least 3,792 of 3,830 training pairs correct while at most 893 of 8,939 validation pairs are correct at the same check. If the first 99% validation result arrives without that earlier gap, record that the run missed the study’s grokking criterion. It can still qualify for the generalization objective. Record the observed delay separately.

**Make timing comparable.** The evaluator starts and stops the training timer. [Synchronize the GPU](https://docs.pytorch.org/docs/2.16/generated/torch.cuda.synchronize.html) at each boundary. An accuracy check confirms the result at the accumulated time of the last completed update. The evaluation itself adds no seconds. Randomize timing order within each pair on the same hardware.

**Proposed schedule.** Following [MLPerf’s example-count convention](https://github.com/mlcommons/training_policies/blob/master/training_rules.adoc#L437-L475), compare methods after common amounts of training data. Evaluate train and validation on the same weights. Check a finer schedule during development before locking the interval. [AlgoPerf](https://arxiv.org/pdf/2306.07179#page=27) explains why step counts can hide differences in cost.

**Report full costs separately.** Log transformer training seconds, updates, examples, validation, agent inference, tool use and total elapsed time. All real time spent on the experiment uses the shared week. Only training seconds determine the speed score. Keep the independent assessment of whether the transformer learned.

[FantasticML’s Accelerating Grokking benchmark](https://fantastic-ml.com/tasks/accelerating-grokking/) includes the one-layer Nanda transformer. It fixes the networks and scores the first step that reaches an accuracy target. Here agents can change the architecture. We measure the training time their methods require, including differences in the cost of each update.

# Proposed comparison

**Measure the value of training in each setting.** Compare each agent against frozen Qwen3.5 in the same harness with the same interface. Start with Experiment 1. Use equal token, tool and trial limits and report transformer training seconds saved per paired episode.

**Compare like with like.** For each row, compare Pi native with custom native, then separately compare Pi matched with custom matched. Once both agents in a comparison are frozen, evaluate each checkpoint and the frozen base model in both harnesses on fresh scenarios under that interface. Randomize evaluation order. These tests require no additional training.

**Interpret the comparisons separately.** The native comparison measures the combined effect of the prompt, tools and loop. The matched comparison narrows the question to how each harness runs the interaction. If one harness leads only under native settings, further tests would be needed to separate the contributions of prompts and tools.

**Account for training order.** Pi trains first and native comes before matched within each harness. Record software versions and retest a fixed method to detect timing drift. Report each comparison only after both sides finish. A difference between training periods could still affect the result.

Match data, compute and feedback within each comparison. Recreate the [reference split](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/transformers.py#L437-L444) independently for each trial. Keep development runs, reward runs and final evaluation episodes separate. Freeze the agent before final tests. Withhold their outcomes from training.

Fresh splits measure performance on new runs of the same task. The finite addition table can recur across episodes. Report accuracy separately for pairs whose reverse was also absent from that transformer’s training data.

For live agents, compare decisions made on the current run with a fixed schedule recorded on an earlier run. This tests whether reacting to the current learning curves helps.

Compare the first proposal and final submission for agents editing between runs. Count failed attempts. [MLE-bench, Figure 3](https://arxiv.org/pdf/2410.07095#page=7) shows that extra attempts can improve results. [TTT-Discover, Table 8](https://arxiv.org/pdf/2601.16175#page=16) illustrates how to test the contributions of model updates and reuse of earlier solutions separately.

Within each task and intervention mode, compare each trained agent with the original transformer, a tuned optimizer and the same LLM with its weights frozen. [Omnigrok, Appendix C](https://arxiv.org/pdf/2210.01117#page=13) shows why tuning matters. Changing weight decay alone affected the number of steps to generalize.

The shared independent evaluator controls the examples, labels, timing and scoring in every task. For the unrestricted experiments, let the agent optimize the raw score and audit what it discovers. Report how often shortcuts win. [Yang et al.](https://arxiv.org/pdf/2509.01684#page=3) observed an ML agent bypass training on another task.

Test promising changes before the first update, with updates disabled throughout, and with [shuffled training labels](https://arxiv.org/pdf/1611.03530#page=4). Inspect how each method combines the operands and remove the proposed change to test its contribution. A fixed sum calculation followed by a learned classifier could pass the behavioral checks alone.

# Local training budget

**Hardware and time.** The laptop has one NVIDIA GeForce RTX 5070 Laptop GPU. The local `nvidia-smi` check reported 8,151 MiB of video memory. The week provides up to 168 GPU hours in total. The number of agents that can finish depends on measured throughput.

**Proposed pilot.** Start with [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) for text and tool calls. Keep the pretrained weights in 16-bit bfloat precision and train a separate low-rank adapter (LoRA) for each agent. [Unsloth’s Qwen3.5 training guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune) cautions that 4-bit quantization can change this family’s behavior more than usual. During the first 12 hours, measure peak memory and the time needed for a full episode, policy update and checkpoint reload.

**Fallback within Qwen3.5.** If the 2B setup cannot complete a usable episode and update within local memory, test [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) on development runs. Lock one common checkpoint, precision and model-side tool parser before the formal comparisons. The full training workload has not yet been measured on this GPU.

**Proposed update.** Use [group relative policy optimization (GRPO)](https://huggingface.co/docs/trl/grpo_trainer) to compare four attempts on the same problem under unchanged weights. Score each full session once. Train only on the agent’s sampled actions and give all four sessions equal weight, even if they make different numbers of calls.

**Keep speed differences.** Four successful methods can take different amounts of training time. Keep that signal by subtracting the group’s mean reward. Skip an update if all rewards tie. Avoid dividing by the group’s standard deviation, which could amplify timing noise. Add no reward for fewer calls or tokens.

**Feasibility check.** At the start of each column (1, 14, 27 and 40), verify a full session, a real update and checkpoint recovery. Confirm the next model request uses the new weights. Test live edits in 7, 20, 33 and 46. Track peak memory by phase, training seconds, total elapsed time, valid edits, timeouts and how often groups yield different scores.

# Training order and completion

**Finish one agent at a time.** Use the same one-week local budget across all four columns, including pilots, failures, controls and fresh evaluations. At the limit, preserve any unfinished checkpoint and list pending experiments. Do not shorten training to cover more rows.

**Second agent.** Once Experiment 1 is complete, run Experiment 2 in Pi from the same pretrained starting point with the additional grokking criterion. Repeat that contrast within each later column. A single trained agent per condition limits conclusions to those checkpoints.

**Proposed stopping rule.** Use development timings to set a fixed training budget and evaluation sample size before the main run. Reserve enough time to evaluate the agent. Complete that budget, diagnose failures and document any changes to the protocol. A negative result can complete an experiment. A run interrupted by the weekly limit remains incomplete.

**Proposed primary test.** Lock the trained agent on development data and compare it with the original LLM using equal tool, token and experiment budgets. Use [separate evaluation seeds](https://proceedings.mlr.press/v202/eimer23a/eimer23a.pdf#page=9). Start each matched trial with empty histories, let each agent submit one final method, then measure the time spent training a fresh transformer. For live agents, run the controller on a fresh training history.

**What counts as improvement.** Compare average transformer training seconds saved per matched pair. Assign the full training-time limit to every failed submission and report success, invalid submissions and timeouts separately. Compare the strongest fixed development method as well. If the trained agent beats frozen Qwen but loses to a fixed recipe, report both findings.

**Uncertainty.** Report paired differences and confidence intervals across independent evaluation trials. Rerunning the toy transformer with fresh seeds measures uncertainty for the trained agent. Independent LLM training seeds are needed to measure variation in the reinforcement learning process itself. See [Henderson et al.](https://arxiv.org/pdf/1709.06560#page=5) and [Agarwal et al.](https://github.com/google-research/rliable).

# Implementation milestones

1. Complete the literature, state-of-the-art and methods reviews. Publish the reviews, preregistration, run matrix and README before any results. Independently check the sources and design. Publish both harness integrations, the common evaluator and tests before running models, then verify the toy problem, clock and reward.

2. Test both harnesses with the same scripted actions. Check that delays in validation and live inference leave the reward unchanged. Verify the matched inputs at the model. Verify a full coding episode, an actual update and recovery on the laptop in Pi. Set the main budget using development data.

3. Train Experiment 1 with independent episodes. Compare it with the original LLM in Pi under equal search budgets, then run the journal comparison. Finish the controls, independent review and public evidence before the next agent.

4. Complete both Pi columns before starting the custom harness. Compare native and matched conditions independently on fresh trials once the relevant checkpoints are frozen. Report results separately for each task, harness and interface.
