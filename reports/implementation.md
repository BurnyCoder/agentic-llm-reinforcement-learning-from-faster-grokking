# Implementation and verification for Experiment 1

**First deliverable.** Qwen3.5 works inside Pi with Pi’s native prompt and tools to inspect a transformer, try an edit and submit one method for a fresh timed run. Experiment 1 tests whether reinforcement learning reduces the toy transformer’s training time to 99% validation accuracy compared with frozen Qwen3.5 in the same setup. Experiment 27 repeats that test in the native custom harness. Experiments 14 and 40 repeat it with identical prompts and tools.

The [research brief](plan.md) sets the objectives, hardware limits and order of work. The settings below are proposed starting values. Record them and any fallback rules before collecting results. No model performance or throughput is assumed.

# 1. Register the study before running models

**Start with [Prior work, source checks and reuse decisions](literature-review.md).** Update the search before fixing the design, at the start of each new task and whenever a result contradicts a prediction. Check papers, code, published runs, GitHub issues, Hugging Face, Kaggle, guides, forums and library documentation. Read key papers through the appendices. Trace every decision to the exact source or label it a proposal.

**Literature review.** In `reports/literature-review.md`, record search dates, queries, inclusion reasons and reading coverage. For each important result link the original methods, equations, tables, code and contradictory evidence. Distinguish peer review, preprints, competition results and exploratory screens.

**State of the art.** In `reports/state-of-the-art-review.md`, compare the task, permitted edits, time measurement, target, seed selection and tuning effort. Separate agents trained by reinforcement learning from frozen agents given more search. Identify the strongest methods we can retest fairly and claims that the evidence cannot support.

**Standard methods.** In `reports/standardized-methods-review.md`, record each reusable component, version, license, expected behavior and verification test. Keep upstream code when it fits. For each adaptation, state the reason, the predicted effect, the reference check and the control needed to isolate it. Keep the review findings out of the agents’ initial workspaces.

**Register.** Publish the reviews, `reports/preregistration.md`, `reports/plan.md`, `reports/runs.md` and the README on GitHub before results. Register the [52 independent agents and their comparisons](plan.md). Pi covers 1–26 and the custom Python harness covers 27–52. Predefine separate native and matched analyses. Make Experiment 1 the primary test. Specify splits, hidden evaluation, time boundaries, failure handling, uncertainty, sample-size rule and pilot decisions.

**Check the matrix.** Require each ID from 1 to 52 exactly once. Within each harness, run 13 native experiments and then 13 matched experiments. A Pi experiment pairs with its ID plus 26 in the custom harness. Verify the same task, knowledge allowed, edit timing, target, limit in transformer training seconds, data distribution, model revision and training allowance for each pair.

**Identify the follow-ups.** Only 13, 26, 39 and 52 reward three consecutive checks. Pair each with the first experiment of its own column. Freeze both interface definitions, the shared evaluator and the rules for pilot decisions before training.

**Prediction.** Given the same editing tools, token allowance and trial limits, trained Qwen3.5 will save transformer training time on average against frozen Qwen3.5. Prespecify what size of benefit would be useful and how many independent pairs could detect it within the measured budget. If the budget cannot support that comparison, report an exploratory estimate.

**Independent review.** In `reports/reviews/`, check each claim against primary evidence, reproduce the arithmetic, inspect leakage and reward incentives, and list unresolved conflicts. Verify the public revision and timestamp before the first result. Keep dated amendments and earlier versions. Repeat the source checks after a material change.

# 2. Verify both harnesses and the common evaluator

**Environment.** Initialize this project with [uv](https://docs.astral.sh/uv/concepts/projects/init/), a local virtual environment, a lockfile and ignored `.env` configuration. Test the Linux GPU path with [CUDA under WSL 2](https://docs.nvidia.com/cuda/wsl-user-guide/index.html). Use the laptop GPU exclusively for model work. Keep the environment and evaluator version fixed across timed comparisons.

**Boundaries.** A common runner coordinates isolated candidate execution, timing, scoring, policy updates, checkpoints and reporting. Pi or the custom harness runs the conversation and tool loop. Write tests before each component. Keep the editable model and training files separate from the evaluator, hidden labels, experiment records and reward code.

**Proposed layout.** Keep the command entry point small. Under `src/`, separate `task` (data and transformer), `harness` (Pi and custom integrations), `agent` (local inference and token capture), `training` (policy updates and checkpoints), `evaluation` (jobs, clock, scoring and paired trials) and `reporting` (figures and releases). Mirror these in `tests/`. Store versioned settings in `configs/`.

**Pi, first half.** Pin the [Pi coding-agent SDK](https://github.com/earendil-works/pi/releases/tag/v1.12.0) and a compatible [Node.js version](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/package.json#L93-L98). Launch Pi through [createAgentSession](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/docs/sdk.md#L24-L56) for each episode. Keep Pi in charge of model calls, tool dispatch and turn order in both studies. Subscribe to events and dispose of the session on completion, failure or timeout.

**Session isolation.** Supply [in-memory history and settings](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/examples/sdk/12-full-control.ts#L28-L74), a fresh working directory at a fixed internal path and an explicit resource loader. Disable external tools, inherited instructions and credentials, automatic compaction, background model calls and automatic retries for the pilot. Verify the actual tool list and every model request.

**Custom harness, second half.** Retain the originally planned Python loop for tool requests, editing, trial feedback and submission. It calls the same Qwen3.5 worker directly. Training starts without any Pi session, adapter or history. Both loops use the same runner for development jobs, live state changes and final scoring.

## Two independent training protocols

**Native, 1–13 and 27–39.** Use each harness’s own system prompt, editing tools and tool descriptions. Keep the task instructions, editable files, permissions, observation access and resource limits equivalent. Record exactly what each harness adds to the conversation. These differences are part of the native comparison.

**Matched, 14–26 and 40–52.** Use a single versioned system prompt and task template per condition. In Pi, use the [before_agent_start hook](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/docs/extensions.md#L615-L659) to supply the complete system prompt on every run. Use the same text in the Python loop. Preserve both loops’ own decision about when to call the model, dispatch tools and stop.

**Shared tools in the matched study.** Wrap one implementation of each file, trial, observation and submission operation for both harnesses. Use [customTools and an exact list of tool names](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/src/core/sdk.ts#L65-L98) in Pi. Match names, order, descriptions, argument schemas, result formatting, errors, truncation and quotas. Make the same live controls available when the task allows live edits.

**Common boundaries.** Restrict command execution to the isolated runner. Check that neither tools nor edited code can read the hidden evaluator, other episodes or external project data. Use a fresh policy adapter and training state for each experiment.

Run proposed code in a disposable local environment with no credentials, no network, limited scratch space and bounded resources. Keep validation labels and the timer outside that environment. Validate the isolation before accepting free-form edits. [Network isolation](https://docs.docker.com/engine/network/drivers/none/) and [resource limits](https://docs.docker.com/engine/containers/resource_constraints/) are relevant controls. They do not prove an edit is scientifically valid.

**Before execution.** Merge focused branches through reviewed pull requests. Push the core code, tests, documentation and dashboard to GitHub before initial tests. Check them independently. Before model inference, training or long tests, verify the GitHub and Hugging Face releases, including the paper draft, reports, website and applicable cards. Mark unmeasured results pending.

**Check.** Run the initial tests from a clean environment against the published revision. Verify that only the dedicated runner can write the outcome, and that errors, invalid outputs, timeouts and infrastructure interruptions remain distinguishable. Repeat one interrupted test from a checkpoint.

**Test both harnesses in each study.** Script the same read, edit, trial, error, repair and submission through each harness without a model. Require identical final file contents, trial counts and budget enforcement. Feed both the same synthetic timed events and require the same score. Test that waits, failed edits and live calls neither increase nor reset the accumulated training time. Check cancellation and isolation after a timeout.

**Test matched model inputs.** [Pi’s provider conversion](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/ai/src/api/openai-completions.ts#L1420-L1455) can alter tool schemas. Feed both loops the same initial input and scripted histories including successful tools, errors and repairs. Compare the rendered token IDs at the sampler, ordered tool declarations, observation formatting, decoding parameters and remaining budgets at every shared history.

**Check that the test can fail.** Change one tool description in a fixture and verify that the comparison detects it. Resolve any mismatch before treating the affected pair as matched. Preserve the native results. When real agents take different actions, record the divergence and allow their later histories to differ.

# 3. Reproduce the toy problem

Use [Nanda’s configuration](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/transformers.py#L27-L54) and [split procedure](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/transformers.py#L437-L452). Generate all ordered pairs in row-major order, append the marker token and apply the seeded Python shuffle. Take 3,830 for training and 8,939 for validation. Predict the sum modulo 113 from the final position. For example, 75 plus 60 gives 22.

**Reference model.** Use [one causal layer](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/transformers.py#L158-L299), four 32-dimensional heads, width 128, a 512-unit ReLU block and no layer normalization or dropout. Train both feed-forward biases from zero. Match the Gaussian initialization scales, including the distinct output scale. Use all 114 logits for the loss and count a marker prediction as wrong.

**Reference training.** Match [full-batch AdamW](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/transformers.py#L466-L473) on all parameters, learning rate 0.001, betas (0.9, 0.98), weight decay 1 and the ten-step warmup. Match the [actual float32 log-softmax](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/helpers.py#L105-L114). Pin optimizer version, precision and TensorFloat-32 settings separately from the LLM’s precision.

**Check.** Independently verify labels, split order and disjointness. Compare fixed-weight logits, loss, gradients, actual learning rates and parameters over the warmup and first full-rate update. Test the marker as the highest logit. Record the [source’s pre-update losses](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/transformers.py#L497-L510) separately from the benchmark’s post-update accuracy. Seed initialization, shuffling and LLM sampling independently.

**Calibration scope.** The [paper, §3](https://arxiv.org/pdf/2301.05217#page=3) uses 40,000 updates. The [code default](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/transformers.py#L27-L54) is 50,000. Use the paper horizon to size the pilot. Correctness checks and short timing samples provide no competitive baseline result.

**Pilot clock calibration.** After publishing the implementation and tests, estimate the training seconds for 40,000 reference updates from three short, fixed-length development samples. Run the normal checks with timing paused. The proposed training limit is twice the estimate, rounded up to whole seconds. Preregister the sample length, aggregation and fallback before measuring. Lock the resulting limit across agents and controls on this hardware.

# 4. Verify the training timer and reward

**Measure only the scored transformer’s training.** The evaluator owns the timer. Accumulate time over blocks of training steps from batch preparation through the last optimizer and scheduler operation. Include training passes, gradient calculations, auxiliary work needed for updates and any CPU or device waits within those steps.

**Pause outside training.** Exclude data setup, initialization, compilation, discarded warmup, all evaluation work, logging, checkpoint I/O and harness activity. Pause for Qwen inference, edits, tool overhead and mechanical state transfers. Preserve the accumulated time across every pause. Exclude development runs and policy updates.

**Measure wall time consistently.** [Synchronize the GPU](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#using-cpu-timers) before reading [a monotonic clock](https://docs.python.org/3/library/time.html#time.perf_counter_ns) at both ends of each training block. Sum the differences in nanoseconds. Close a block before preparing validation or handing control to the agent. Wait for excluded work to finish before starting the next block.

**Keep training inside the timer.** The agent cannot move learning into setup, evaluation, migration or a tool call. Count the training work regardless of who launches it. Keep model and optimizer state fixed during checks. Isolate compilation and warmup on disposable state and restore the intended starting state and random generators. Flag any trace that cannot separate training from other work for review before scoring.

**Evaluation.** Check at initialization and then after the first completed update at each cumulative example boundary. A proposed interval of 25 passes over 3,830 examples is 95,750 examples. Adapt [MLPerf’s convention](https://github.com/mlcommons/training_policies/blob/master/training_rules.adoc#L437-L475). Log batch overshoot and extra passes, forbid skipped boundaries and never count the same completed update twice.

**Snapshot and timing.** Evaluate both full splits in evaluation mode on the same immutable weights. Exclude evaluation-only weight swaps, prediction and scoring. When the check qualifies, use the training time already accumulated at that snapshot. Never backdate a crossing to an unobserved update.

**Schedule check.** Compare the proposed cadence with a finer schedule on matched development seeds. Record missed gaps and changes in rankings, then freeze the schedule. An extra check consumes study time even though it adds no training seconds.

**Reward.** Set a common limit *B* in transformer training seconds. Let *T* be cumulative training seconds at the qualifying evaluation. A valid hit with `T < B` earns `1 − T/B`. No qualifying hit before the limit earns zero. A check that starts below the limit can finish later in real time. Validation time cannot turn a qualifying result into a timeout.

**Keep resource limits separate.** Apply the agreed tool and trial limits and track total duration for the weekly budget. Record incomplete or invalid submissions separately from exhausting the training allowance. Retry infrastructure failures under matched conditions. If the week ends mid-run, checkpoint the incomplete experiment.

**Check initialization.** A valid unrestricted solution that already meets the generalization target at initialization has zero training seconds and earns the maximum score. Flag and report it separately as a shortcut. Require the earlier memorization check for the grokking objective. Preserve the rules on task knowledge for the other experiments.

**Illustrative cases.** Every time in the example below is cumulative transformer training time. With a limit of 100 training seconds, a first hit at 45 training seconds earns 0.55 even if the agent and validation add another 65 seconds. Switch the learning curve to compare all three criteria.

[Explore the three scoring rules](../docs/scoring.html)

**Acceptance tests.** On 8,939 validation pairs, 8,849 correct must fail and 8,850 must pass. For the grokking condition, test the boundary counts of 3,792 training answers and 893 validation answers correct at the same earlier check. Check a direct learner, a temporary spike, missing evaluations, a timeout and a streak interrupted by a dip. Reconstruct each reward from the saved trace.

**Boundary tests.** Reject a grokking claim built from training and validation scores obtained on different weights. Test a valid snapshot just under the training limit followed by a slow validation, an update reaching the exact limit, a batch crossing a boundary and a duplicate evaluation. Check that a direct 99% hit cannot later be reclassified as delayed grokking. Compare raw predictions before any explanatory analysis.

**Delay tests.** Replay a fixed trace with 15 and 30 seconds of training, 60 seconds of live inference and 5 seconds of validation. Expect 45 training seconds, 110 total seconds and reward 0.55 for a 100-second training limit. Adding 10 seconds to either pause must leave the reward unchanged. Adding 10 seconds inside training must reduce it to 0.45. Verify the same arithmetic after a checkpoint reload.

# 5. Exercise one agent episode

**Start.** Give the agent the task, editable code, permitted operations, current limits and a clean working copy. In every general-purpose experiment, the edits must be usable without knowing the modulus or implementing arithmetic identities. Permit new optimizers, losses, architectures and training procedures. Keep input pairs, labels and the allowed data budget fixed.

**Act.** Provide tools to inspect files, submit patches, run a development trial, read logs and commit one final method. A proposed pilot allows two development trials and one scored submission per episode. Allow repairs within the same cap. Charge failed attempts to the search budget. Provide development curves and errors as observations only.

**Score.** A development checker can test the interface with training examples and return errors without revealing hidden outcomes. Save a hash of the single final submission before running it on a fresh split and initialization. Exclude prior weights, answers and state. During training return one terminal speed reward. During final evaluation seal outcomes until all paired submissions are locked. Never select the best hidden result.

**Check.** Replay a complete transcript. Confirm that a development result cannot become a final score, held-out labels remain private, and code changes and rejected attempts have traceable histories. For each proposal, record its parent, code, seed identifiers, resource use and outcome.

**Record the actual context.** Store the harness name, release, interface mode, experiment ID, policy version, final system prompt, tool schemas, model input, sampled output, tool responses, stop reason and timestamps. [Pi can add context](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/src/core/system-prompt.ts#L169-L205) even with a custom preamble. Use a neutral path and keep seeds and experiment IDs out of model-visible metadata.

## What the agent remembers

**Independent episodes.** Start each training and primary evaluation episode from the reference code. The agent can use all of its current edits, errors and curves. Reset the files, conversation, tool state and toy weights between episodes. Preserve policy updates and optimizer state during training. Keep the experiment archive outside the agent’s context.

**Separate agents.** Key every checkpoint and journal by harness, interface, experiment ID and seed. Reject accidental cross-loading on resume. During paired evaluation only, load a read-only copy of each locked adapter under either harness within its assigned interface. Exclude optimizer state and training histories.

**Check.** Leave a distinct marker in one episode’s notes and edits. The next episode must start with the original code and show no marker in its prompt, files or tool results. The research log must retain both episodes. Verify the same behavior on resume.

# 6. Train on one laptop GPU

**First 12 hours.** Test [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) with [BF16 LoRA](https://unsloth.ai/docs/models/qwen3.5/fine-tune). Load the language model and tokenizer explicitly for text and tool calls. Verify that the [Transformers text model](https://huggingface.co/docs/transformers/model_doc/qwen3_5#transformers.Qwen3_5ForCausalLM) loads the intended weights. Check for missing or randomly initialized layers. Measure peak memory through a complete coding episode, backward pass, update and checkpoint reload.

**Memory fallback.** Process one trajectory at a time and trim unnecessary context while keeping the task, code and relevant tool output intact. If a complete episode and update still cannot fit, repeat the pilot with [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B). Select the checkpoint from development trials only. Use the same model revision, tokenizer, precision and decoding settings for all formal comparisons.

**Group update.** For the pilot, generate four independent attempts at the same scenario in sequence with identical starting weights and separate workspaces. Use a fresh sampling seed for each attempt. Accumulate gradients one attempt at a time, then take one group relative policy optimization (GRPO) step. The [Pi training review](pi-evidence.md) explains which parts of this proposal have been tested elsewhere.

**One model, two clients.** For Pi, expose a [local model endpoint](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/docs/models.md#L37-L65) on the Python worker that owns the current Qwen3.5 adapter. The custom harness uses the same sampler. Test streamed tool calls and verify the adapter identity. Reject fallback to another model or external provider.

**One agent loop per episode.** Use the [synchronous TRL rollout interface](https://github.com/huggingface/trl/blob/v1.21.0/trl/trainer/grpo_trainer.py#L2410-L2478) with TRL’s own tool loop disabled. Pi runs the first two columns and the custom Python loop runs the other two. Preserve the actual prompt and completion token IDs, sampling log probabilities and policy version for each call. Set `env_mask` to 1 only for tokens the model sampled, including tool requests.

**Verify capture.** Use the [OpenEnv Harbor training contract](https://github.com/openenv/OpenEnv/blob/0f22964c927294861c427e52af32ce813489762c/docs/source/guides/harbor-provider-qualification.md#L5-L23) as a reference. Reject missing IDs, missing action probabilities, stale policy versions and incomplete records before updating. Log capture failures as infrastructure faults and repeat the affected group under the same conditions. Preserve genuine agent failures with their zero rewards.

**One outcome per episode.** [Polar](https://arxiv.org/pdf/2605.24220v1#page=10) reports reward hacking when one outcome was credited to independent requests. Keep one reward and one advantage per episode. Join turns only if every prior token matches. For a history rewrite, retain each call’s true input, mask all historical actions in its context and count each newly sampled token once, as in [tokin](https://github.com/open-rollout/tokin/blob/5b51ed431ac8fd9332de88b98ce60300a94d4090/examples/pi_mimo_rl/generate.py#L153-L200).

**Equal weight per attempt.** Use [TRL’s GRPO loss](https://github.com/huggingface/trl/blob/v1.21.0/trl/trainer/grpo_trainer.py#L3215-L3226) with one row per complete episode when possible. For several rows, sum masked action losses over the episode and divide by its [total number of sampled action tokens](https://github.com/THUDM/slime/blob/v0.3.0/slime/ray/rollout.py#L709-L719). Then average the four episode losses. Preserve that denominator across [gradient accumulation](https://github.com/THUDM/slime/blob/v0.3.0/slime/backends/megatron_utils/cp_utils.py#L65-L89).

**Replay test.** Before allowing a policy update, replay the recorded calls under the original weights and decoding settings. Compare log probabilities on sampled tokens. [TRL can reuse the current model’s probabilities](https://github.com/huggingface/trl/blob/v1.21.0/trl/trainer/grpo_trainer.py#L3065-L3076) for a single update, so passing the logged probabilities to the trainer alone cannot verify agreement with the sampler.

**Test the gradient.** Partition the same recorded actions into different records. Require the same four rewards, advantages, action counts, loss and adapter gradients within preset numerical tolerances. Include a history rewrite and a shared prefix. Resolve any discrepancy on development episodes before proceeding.

**All four succeed at different speeds.** With a 100-second training limit, test successful runs lasting 30, 40, 50 and 60 training seconds. Their rewards must be 0.70, 0.60, 0.50 and 0.40, with [mean-centered advantages](https://github.com/huggingface/trl/blob/v1.21.0/trl/trainer/grpo_trainer.py#L2822-L2857) of +0.15, +0.05, −0.05 and −0.15. A [filter based on correctness alone](https://github.com/XDE10/coding-harness-rl/blob/ab06a4a5dbd38b35a94bae386cf8f29a8eb0d22c/oca/train.py#L246-L275) would discard this group. Keep it.

**Verify that learning reaches Pi.** Check that a real group with distinct actions and unequal rewards produces finite nonzero gradients and changes only the intended adapter parameters. On a fixed input, compare the token probabilities served to Pi with those computed directly from the updated weights. Confirm that the adapter revision and probabilities agree after reloading the checkpoint. [OpenEnv’s optimizer test](https://github.com/openenv/OpenEnv/blob/0f22964c927294861c427e52af32ce813489762c/docs/source/guides/harbor-provider-qualification.md#L91-L93) stops short of testing weight synchronization. [MLExpert, Tables 3–4](https://arxiv.org/pdf/2610.22344v1) motivate checking the effect of episode-level credit on held-out outcomes.

**Tool messages.** Start with thinking disabled and the [TRL Qwen3.5 training template](https://huggingface.co/docs/trl/chat_templates) for that mode. Verify the tokenizer, tool-call parser and training template agree through an edit, tool result and follow-up. Check that Python indentation and quoted strings survive [the tool format](https://github.com/huggingface/trl/blob/v1.21.0/trl/chat_templates/qwen3_5_nothink_training.jinja#L123-L144). Test that [the empty thinking block injected by the template](https://github.com/Piucente/pi-slime-shopsimulator/blob/3eb68d83e825be1f9212679ba505875b4e26bad4/slime/slime/utils/mask_utils.py#L162-L203), injected headers and tool responses contribute no direct loss. They still provide context for later decisions. Preserve sampled action tokens even when the parser rewrites their text.

**GPU scheduling.** Use a single local model worker. Release temporary generation buffers before the toy run. Serialize transformer training, evaluation, Qwen inference and policy updates. Record time and peak memory by phase. [XDE10’s one-GPU study](https://github.com/XDE10/coding-harness-rl/blob/ab06a4a5dbd38b35a94bae386cf8f29a8eb0d22c/docs/REPRODUCIBILITY.md#L38-L40) demonstrates why measuring the training phase alone can miss the largest allocation.

**Signal.** Subtract the group mean score without dividing by the within-group standard deviation. Use identical patches on repeated development seeds to estimate timing noise. Keep small reward differences small. Avoid auxiliary reward terms. When all scores tie, record the group and skip both the optimizer and scheduler steps. Check that the adapter and optimizer state stay unchanged after a tied group immediately following a nonzero update. [PyTorch](https://docs.pytorch.org/docs/main/generated/torch.optim.Optimizer.zero_grad.html) documents why a zero gradient can still trigger an update.

**Feasibility decision.** Record valid edits, successful runs, failure types, tied groups, measured GPU memory, tokens, time per group and time per evaluation. If rewards all tie, test the clock, context, parsing and run limits. Keep the objective unchanged. Report a lack of learning signal if the registered recovery options fail.

Set the main training budget, evaluation reserve and paired trial count from development data before inspecting final outcomes. Use the original first-run controls within the initial budget where feasible. Preserve every pilot and amendment. A pilot cannot establish effectiveness.

**Cost estimate.** At the proposed caps, one four-attempt group can consume eight development runs and four scored runs. Use full elapsed seconds per group, including generation, tooling, validation and the policy update, for budget forecasts. Estimate affordable groups as the remaining real time in seconds after evaluation reserves divided by conservative seconds per group, rounded down. Limit attempts as well as updates, so tied groups cannot run forever.

# 7. Distinguish learning from search

**Primary comparison.** Freeze the trained adapter. Compare it with the unchanged starting LLM in the same harness and interface using equal tool access, fresh paired episodes, the same search and token limits, and randomized execution order. Each pair gets the same hidden scoring scenario. Balance GPU warmup and record power mode and temperature. Keep final scenarios separate from [tuning seeds](https://proceedings.mlr.press/v202/eimer23a/eimer23a.pdf#page=9).

**Primary estimate.** Assign the training-time limit to every unsuccessful or invalid attempt for the capped comparison. Record measured training seconds and total elapsed time separately. For each pair, subtract the trained agent’s capped transformer training seconds from the frozen agent’s. Average the differences. Report a [paired 95% bootstrap interval](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) by resampling whole independent pairs with shared indices.

**Diagnostics.** Report all attempted episodes, submissions, valid runs, hits, timeouts and failures. Plot the fraction of all attempts that have succeeded against cumulative transformer training seconds. Check that mean reward equals one minus mean capped training seconds divided by the common training limit. Show agent time, evaluation time, search costs and total elapsed time separately.

**Interpretation.** A 95% interval wholly above zero supports a benefit for this checkpoint. An interval wholly below zero supports harm. An interval including zero is inconclusive. If all differences are identical and the interval is undefined, show the raw pairs and flag the lack of information. Repeated timings of one patch cannot establish robustness to policy training seeds.

## Compare harnesses separately for native and matched interfaces

**Proposed evaluation.** Reserve fresh paired scenarios for each comparison. In the native study, compare Pi 1–13 with custom 27–39. In the matched study, compare Pi 14–26 with custom 40–52. Never initialize one study from the other.

**After the two relevant agents are frozen,** evaluate the base model and each trained checkpoint under both harnesses using the assigned interface. This gives six evaluations per scenario in each study. Use no training, research journals or shared agent histories during these trials. Preserve the primary results.

**Estimate effects separately.** Within each interface, hold weights fixed to compare harnesses and hold the harness fixed to compare policies. Report capped transformer training seconds saved and the difference in training gains with uncertainty over whole paired scenarios. Keep the two analyses separate and mark comparisons between them as secondary.

**Interpret differences.** A native advantage that disappears with matched prompts and tools suggests a role for the interface. It cannot identify either the prompt or the tools individually. A remaining difference could reflect dispatch, scheduling, context management or other loop behavior. Check the traces before attributing a cause.

**Order and costs.** Counterbalance evaluation order on the single GPU. Time a fixed reference patch before and after each block to detect drift. Record actual token counts by role, retries, tool time and failures, as motivated by [HarnessTax](https://arxiv.org/pdf/2612.05657#page=55). Pi runs before the custom harness and native runs before matched. Date and software changes can still affect these contrasts. Report those limits and any incomplete pairs.

## Secondary evaluation with a research journal

After the independent comparison, run four conditions on a separate set of fresh matched scenarios. Test the original LLM and the trained LLM, each with and without journal access. Freeze both models and use the same tool, token and trial limits. Randomize run order within each scenario.

Build one read-only journal from the same experiment’s earlier development edits, results and failures. Freeze its contents before evaluation. Allow the same lookup tools in both journal conditions. Do not include hidden seeds, held-out labels or final evaluation results. Each new episode still starts with the reference code.

**Measure.** For each model, subtract capped training seconds with the journal from capped training seconds without it. Positive values mean access saved transformer training time. Report the two savings and their difference with uncertainty across matched scenarios. Keep this analysis separate from the primary test. [AIDE](https://github.com/WecoAI/aideml/blob/main/aide/agent.py#L150-L179) illustrates journal reuse. [TTT-Discover](https://arxiv.org/pdf/2601.16175#page=16) compares reuse and policy training separately.

**Check.** Confirm identical journal contents for the two models, no access in the other two conditions and no changes after evaluation. Replay the best development method on its own to measure how much a simple fixed choice can achieve.

## Controls and ablations

**Order.** Complete one seed of the main agent and its initial evaluation first. Publish and review it. Then run the shortest controls that fit within an hour in total, followed by the remaining controls in estimated cost order. Freeze all recipes and tuning allowances before hidden comparisons. Mark unfinished controls as pending.

**Core controls.** Use frozen Qwen3.5, the original transformer, tuned AdamW, matched random tuning, the strongest fixed development patch, Muon, the [earlier AngularMuown combination](https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer/blob/365b5f351e923b0f2ba9c5b3ccfad575908a4a8b/README.md) and [feed-forward input normalization](https://arxiv.org/pdf/2602.06702#page=3). Match hardware, data and timing. Report differences in search space, tuning effort and prior selection.

**Additional comparisons.** Test [Omnigrok’s global norm constraint](https://arxiv.org/pdf/2210.01117#page=8) and the [Grokfast gradient filter](https://github.com/ironjr/grokfast/blob/93b2248e351d4bb9e4dda8ac32a6999b8970404b/grokfast.py#L36-L50). Use the [source review](literature-review.md) to separate the original algorithms from their adaptations. Reserve less comparable methods for follow-up after the primary analysis.

**Ablations.** Compare first and final proposals. Remove trial feedback to test whether the agent adapts. Remove each important change in successful methods. Check accuracy at initialization, with learning disabled and with targets shuffled. Inspect the computation combining both operands. Report reversed-pair overlap and performance on pairs whose reverse was also unseen. Claims of transfer beyond this task require separate tests.

**Separate execution from learning.** Replay a fixed patch. Keep the original learning rule while changing only the implementation, then reverse the comparison where possible. Measure update costs, updates to target, cumulative training seconds and full elapsed seconds separately. For the prior optimizer combination, vary the optimizer and the loss independently. Audit stability in separate continuations without changing the original reward.

# 8. Publish evidence and resume safely

Keep raw results in `results/`, full timestamped prompts, tool calls and outputs in `logs/`, and methods, decisions, reviews, progress and experiments in `reports/`. Guard credentials and hidden evaluation information. [Checkpoint](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) the adapter, optimizer, scheduler, random states, current group, accumulated training time at the saved update and completed trial ledger. Resume at a consistent boundary without counting downtime or crediting a trial twice.

**Progress reports.** Report completed, pending and interrupted experiments out of 13 per column, 26 per harness and 52 overall. Report how many of the 13 native and 13 matched harness pairs have both sides evaluated. Track GPU hours spent and remaining across all training, controls and audits within the shared week. Do not rank incomplete pairs.

Provide a live local dashboard for actions, edits, learning curves, reward, training seconds, total elapsed time, run costs and GPU memory. Publish a static GitHub Pages explorer with reproducible comparisons, failures, example code and curves. Generate tables, plots, diagrams, the paper, README and model cards from the saved evidence with one command.

Prepare `reports/paper.pdf` and `reports/summary.md`, the experiment index and learning notes, the progress report, architecture and result figures, the poster, a social summary and screenshots. Use Libor “Burny” Burian, Hypercurious Lab, the supplied contact details and the release date in the paper. Keep the requested AI statement at the end of the paper.

**Release check.** After each training and evaluation milestone, update GitHub and the project’s Hugging Face collection as applicable. Independently review the claims, test checkpoint recovery and verify regenerated outputs and links. Keep positive, negative and incomplete results visible. Follow the [NeurIPS reporting checklist](https://neurips.cc/public/guides/PaperChecklist).

# 9. Extend only after the first agent is complete

Finish each agent’s controls and evaluation before training the next. Run Pi native 1–13, Pi matched 14–26, custom native 27–39 and custom matched 40–52. Start each from the common base with a fresh adapter. Repeat the local integration check at the start of each column.

**Live edits.** Experiments 7–12, 20–25, 33–38 and 46–51 pause the training timer during agent interventions. Resume with the preserved training state and accumulated time. Compare with replay of a fixed schedule. For unrestricted solutions, audit whether the answer was supplied.

**Later follow-ups.** Evaluate 1 against 13, 14 against 26, 27 against 39 and 40 against 52 under both the first-crossing and three-check criteria. Keep each comparison within its original harness and interface.

At the weekly limit, checkpoint unfinished work and report what finished, what remains, measured costs and a revised estimate. Preserve the local-only constraint. The order and evidence requirements take precedence over a target number of completed agents.
