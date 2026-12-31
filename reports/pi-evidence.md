# How teams train agents inside Pi

**Teams train the model behind Pi.** Pi runs the tools the model requests and returns the results. A service records the tokens the model sampled so a trainer can update its weights from the outcome. [Polar, §§3–4](https://arxiv.org/pdf/2605.24220v1#page=6) and [Hugging Face’s harness adapters](https://huggingface.co/blog/harness-hub/harness-adapters) both use this pattern.

**Closest matches.** ShopSimulator used our proposed Qwen3.5-2B and four attempts per task. XDE10 used one GPU to alternate between coding in Pi and updating Qwen3.5 adapters. The review found no verified run that combines Pi, a speed reward for training a modular-addition transformer and an 8 GB GPU.

# What the experiments found

The table summarizes results reported by each team. Success on one attempt is called *pass@1*. The tasks, budgets and models differ, so the numbers cannot rank the training methods.

| Study | How the team trained in Pi | Reported result and limitation |
| --- | --- | --- |
| [ShopSimulator](https://huggingface.co/mrzhao13/qwen3.5-2b-shopsimulator-grpo-rl500-1ep/blob/main/README.md#L31-L67) | Qwen3.5-2B learned from demonstrations first. Slime then compared four sessions for each of 500 shopping tasks. | Strict success on 200 tasks was 0% initially, 10.5% after supervised fine-tuning and 31.0% after RL. One 84 GB GPU. |
| [Polar, Table 1](https://arxiv.org/pdf/2605.24220v1#page=10) | Qwen3.5-4B used asynchronous group relative policy optimization (GRPO) on SWE-Gym. | Pi success on SWE-bench Verified rose from 34.2% to 40.4%. Each policy was evaluated in its own training harness. |
| [XDE10 V5](https://huggingface.co/XDE10/Qwen3.5-9B-Harness-Adapters-v5) | Qwen3.5-9B used low-rank adapters (LoRA), repository tests and four attempts per task. | On the same Pi holdout, the base scored 36.92% and two Pi runs scored 47.31% and 56.15%. [GPU memory was 80–96 GB](https://github.com/XDE10/coding-harness-rl/blob/ab06a4a5dbd38b35a94bae386cf8f29a8eb0d22c/README.md#L85-L87). |
| [Hugging Face LFM3-1.7B](https://huggingface.co/harness-hub/LFM3-1.7B-pi/blob/38c0d399de8f787aac77316586b3b2a1370e899a/README.md) | Eight Pi sessions per task. Asynchronous GRPO trained rank-32 LoRA adapters on two H200s. | Success rose from 70.0% to 80.7% on 150 data tasks. On 40 repository tasks it went from 15.0% to 12.5%, with high uncertainty. |
| [Skill2Env, Table 1](https://arxiv.org/pdf/2612.31936v1#page=10) | Qwen3.8-27B learned from programmatic outcomes without a supervised warm start. | Terminal-Bench 2.1 rose from 49.4% to 54.1% with DPPO and 58.4% with FlashREINFORCE. Batch sizes, sample counts and objectives differed. |
| [tokin, Tables 1–2](https://yuanhe.wiki/posts/technical/tokin/) | Pi, Harbor and Slime trained Qwen3.5-35B-A3B with REINFORCE on 48 H200s. | Held-out MiMo success rose from 23.8% to 38.2%. The [0.8B example](https://github.com/open-rollout/tokin/blob/5b51ed431ac8fd9332de88b98ce60300a94d4090/README.md#L29-L60) demonstrates collecting sessions. |

## The closest model and coding setups

**ShopSimulator used real Pi with custom tools.** Its [launcher](https://github.com/Piucente/pi-slime-shopsimulator/blob/3eb68d83e825be1f9212679ba505875b4e26bad4/slime/examples/ShopSimulator/pi_harness.py#L248-L265) replaces built-in tools with a shopping extension. The [training code](https://github.com/Piucente/pi-slime-shopsimulator/blob/3eb68d83e825be1f9212679ba505875b4e26bad4/slime/examples/ShopSimulator/generate.py#L80-L136) groups fragments by candidate, checks that their rewards agree and computes one relative score per candidate. This is a useful model for the matched interface. Experiment 1 keeps Pi’s own editing tools.

**Four attempts gave a signal in 352 of 500 task groups.** The [RL card](https://huggingface.co/mrzhao13/qwen3.5-2b-shopsimulator-grpo-rl500-1ep/blob/main/README.md#L31-L67) reports 2,000 candidates and 100 optimizer steps. The [source report](https://github.com/Piucente/pi-slime-shopsimulator/blob/3eb68d83e825be1f9212679ba505875b4e26bad4/README.md#L3-L30) describes an earlier run with 412 retained teacher demonstrations. We cannot infer how well the original Qwen3.5-2B would learn with RL alone with this reward.

**The same public models produced different numbers elsewhere.** A [second project](https://github.com/Throne0826/shop-agent-rl/blob/588ab38acf9ab89018b61faaf7b0db978117e0d1/README.md#L182-L186) names the same [supervised](https://huggingface.co/mrzhao13/qwen3.5-2b-shopsimulator-sft-512-1ep) and [RL](https://huggingface.co/mrzhao13/qwen3.5-2b-shopsimulator-grpo-rl500-1ep) models. Its [evaluation on the named 200-task split](https://github.com/Throne0826/shop-agent-rl/blob/588ab38acf9ab89018b61faaf7b0db978117e0d1/docs/RESULTS_REPORT.md#L64-L74) reports 18.5% and 43.5%. Treat this as a separate evaluation of existing weights. The reports do not isolate the cause of the discrepancy.

**XDE10 is the closest scheduling precedent.** The [Pi adapter](https://github.com/XDE10/coding-harness-rl/blob/ab06a4a5dbd38b35a94bae386cf8f29a8eb0d22c/oca/harnesses/pi.py#L61-L72) uses a local model and Pi’s command-line interface. The [configuration](https://github.com/XDE10/coding-harness-rl/blob/ab06a4a5dbd38b35a94bae386cf8f29a8eb0d22c/protocol/oca-v5.json#L83-L103) sets four sessions, rank 32 and outcome credit. Its [trainer](https://github.com/XDE10/coding-harness-rl/blob/ab06a4a5dbd38b35a94bae386cf8f29a8eb0d22c/oca/train.py#L1346-L1484) pauses the inference engine for updates and reloads the learned adapter. [Measured memory](https://github.com/XDE10/coding-harness-rl/blob/ab06a4a5dbd38b35a94bae386cf8f29a8eb0d22c/docs/REPRODUCIBILITY.md#L38-L40) varied sharply by phase.

**Keep the seeds and graders visible.** The [65 held-out problems](https://github.com/XDE10/coding-harness-rl/blob/ab06a4a5dbd38b35a94bae386cf8f29a8eb0d22c/docs/RESULTS.md#L5-L13) were reused across harnesses with repeated sampling. [Initialization, task order and sampling changed together](https://github.com/XDE10/coding-harness-rl/blob/ab06a4a5dbd38b35a94bae386cf8f29a8eb0d22c/docs/REPRODUCIBILITY.md#L3-L12). The [historical grading rules also changed](https://github.com/XDE10/coding-harness-rl/blob/ab06a4a5dbd38b35a94bae386cf8f29a8eb0d22c/docs/REPRODUCIBILITY.md#L31-L40). Lock both the evaluator and the randomization scheme before comparison.

## What the larger studies establish

**Polar trained through the actual coding harness.** Its [appendix](https://arxiv.org/pdf/2605.24220v1#page=15) specifies 293 tasks, one epoch, four prompts per batch and 16 sessions per prompt. The [Pi adapter](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server/blob/283facdc1b25ff243967e96a357cb001eb7d4359/src/polar/agent/presets/pi.py#L38-L100) routes model traffic through a gateway. The [example installer](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server/blob/283facdc1b25ff243967e96a357cb001eb7d4359/examples/swegym_slime_grpo/prepare_apptainer_images.py#L32-L38) uses a floating package version. Record the exact Pi version for our study.

**Hugging Face trained separate adapters.** Its [LFM recipe](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/250a998770224c6ed0010f33bb255f237f8bedc0/recipes/harness-adapters/LFM3-1.7B/recipe.yaml) and [job command](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/250a998770224c6ed0010f33bb255f237f8bedc0/recipes/harness-adapters/LFM3-1.7B/train_hf_jobs.sh#L46-L56) add a tool efficiency bonus to the verifier. The [card](https://huggingface.co/harness-hub/LFM3-1.7B-pi/blob/38c0d399de8f787aac77316586b3b2a1370e899a/README.md) reports a 10.7 ± 6.7 percentage point change on the data tasks and −2.5 ± 11.1 on repository tasks, with 95% intervals. The [recipe metadata](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/250a998770224c6ed0010f33bb255f237f8bedc0/recipes/harness-adapters/LFM3-1.7B/recipe.yaml) marks the released scripts unverified. The article, card and dashboard describe the same run.

**Logging separates waiting from learning.** Across the 400 step records of the [LFM3-1.7B Pi job](https://harness-hub-harness-adapters-rl.hf.space/api/state) identified by `LFM3-1.7B-pi-6aedb4820e0338d1bb8107eb-7823d426`, mean time waiting for sessions was about 119.5 seconds per update. The forward and backward passes averaged about 12.2 seconds. Those timings describe that job only. Use total elapsed time to budget the week and keep it separate from the toy training clock.

**Hugging Face’s larger Qwen study.** [Harness adapters at scale](https://huggingface.co/blog/harness-adapters-at-scale) trained a separate Qwen3.8-27B adapter inside Pi 1.5.2, OpenCode and Hermes Agent. A proxy captured each model response while the real harness ran. The [Pi training settings](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted/blob/e2cfb6e6300c344aa9d5dca5201fd0a90ec114d7/README.md#L381-L391) specify eight attempts per task, rank-32 LoRA, thinking off, TRL’s asynchronous GRPO trainer and two B200 GPUs. The verifier rewarded task success and added a tool efficiency bonus with weight 0.1.

**What transferred.** The [cross-harness evaluations](https://huggingface.co/blog/harness-adapters-at-scale#does-the-efficiency-and-performance-ability-transfer-across-harnesses) report that the Pi adapter also helped under OpenCode and Hermes on Terminal-Bench. Results were less clear when both the task and agent loop changed on AutomationBench. This supports evaluating each frozen checkpoint under both harnesses. The native configurations differ in how they handle long conversations.

**What the token figures measure.** The [Pi card](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted/blob/e2cfb6e6300c344aa9d5dca5201fd0a90ec114d7/README.md#L113-L126) specifies that the reported drop from 2,900 to 1,500 generated tokens compares medians over 32 Terminal-Bench tasks both models solved. The [article’s opening](https://huggingface.co/blog/harness-adapters-at-scale) describes these as averages. Use the card’s more precise definition. The experiment did not measure how fast a separate transformer learned.

**Skill2Env tested two sources of feedback.** With the same DPPO recipe, adding a rubric judge to programmatic scores yielded 50.1% on Terminal-Bench versus 54.1% for programmatic outcomes alone. The rubric helped a separate judge prefer the resulting behavior more often over the base model. The programmatic reward allowed partial credit. [Tables 1–2](https://arxiv.org/pdf/2612.31936v1#page=10) do not establish which reward would work best for speed.

**Supervised initialization is an empirical choice.** [Skill2Env, Table 3](https://arxiv.org/pdf/2612.31936v1#page=11) reports that imitating a different model’s demonstrations lowered Qwen3.5-4B’s Terminal-Bench score from 18.7% to 3.4%. The authors did not run the full RL comparison from that checkpoint. Keep the primary experiment on the original Qwen3.5 to isolate what the speed reward teaches.

**Check what was released.** [Skill2Env, §3.3 and footnote 1](https://arxiv.org/pdf/2612.31936v1#page=6) describes 7,971 tasks and a change of generator for the release. The [public repository](https://github.com/NVlabs/Skill2Env/blob/8cef4aeeb1e859a9ea9b8963e13af981672724fe/README.md#L12-L16) lists 7,496 tasks. The package can illustrate how to validate an evaluator, but it does not reconstruct the original training set.

# What to reuse in Experiment 1

**1. Run Pi itself.** Use a fresh [Pi SDK session](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/docs/sdk.md#L24-L56) connected to the single local Qwen worker. The [OpenEnv Harbor tutorial](https://huggingface.co/docs/openenv/main/en/tutorials/harbor-harness) is the standard integration reference. Its Pi adapter uses `harness="pi"`. The [standalone Pi environment was removed](https://github.com/openenv/OpenEnv/commit/08ba421e79565fd9dd8981eb516ca8ea621e7d18).

**2. Capture every action at the model.** Keep the actual input IDs, generated IDs, log probability of each sampled token, policy revision, stop reason and tool messages. [OpenEnv’s capture contract](https://github.com/openenv/OpenEnv/blob/0f22964c927294861c427e52af32ce813489762c/docs/source/guides/harbor-provider-qualification.md#L5-L23) rejects missing training data. A text transcript cannot recover the exact sampled actions.

**3. Reuse an exact prefix only once.** The [tokin example](https://github.com/open-rollout/tokin/blob/5b51ed431ac8fd9332de88b98ce60300a94d4090/examples/pi_mimo_rl/generate.py#L153-L200) follows branches without training twice on shared actions. If the prompt changes, replay each call in its actual context. Verify that the loss covers only new sampled tokens and excludes the [Qwen3.5 empty thinking block](https://github.com/Piucente/pi-slime-shopsimulator/blob/3eb68d83e825be1f9212679ba505875b4e26bad4/slime/slime/utils/mask_utils.py#L162-L203), injected delimiters and tool observations explicitly.

**4. Score one complete attempt.** [Polar, page 10](https://arxiv.org/pdf/2605.24220v1#page=10) reports reward hacking when the terminal score was broadcast to independently weighted requests. Use [Slime’s count across the session](https://github.com/THUDM/slime/blob/v0.3.0/slime/ray/rollout.py#L709-L719) and [loss reduction](https://github.com/THUDM/slime/blob/v0.3.0/slime/backends/megatron_utils/cp_utils.py#L65-L89) as references. Average the losses over the unique action tokens in each attempt, then average the four attempts equally.

**5. Preserve speed differences.** [XDE10](https://github.com/XDE10/coding-harness-rl/blob/ab06a4a5dbd38b35a94bae386cf8f29a8eb0d22c/oca/train.py#L246-L275) can discard a group if every answer has the same correctness. This would throw away the main signal when all four transformers succeed at different times. Compare the four actual rewards, skip ties and avoid scaling tiny differences up to unit variance.

**6. Check one policy update all the way through.** The [OpenEnv qualification report](https://github.com/openenv/OpenEnv/blob/0f22964c927294861c427e52af32ce813489762c/docs/source/guides/harbor-provider-qualification.md#L76-L93) records a Pi optimizer test using an artificial advantage of +1 without weight synchronization. Require a real group with varying rewards, a finite nonzero adapter update and proof the next Pi request uses that adapter. Reload the checkpoint and repeat the check.

## Worked example for the local pilot

In this illustrative test, all four transformers reach the target within a 100-second training limit. For each attempt, the reward is one minus training seconds divided by 100. Its *advantage* is that reward minus the group mean.

| Attempt | Training seconds | Reward | Advantage |
| --- | --- | --- | --- |
| A | 30 | 0.70 | +0.15 |
| B | 40 | 0.60 | +0.05 |
| C | 50 | 0.50 | −0.05 |
| D | 60 | 0.40 | −0.15 |

The mean reward is 0.55. A remains one of four attempts if it uses ten Pi calls. Splitting its stored actions into more rows must preserve the loss and gradient within a declared numerical tolerance. Adding a pause for Pi must leave the score unchanged.

**Local adaptation.** Try the [synchronous TRL custom rollout function](https://github.com/huggingface/trl/blob/v1.21.0/trl/trainer/grpo_trainer.py#L2410-L2478) with one intact record per session. Its [GRPO reduction](https://github.com/huggingface/trl/blob/v1.21.0/trl/trainer/grpo_trainer.py#L3215-L3226) averages rows. When a history rewrite forces several rows, preserve the episode denominator across those rows and test it against per-call replay before allowing an update. This single-worker route remains unverified.

# How results can mislead

**Counting only shared successes.** [Nanbeige4.3-3B in Pi](https://huggingface.co/harness-hub/Nanbeige4.3-3B-pi-adapted) reports 22% shorter mean elapsed time on the 34 Terminal-Bench tasks both policies solved, versus 2% across graded attempts. Its [recipe](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/250a998770224c6ed0010f33bb255f237f8bedc0/recipes/harness-adapters/Nanbeige4.3-3B/README.md#L26-L36) discloses a change in the public task list. Report all attempts with the agreed cap for failures, alongside success-conditioned timing.

**Changing the budget.** The [Inkling-2-Mini Pi evaluation](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted/blob/4e7750385d9ca0354f6dcdfb0cd58e1ffb30e68c/README.md#L86-L119) reports a gain of 12.7 ± 6.4 points with a one-hour limit and 3.0 ± 4.7 after giving timeouts up to four hours. Those are agent time budgets. Freeze our separate search and transformer training limits before testing.

**Selecting the checkpoint on test data.** The [Qwen3.8-27B Pi card](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted/blob/e2cfb6e6300c344aa9d5dca5201fd0a90ec114d7/README.md#L98-L108) separates 68 Terminal-Bench tasks held out from checkpoint selection. With thinking off, success rose from 39.7% to 55.9% on those tasks. The team used SWE-bench Pro and 18 Terminal-Bench tasks to select step 160. A check of the [evaluation archive](https://huggingface.co/buckets/harness-hub/harness-adapters-trajectories) recovered the broader paired count of 34 to 48 successes out of 86. Keep our final seeds out of checkpoint choice.

**Confusing development and test gains.** In [PiAlign](https://github.com/aCwawe12/PiAlign/blob/4fb9ebecafdcab3498b684b1d3180243a016eeaa/README.md#L37-L53), outcome RL after teacher-guided training improved development scores, while the two test sets moved in opposite directions and both intervals included zero. The authors disclose prior test exposure and a hardware change. Retain all trials and report the fraction of tied groups, including failures.

**Treating one small step as evidence of fit.** [AReno’s local Qwen3.5-4B experiment](https://github.com/inclusionAI/AReno/blob/f4dc4b73bf65c5bec14d2351e29d55e698e3a502/blog/ASystem_AReno_Pi_Harness_EN.md#L3-L60) ran on DGX Spark and showed selected examples. [A 4 GB laptop project](https://github.com/NarasimhaSaladi/pi-bugfix-grpo/blob/9f295142a7ced758d294fc458ff6bdedd048c7c4/README.md#L3-L63) describes a 3 GB training step for a different 1.7B model and explicitly says its main run has yet to happen. Neither establishes the memory needed for the planned Pi sessions.

# Scope of this review

Reviewed on 31 December 2026. The search covered papers, GitHub source and issues, Hugging Face model cards, training jobs, public evaluation records, library guides, Kaggle and community discussions. A study counted as Pi training only when the model acted through Pi to collect experience used for weight updates.

The full [Polar paper](https://arxiv.org/pdf/2605.24220v1) and [Skill2Env paper](https://arxiv.org/pdf/2612.31936v1), including appendices, underpin this review. The case studies are author reports checked against available code, configurations and selected logs. No local model was run and no published training was reproduced. The [implementation plan](implementation.md) describes the proposed tests.
