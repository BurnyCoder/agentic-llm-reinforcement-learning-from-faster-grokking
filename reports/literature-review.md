# Can a coding agent learn to accelerate grokking?

**Review dates** · Initial synthesis on 31 December 2026. Source checks refreshed on 1 January 2027, local time. Evidence here predates the study. For the ranking of candidate controls, see the [state-of-the-art review](state-of-the-art-review.md). The [methods review](standardized-methods-review.md) records fidelity checks.

**Can reinforcement learning make Qwen3.5 find faster ways to train a modular-addition transformer?** The closest work covers different parts of this question. It gives us methods worth retesting and clear ways to make an unfair comparison. The benefit of training this particular agent remains unknown.

## Search strategy

This is a targeted review with source tracing. We started from the exact combination of task, editable code, agent harness and reward. We widened the search to studies sharing individual components when a complete match was unavailable. We treated model cards, a paper and its companion repository as one line of evidence for the same checkpoint.

| Search terms and queries | Inclusion rule | Main evidence |
| --- | --- | --- |
| `progress measures grokking Nanda transformer hyperparameters github modular addition Neel 113 30%` | Mechanistic work with an identifiable algorithmic task, architecture and split | [Original paper](https://arxiv.org/pdf/2301.05217), [reference code](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/tree/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1) |
| `reinforcement learning machine learning agent training speed reward rate agent speedrun grokking Pi Qwen3.5` | Optimizing training by editing code, with an explicit target and resource budget | [Tian and Yang](https://muhang-tian.com/reward-rate/), [FantasticML](https://fantastic-ml.com/tasks/accelerating-grokking/), [A-Train](https://arxiv.org/pdf/2611.35680) |
| `"Pi coding agent" "grokking" modular addition transformer training reward agentic RL` and `"Pi coding agent" "GRPO"` | Pi generated the actions used for the policy update. Deployment-only reports were excluded from evidence for training | [Polar](https://arxiv.org/pdf/2605.24220v1), [Hugging Face](https://huggingface.co/blog/harness-adapters-at-scale), [ShopSimulator](https://huggingface.co/mrzhao13/qwen3.5-2b-shopsimulator-grpo-rl500-1ep) |
| `algorithmic efficiency wall clock time to train benchmark protocol validation cadence randomness hyperparameters AlgoPerf` | A measurable time-to-quality endpoint or an explicit evaluation policy | [MLCommons](https://mlcommons.org/benchmarks/algorithms/), [MLPerf](https://github.com/mlcommons/training_policies/blob/master/training_rules.adoc#L437-L475), [DAWNBench](https://arxiv.org/pdf/1806.01427) |
| `NeurIPS ML research checklist confidence intervals reproducibility` | Study design, seed variation, model selection or reporting guidance | [NeurIPS](https://neurips.cc/public/guides/PaperChecklist), [Henderson et al.](https://arxiv.org/pdf/1709.06560#page=5), [Agarwal et al.](https://papers.neurips.cc/paper_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf) |

Online searches included arXiv, conference papers, SciSpace, GitHub source and issues, Hugging Face model cards and training records, Kaggle, technical guides and community discussions. The implementation refresh revisited the primary papers, source code, model cards, benchmark rules and archived runs. We used discussions to find sources and documented discrepancies instead of inferring training details from titles.

## Learning a rule and memorizing a table

**Meaning of grokking.** [Power et al., §§3.1–3.2 and Appendix A](https://arxiv.org/pdf/2201.02177#page=3) studied generalization after fitting the training set and measured steps to a first 99% crossing. [Nanda et al., Appendix E.1](https://arxiv.org/pdf/2301.05217#page=31) distinguish this from learning directly. The project’s earlier 99% training and ≤10% validation requirement is our operational definition. The three-check experiments come later in each column.

On modular addition, the input contains two integers and a final marker. Each ordered pair has exactly one correct residue. Consequently, a fresh shuffle can test robustness to the choice of pairs, but all such shuffles use the same arithmetic rule. Even pairs in the opposite order can occur in the training split. Report both the main ordered-pair score and a diagnostic restricted to validation pairs whose reverse was also unseen.

[Nanda et al. at ICLR 2023](https://openreview.net/pdf/4a139897d29f8bd1c37ac9483d9e6ac2fa5ec8fb.pdf#page=1) identify a learned solution using periodic features. Their restricted and excluded losses (§§4–5) probe what the network has learned before accuracy improves. The study here measures the time a method takes to reach the accuracy target. Earlier formation of features and earlier behavioral generalization are distinct predictions.

**Interpretation.** Use raw predictions for all scores. [Nanda’s replication walkthrough](https://www.alignmentforum.org/posts/6Ghvdb2iwLAyGT6A3/paper-replication-walkthrough-reverse-engineering-modular) motivates looking inside a learned circuit. [Janati et al., Appendix K](https://arxiv.org/pdf/2608.07436) explain why filtering predictions by frequency can flatter a memorizer. Keep these analyses separate from scoring. A frequency selected using the final model cannot become an earlier observation.

[Omnigrok, Figure 7](https://arxiv.org/pdf/2210.01117#page=8) motivates a competing explanation for a faster crossing. If regularization prevents the long memorization phase altogether, the method can improve generalization time while never satisfying our delayed-grokking criterion. [Wang, §5.1](https://arxiv.org/pdf/2607.20512#page=4) reports a ranking change between first and sustained crossings at a different threshold. [Janati et al.](https://arxiv.org/pdf/2608.07436) motivate tracking numerical failures rather than assuming every late drop is caused by the optimizer.

## Which part of the improvement comes from reinforcement learning?

| Precedent | What it measures | What to carry forward |
| --- | --- | --- |
| [FantasticML](https://fantastic-ml.com/tasks/accelerating-grokking/) | An agent edits a training rule for fixed networks. The score uses the first qualifying step on a log scale. | Keep final evaluation separate and meter extra training passes. Allow architecture changes here. |
| [Tian & Yang, §4.3](https://arxiv.org/pdf/2609.36393v3#page=8) | A trained Qwen3.5 policy proposes NanoGPT changes. A second model writes the code. | Compare with an unchanged policy under the same search budget. Qwen itself edits the code here. |
| [A-Train, §§2–4](https://arxiv.org/pdf/2611.35680#page=3) | A coding agent searches for faster training at fixed quality, changing algorithms and implementation. | Record the cost of search separately. Isolate faster execution from fewer updates. |
| [AI Scientist template](https://github.com/SakanaAI/AI-Scientist/blob/main/templates/grokking/experiment.py#L305-L356) | A two-layer example uses modulus 97 and a strict greater-than test. | Use the experiment loop as a reference. Keep Nanda’s one-layer problem and an inclusive threshold. |

**The closest policy reward differs at the finish line.** Tian and Yang use Qwen3.5-4B in their [NanoGPT experiment](https://arxiv.org/pdf/2609.36393v3#page=33). Their [grader](https://github.com/MuhangTian/Reward-rate-Policy-Gradient/blob/10f388b83dea83c13e8c5e6a307f4ddae2994fae/nanogpt/speedrun/grader.py#L194-L236) records total process time. Their [reward function](https://github.com/MuhangTian/Reward-rate-Policy-Gradient/blob/10f388b83dea83c13e8c5e6a307f4ddae2994fae/nanogpt/speedrun/reward.py#L10-L61) uses the last available validation loss with fallbacks, and even the time-based comparison includes a quality bonus.

**What to take from competition research.** The [FantasticML evaluator](https://fantastic-ml.com/tasks/accelerating-grokking/env/f0001.json) reads the held-out threshold from configuration. Its explicit training threshold does not verify a 99% validation rule. Do not rank any of its entries by laptop seconds.

**Implication for the claim.** Prior work already trains agents to improve transformer training. The sources checked leave open whether a trained coding agent beats its own frozen starting point on this one-layer task when only the transformer’s training time determines reward. Treat that as a testable question. Avoid a priority claim.

Changes in execution speed, number of updates to target, exploration budget and policy weights can each lower the best observed time. An unchanged model with more tries can improve its best submission, as illustrated in [MLE-bench, Figure 3](https://arxiv.org/pdf/2410.07095#page=7). Give trained and frozen models identical search limits. Compare the distribution of locked final submissions. Report the fastest isolated discovery separately.

**Separate learning, memory and search.** [TTT-Discover, Table 8](https://arxiv.org/pdf/2601.16175#page=16) compares model training and reuse of earlier solutions. [AIDE](https://github.com/WecoAI/aideml/blob/main/aide/agent.py#L150-L179) illustrates how to track revisions. Start with independent episodes. Later use a frozen journal in the four paired conditions. An agent’s best discovery and the expected value of a new episode answer different questions.

**Avoid selection on final results.** [MLE-bench](https://arxiv.org/pdf/2410.07095#page=5) and its [Kaggle grading code](https://github.com/openai/mle-bench/blob/main/mlebench/grade.py#L47-L113) motivate separating submission, validity and success. [Roelofs et al.](https://proceedings.neurips.cc/paper_files/paper/2019/file/ee39e503b6bedf0c98c388b7e8589aca-Paper.pdf) found little evidence of substantial adaptive overfitting in the competitions they studied. That does not settle repeated access to one tiny table. Freeze one submission per episode before hidden scoring.

**Audit fast results.** [METR’s Optimize LLM Foundry case](https://metr.org/evaluations/openai-o1-preview-report/) documented an agent reusing reference parameters. Start from trusted fresh state and inspect all successes at initialization. Repeat without training and with shuffled targets. Review a random sample of ordinary attempts as well. Keep unrestricted shortcuts separate from evidence of learning.

## What the agent learns from a tool session

**Teams train the model behind Pi.** Pi runs the tools the model requests and returns the results. A service records the tokens the model sampled so a trainer can update its weights from the outcome. [Polar, §§3–4](https://arxiv.org/pdf/2605.24220v1#page=6) and [Hugging Face’s harness adapters](https://huggingface.co/blog/harness-hub/harness-adapters) both use this pattern.

**One score for the whole episode.** [SandMLE, §§3–5](https://arxiv.org/pdf/2604.04872v1#page=7) provides precedent for updating the policy from its own actions across multiple tool calls. The paper describes a 0.3 base reward and cumulative bonuses. The [released scorer](https://github.com/Tonyzhou98/SandMLE/blob/09123622eb5669ec980a39966d3b232319b4ccc6/examples/deepresearch/deepresearch_workflow.py#L230-L314) starts at 0.2 and selects one tier. Borrow the action mask. Exclude both bonus schemes.

**A failure worth testing.** [MLExpert, Tables 3–4](https://arxiv.org/pdf/2610.22344v1) reports that training on whole trajectories underperformed its supervised starting point in a comparison where training on shorter windows helped. Record how often all attempts earn zero, how long successful episodes are and how much the adapter changes. Keep the terminal reward fixed. A later change in how actions receive credit needs a separate comparison.

**How the gradient is assigned.** [Polar, §4.1](https://arxiv.org/pdf/2605.24220v1#page=10) reports reward hacking under independent per-request credit. A session containing many calls could have greater weight solely because its history became more training records. The project keeps a single outcome and an average over the sampled actions of each session. The methods review gives a test for this behavior.

**Skill2Env tested two sources of feedback.** With the same DPPO recipe, adding a rubric judge to programmatic scores yielded 50.1% on Terminal-Bench versus 54.1% for programmatic outcomes alone. The rubric helped a separate judge prefer the resulting behavior more often over the base model. The programmatic reward allowed partial credit. [Tables 1–2](https://arxiv.org/pdf/2612.31936v1#page=10) do not establish which reward would work best for speed.

**Supervised initialization is an empirical choice.** [Skill2Env, Table 3](https://arxiv.org/pdf/2612.31936v1#page=11) reports that imitating a different model’s demonstrations lowered Qwen3.5-4B’s Terminal-Bench score from 18.7% to 3.4%. The authors did not run the full RL comparison from that checkpoint. Keep the primary experiment on the original Qwen3.5 to isolate what the speed reward teaches.

**Check what was released.** [Skill2Env, §3.3 and footnote 1](https://arxiv.org/pdf/2612.31936v1#page=6) describes 7,971 tasks and a change of generator for the release. The [public repository](https://github.com/NVlabs/Skill2Env/blob/8cef4aeeb1e859a9ea9b8963e13af981672724fe/README.md#L12-L16) lists 7,496 tasks. The package can illustrate how to validate an evaluator, but it does not reconstruct the original training set.

**How the interface can change outcomes.** [HarnessTax, Appendix D.2](https://arxiv.org/pdf/2612.05657#page=49) separates copying a tool definition from running a harness. Native Pi and Python include differences in what Qwen sees. A second comparison supplies identical prompts and tool implementations to both loops. A remaining difference can reflect scheduling, termination or state management. It does not isolate a unique cause without further interventions.

## Research practice and limits

**Explore, then test.** Use [Nanda’s research process](https://www.lesswrong.com/posts/hjMy4ZxS5ogA9cTYK/how-i-think-about-my-research-process-explore-understand) to separate exploration on development seeds from testing a locked prediction. For every promising result, name a competing explanation and choose a control that could distinguish it. For example, replay the patch with the original learning rule to isolate faster execution.

**Protect the comparison.** Follow [Lones on evaluation pitfalls](https://arxiv.org/pdf/2108.02497#page=14), [Lipton and Steinhardt on explanation versus speculation](https://arxiv.org/pdf/1807.03341#page=3) and the [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist). Keep final scenarios out of tuning, label post hoc discoveries, show uncertainty and its sources, and report costs and failed attempts. An improvement on new splits of a single table does not establish transfer to new tasks.

**When to search again.** Before preregistration, at the start of each new research task and whenever a result or blocker calls an assumption into question, repeat the relevant searches. Search for direct solutions first. Check related tasks, negative replications, datasets, model cards, issue threads, official examples and library versions. Follow references back to the original experiment. Record the date, query, inclusions, exclusions and contrary evidence.

**Evidence levels.** We identify conference publications by linked proceedings. For preprints we cite the manuscript, without relying on a claim of peer review. A competition score applies to its stated evaluator. Repository screens and author-reported checkpoints remain provisional evidence when a different task, version or clock could alter the result.

**Full text including appendices.** The planning review covered Power, Nanda, Omnigrok, Grokfast, Singh, Yıldırım, Hübler, Wang, Janati, Tian and Yang, A-Train, SandMLE, MLExpert, Polar, [Skill2Env](https://arxiv.org/pdf/2612.31936v1) and HarnessTax. The links here and in the two companion reviews point to source texts. This covered the written analyses. We did not reproduce the runs or independently recover every plotted value.

**Targeted checks.** We reviewed the main texts of DAWNBench, MLE-bench, AlgoPerf v1 and Agarwal et al., with selected appendices, and checked specific sections of TTT-Discover, research guides and software references.

**Access limits.** The [MLE-RL record](https://openreview.net/forum?id=nElqyHPHAz) was only partly accessible. The [Kaggle discussion](https://www.kaggle.com/discussions/general/571678) exposed a title without usable text. Rely on [MLE-bench’s published protocol](https://github.com/openai/mle-bench) for the competition design. The original analysis notebook did not establish the precision of archived Nanda checkpoints. Recheck these gaps before relying on them.
