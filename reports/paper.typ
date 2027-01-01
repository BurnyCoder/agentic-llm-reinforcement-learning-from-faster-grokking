// Protocol snapshot. Rebuild the text, vector diagrams and pending table together
// with "typst compile --root . reports/paper.typ reports/paper.pdf" from the repository root.
#let author = "Libor “Burny” Burian"
#let title = [Can a coding agent learn to speed up generalization in a small transformer?]
#let reports = "https://github.com/BurnyCoder/agentic-llm-reinforcement-learning-from-faster-grokking/blob/main/reports/"
#let original = reports.replace("main/", "24efdd69448b24d39b54b2ba6b7afe74df049d35/")
#let reference = "https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/transformers.py"
#let ink = rgb("#162b40")
#let blue = rgb("#185984")
#let teal = rgb("#116452")
#let rust = rgb("#954617")
#let rule = rgb("#b4c6cf")
#set document(title: title, author: author)
#set page(paper: "us-letter", margin: (x: 0.96in, y: 0.87in), footer: context [
  #line(length: 100%, stroke: 0.5pt + rule)
  #v(2pt)
  #text(8pt, fill: blue)[PREREGISTERED PROTOCOL   /   1 JANUARY 2027 #h(1fr) #counter(page).display("1 / 1", both: true)]
])
#set text(font: "Libertinus Serif", size: 10.8pt, fill: ink, lang: "en")
#set par(leading: 0.58em, spacing: 0.72em)
#show link: set text(fill: blue)
#show heading.where(level: 1): set text(size: 15pt, fill: ink)
#show heading.where(level: 2): set text(size: 12pt, fill: teal)
#set heading(numbering: "1.1")
#set table(stroke: (x: none, y: 0.4pt + rule), inset: (x: 6pt, y: 4pt))

// Each panel uses a label as well as color, so the diagrams work in monochrome.
#let node(tone, label, detail) = block(
  fill: tone.lighten(92%), stroke: (top: 1.8pt + tone),
  inset: (x: 4pt, y: 7pt), width: 100%,
)[#align(center)[#text(10pt, fill: tone, weight: "bold", label) \ #text(9pt, detail)]]
#let arrow = text(size: 14pt, fill: blue)[→]
#let note(body) = block(width: 100%)[#text(9.4pt, fill: ink, body)]
#let label(body) = text(9pt, fill: teal, weight: "bold", body)

#label[STUDY PROTOCOL   /   REINFORCEMENT LEARNING   /   PILOT CALIBRATION]
#v(4pt)
#text(23pt, weight: "bold", title)
#v(5pt)
#author #h(1fr) Hypercurious Lab
#linebreak()
#link("mailto:burian.lib@gmail.com")[burian.lib\@gmail.com] #h(1fr) 1 January 2027
#line(length: 100%, stroke: 1pt + ink)

*Abstract.* A coding agent can edit how a transformer learns modular addition. Can reinforcement learning teach it to find faster methods than the same agent with frozen weights? We propose a paired comparison in which both agents may try edits before submitting one method. A separate evaluator times the toy model’s training until its first 99% validation result. Failures incur the full time allowance. We distinguish early generalization from a delayed transition after memorization and measure the cost of the agent separately. We report timing calibration. The policy comparison remains open.

= Motivation and related work

#link("https://arxiv.org/pdf/2201.02177#page=3")[Power et al.] described grokking, in which a network fits training examples long before it succeeds on unseen examples. #link("https://arxiv.org/pdf/2301.05217#page=3")[Nanda et al.] studied this behavior in modular addition and identified a Fourier-based computation. A new method could instead generalize while training accuracy is still rising. That would satisfy our primary objective without demonstrating a delayed transition.

#link("https://fantastic-ml.com/tasks/accelerating-grokking/")[FantasticML] studies changes to training rules under a fixed architecture. #link("https://arxiv.org/pdf/2609.36393v3#page=33")[Tian and Yang] trained an agent to propose changes to language-model training. #link("https://huggingface.co/blog/harness-adapters-at-scale")[Hugging Face] trained separate adapters in coding harnesses including Pi. Our proposed contribution is a controlled comparison of learned code editing on a small, exhaustively scorable task. The only reward depends on elapsed toy-model training time to a qualifying event.

#grid(columns: (1fr, 17pt, 1fr, 17pt, 1fr), align: horizon + center,
  node(blue, [Qwen3.5 in Pi], [Read and edit code \ Try development runs]), arrow,
  node(teal, [One submission], [Lock the method \ Start a fresh model]), arrow,
  node(rust, [Separate evaluator], [Time training \ Check hidden answers]),
)
#align(center)[#text(10pt, fill: blue)[↖  One terminal reward per session · Update the adapter after four sessions]]
#note[*Figure 1.* Experiment 1 during policy training. Pi coordinates model calls and tools. Each development trial is separate from the scored run. In final evaluation, both policies stay fixed and neither sees a score before both submissions are locked.]

*Primary prediction.* The trained policy will reduce mean capped training seconds on fresh scenarios with Pi’s native editing interface. We will count all submitted methods and failures. The #link(original + "preregistration.md")[original registration] and #link(reports + "preregistration.md")[dated clarifications] specify the decision rules.

== What would explain a faster method?

A strong edit could exploit prior knowledge of modular arithmetic. The #link(reports + "runs.md")[secondary experiments] vary what the agent may encode. General-purpose methods must be reusable beyond arithmetic. Task-specific methods may represent operands but must learn how to combine them. An unrestricted method may supply an answer directly. We will flag initialized solutions, inspect the edited code and repeat training with shuffled labels or disabled learning to test whether a reported success depends on fitting the data.

An agent might also benefit from a particular tool interface. Native comparisons keep each harness’s own prompts and tools. Matched comparisons share prompts, tool schemas, implementations and formatting while preserving each harness’s conversation loop. Each experiment starts with an independent adapter.

#pagebreak()
= Method

== Inner task and reference transformer

For each split we shuffle all $113^2$ ordered pairs with Python’s pseudorandom generator, starting from row-major order. The first 3,830 pairs form the training set and the other 8,939 form the validation set. The #link(reference + "#L437-L452")[reference data code] appends a marker to the two operands. For example, the tokens $75, 60, 113$ have target $22$, the remainder of $135$ divided by $113$. This is a ground-truth example.

#grid(columns: (1fr, 15pt, 1fr, 15pt, 1fr, 15pt, 1fr), align: horizon + center,
  node(blue, [Three tokens], [Token and position \ embeddings · 128]),
  arrow, node(teal, [Causal attention], [Four heads × 32 \ Residual addition]),
  arrow, node(teal, [Feed-forward], [128 → 512 → 128 \ ReLU and residual]),
  arrow, node(rust, [Last position], [114 logits \ Marker is incorrect]),
)
#note[*Figure 2.* The #link(reference + "#L158-L299")[one-layer reference architecture] has no layer normalization or dropout. The loss includes all logits. The fixed evaluator counts the most likely token as the prediction.]

The #link(reference + "#L466-L473")[reference optimizer] is full-batch AdamW with learning rate 0.001, moment coefficients 0.9 and 0.98, weight decay 1 and a ten-step warmup. We will verify initialization, predictions, loss and updates against the reference before scoring changes.

== Three event definitions

The evaluator checks one snapshot at initialization and then provisionally every 95,750 examples, equivalent to 25 passes over the training set. Before formal training, we will compare five-pass traces with their subsampled versions on the first two submitted methods for each of three development splits. A lost memorization gap or a strict reversal in time ordering triggers the five-pass schedule. The chosen schedule applies equally to all methods.

#note[*Table 1.* A method qualifies only under the endpoint chosen for its experiment. Integer counts avoid rounding near the thresholds.]
#table(columns: (1.03fr, 2.85fr), fill: (x, y) => if y == 0 { ink.lighten(92%) },
  [*Endpoint*], [*Rule at a scheduled evaluation*],
  [Generalization], [First check with at least 8,850 of 8,939 validation answers correct.],
  [Delayed grokking], [Same crossing, with a strictly earlier snapshot showing at least 3,792 training (≥99%) and at most 893 validation (≤10%) answers correct. A direct crossing fails.],
  [Sustained success], [Third consecutive qualifying validation check. A dip resets the count. Only experiments 13, 26, 39 and 52 use this endpoint.],
)

== Training clock and terminal reward

We will #link("https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#using-cpu-timers")[synchronize the GPU] at both boundaries of each measured interval. Charge batch preparation, all learning work, waits during that work and optimizer and scheduler updates. Exclude initialization, compilation, discarded warmup, evaluation, agent inference, tool handling, pure state transfers and logging. Record total elapsed time separately.

Let $B$ be the common allowance in seconds and $T$ the accumulated training time at the required event. Set capped time $C = T$ for a valid hit with $T < B$. Otherwise set $C = B$, including invalid edits, resource violations, missing submissions and timeouts. The sole reward is
$ R = 1 - C / B . $
This assigns zero to failures and preserves speed differences even when all methods succeed. Verified runner faults invalidate the group or pair. Retry once with unchanged seeds, retain both records and halt for diagnosis if the fault recurs.

#pagebreak()
= Training the coding policy

We will pilot text-only #link("https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc")[Qwen3.5-2B] in BF16 with thinking disabled on a local RTX 5070 Laptop GPU. If serial replay, activation checkpointing and removing redundant context cannot resolve memory pressure, we will try #link("https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17")[Qwen3.5-0.8B]. Freeze one revision for all comparisons. Start with an 8,192-token context, at most 512 new tokens per turn, 12 calls, two development trials and softmax sampling at temperature 0.8.

== What the agent can change

In Experiment 1, the #link("https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/docs/sdk.md#L24-L56")[Pi SDK] manages each session. The agent may propose general-purpose code changes between runs. Arithmetic shortcuts and hand-designed operand representations are ineligible. A reviewer will check each method’s data access, timing and evaluation behavior. Private validation labels, scoring code and the clock remain outside the editable workspace. Each attempt starts with fresh source, conversation, files and toy-model state. The policy, optimizer and bookkeeping persist across training groups.

== One update per scenario

Four sessions use unchanged policy weights and independent sampling seeds. For each session $i$, subtract the group’s mean terminal reward from its reward $R_i$ to obtain advantage $A_i$. Do not rescale by the standard deviation. Let $S_i$ contain each sampled action token exactly once, with $a_(i t)$ its value and $h_(i t)$ its original context. For policy parameters $theta$ and sampling distribution $pi_theta$, the proposed on-policy loss at the sampling weights is

$ A_i = R_i - 1/4 sum_(j=1)^4 R_j , quad
  cal(L) = - 1/4 sum_(i=1)^4 A_i / max(1, abs(S_i)) sum_(t in S_i) log pi_theta (a_(i t) bar.v h_(i t)) . $

Exclude tool outputs, prompts and repeated history. An observed empty response retains its reward and contributes zero directly to the loss. This episode weighting prevents a long tool sequence from acquiring extra weight merely through segmentation. Compare gradients with #link("https://github.com/huggingface/trl/blob/v1.21.0/trl/trainer/grpo_trainer.py#L3215-L3226")[TRL’s per-completion reduction] using one logical completion per episode, and check invariance to splitting records. The #link(reports + "pi-evidence.md")[Pi evidence review] distinguishes this proposed adaptation from published training recipes.

Start at seed 42 with #link("https://arxiv.org/abs/2106.09685")[low-rank adapters] on attention query and value projections, rank 8, scaling parameter 16 and zero dropout. Use one AdamW step per informative group, learning rate $2 times 10^(-5)$, zero adapter decay, gradient norm limit 1 and no reference penalty. Ties skip the optimizer and scheduler. After four successive groups with no reward variation, diagnose capture, errors and limits. Publish changed pilot settings before restarting.

== Calibration and stopping

For three calibration seeds, discard 25 warmup steps on separate state and measure 400 reference updates. Set $B$ to the ceiling of 200 times the median measurement in seconds. If the slowest exceeds 1.25 times the fastest, stabilize and repeat the set once. Persistent instability suspends comparisons.

The #link(reports + "preregistration.md")[budget rule] allows 168 hours from first model execution, including the initial 12-hour pilot and first run where feasible. Reserve a quarter of remaining time for primary evaluation and a quarter for secondary work. Use the largest complete group duration to budget up to 32 groups per policy. Fewer than four affordable groups support feasibility reporting only. Freeze counts before training and use the final scheduled checkpoint.

#pagebreak()
= Evaluation and interpretation

Each held-out scenario pairs the trained and frozen policy under identical split, initialization, sampling seed, hardware, software and allowances. Randomize order in balanced blocks of two. Use separate seed streams for development, policy training, evaluation, journal access and transfer. Commit a digest of the private final seed list before evaluation and release the list afterward. Keep all failures. The unit of analysis is a scenario pair.

Define seconds saved as $D = C_"frozen" - C_"trained"$. Report the mean and a 95% #link("https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html")[paired percentile bootstrap interval] over 10,000 resamples of whole pairs, seed 943. For degenerate differences, report raw data only. An interval wholly above zero supports improvement, one wholly below zero indicates harm, and one spanning zero leaves direction unresolved. An upper bound below $0.1 B$ rules out the prespecified useful gain, even if a smaller improvement is detectable.

For approximate 80% power at two-sided 5%, target $max(30, ceil(((1.96 + 0.84) s / (0.1 B))^2))$ pairs, rounded up to even. Estimate $s$ from the first two candidate slots of each of ten independent development groups, with a floor of $0.25 B$. Use $s = B$ if fewer pairs exist. Without a complete timing pair, remain in feasibility. Divide the evaluation reserve by the largest observed pair duration and round down to even. A shortfall makes intervals exploratory.

== Policy comparison pending

#note[*Table 2.* Planned comparisons for Experiment 1. Blank entries mean unmeasured. Report successful attempts over all attempts, mean capped seconds and paired savings versus frozen Qwen where comparable. Separate diagnostic failures from the efficacy comparison.]
#{
  set text(size: 9.5pt)
  let methods = (
    "Qwen3.5 with a trained adapter", "Frozen Qwen3.5 in Pi", "Unmodified reference transformer",
    "Tuned AdamW", "Budget-matched random tuning", "Best fixed development edit",
    "Muon", "AngularMuown combination", "Feed-forward input normalization",
    "Agent without trial feedback", "Selected component removed", "Shuffled training labels", "Learning disabled",
  )
  table(columns: (2.1fr, 0.56fr, 0.63fr, 1fr), inset: (x: 4pt, y: 2.3pt),
    fill: (x, y) => if y == 0 { ink.lighten(88%) } else if calc.odd(y) { blue.lighten(97%) },
    [*Method or diagnostic*], [*Hits / all*], [*Mean C (s)*], [*Saved (s), 95% CI*],
    ..methods.map(name => (name, [], [], [])).flatten(),
  )
}

*Limitations and conclusion.* The #link(reports + "implementation.md")[controls and ablations] probe search effort, prior knowledge and whether learning is necessary. A gain could reflect cheaper updates or fewer updates. Report both, alongside full cost, timing noise, reverse-pair overlap and cumulative success curves. New seeds reuse the same arithmetic table. The interval is conditional on one trained policy and cannot establish robustness to policy seeds, transfer or a mechanism. Neither benefit nor harm has been established.

*Appendix · Scope.* The #link(reports + "runs.md")[52-policy matrix] crosses Pi and Python with native and matched interfaces. Each column has three knowledge levels, two edit timings, two main endpoints and one sustained follow-up. Later studies examine journals, transfer and live edits with the timer paused. Finish one policy and its controls before proceeding. Keep incomplete comparisons unranked.

#pagebreak()
= Development checks

#let cap = json("../results/calibration.json")
#let checks = json("../docs/data.json").events.filter(e => e.phase == "calibration" and e.update == 400)
The #link(reports + "measurements.md")[local calibration] used the unedited transformer on fresh splits. The registered rule set the development allowance to *#cap.budget seconds*. Time excludes the discarded warmup, validation, process setup and tool calls.

#table(
  columns: (auto, auto, 1fr, 1fr, 1fr),
  align: center,
  table.header([Set], [Sample], [Training seconds], [Train accuracy], [Validation]),
  ..checks.map(e => (
    str(e.attempt + 1), str(e.sample), str(calc.round(e.seconds, digits: 4)),
    str(calc.round(100 * e.train, digits: 2)) + "%", str(calc.round(100 * e.validation, digits: 2)) + "%",
  )).flatten()
)
#note[*Table 3.* Accuracy at 400 updates. Each run shows memorization on training pairs while validation accuracy stays low at the last recorded check. We stopped at a fixed calibration horizon. A later transition is unobserved.]

The Qwen text policy passed a #link(reports.replace("reports/", "results/checks/replay.jsonl"))[short action replay] and gradient check after correcting turn termination and disabling optional Hub kernels. This validates only a short response to a scripted history. It cannot establish agreement on full coding trajectories, verify a policy update or estimate gains from reinforcement learning.

== First Pi session

The #link(reports + "experiments/experiment-01/learnings.md")[first coding session] changed AdamW and removed the scheduler. Its first trial failed because the caller expected a pair. The repair returned a pair containing a null scheduler, which the training step still tried to advance. The agent inspected the code again and exhausted the call allowance without submitting. Its capped cost equals the entire allowance. This is a feasibility observation before policy optimization. The interruption for code review makes its end-to-end duration unsuitable for forecasting.

== Second Pi session

#align(center, image("../docs/first-crossing.svg",width: 76%))
#note[*Figure 3.* Accuracy across training time on the first successful submission. Each point comes from a scheduled evaluation. The #link(reports + "measurements.md")[measurement table] includes the check just before the crossing. The submitted program duplicated a comment. Its executable code is unchanged. The reward cannot establish an algorithmic improvement.]

#line(length: 100%, stroke: 0.5pt + rule)
#note[*AI statement.* Codex wrote this codebase and paper. A human provided the exact specification that Codex executed. Human cleanup and rewriting are in progress.]
