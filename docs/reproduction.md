# Reproducing the first pilot

These are prerelease instructions for [Experiment 1](../reports/experiments/experiment-01/experiment.md). The goal is to exercise a complete coding session, score the resulting transformer and attempt a policy update. The [progress record](../reports/progress.md) tracks what has actually run. This guide makes no claim that a test passed, that the models fit or that learning improved performance.

## Prepare one WSL 2 environment

Use Bash inside WSL 2 with a local NVIDIA GPU that supports BF16. Follow [NVIDIA’s WSL setup guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) for the Windows driver. The [worker launcher](../src/grok/runner.py) expects the WSL GPU device `/dev/dxg`, a Linux virtual environment, [Bubblewrap](https://github.com/containers/bubblewrap) with working user namespaces, and `prlimit` from util-linux. The current GPU worker is WSL-specific.

Use a checkout in the [Linux filesystem](https://learn.microsoft.com/en-us/windows/wsl/filesystems), for example `~/projects/agentic-llm-reinforcement-learning-from-faster-grokking`. Run every block from that checkout's root. Use Linux builds of [uv](https://docs.astral.sh/uv/getting-started/installation/), Python 3.12, [Node.js](https://nodejs.org/en/download) 22.19 or newer and npm. The [Pi manifest](../pi/package.json) specifies the Node minimum. Keep the system Python installation under `/usr` so the isolated worker can see its interpreter and standard library.

```bash
command -v uv python3.12 node npm bwrap prlimit nvidia-smi
node --version
test -e /dev/dxg
export UV_PYTHON_PREFERENCE=only-system
uv sync --frozen --python 3.12
readlink -f .venv/bin/python
cp -n .env.example .env
npm ci --prefix pi --ignore-scripts --no-audit --no-fund
```

Check that the interpreter resolves under `/usr`. An interpreter symlink into a home directory can work on the host yet be inaccessible inside the worker. See [uv interpreter selection](https://docs.astral.sh/uv/concepts/python-versions/), [frozen sync](https://docs.astral.sh/uv/concepts/projects/sync/) and [npm clean installs](https://docs.npmjs.com/cli/v11/commands/npm-ci/). Keep [uv.lock](../uv.lock) and [pi/package-lock.json](../pi/package-lock.json) with the source revision.

Review the local `.env` before sourcing it. The [example](../.env.example) uses GPU 0 and a shared [Hugging Face cache](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables#hfhubcache) under `/mnt/d/AI/shared`. Set a writable path on the local machine. The first model load can download the pinned weights and tokenizer. The policy runs locally. Repeat this block in **every new terminal**.

```bash
set -a
source .env
set +a
export PYTHONPATH=src
export USE_HUB_KERNELS=0
```

The pilot uses [the Transformers setting for disabling Hub kernels](https://huggingface.co/docs/transformers/main/kernel_doc/loading_kernels). The unmodified offline environment [failed to resolve an optional kernel](../results/checks/gpu-cache.log). The local reference implementations run on the GPU. Loading a memory-mapped checkpoint across the Windows mount can be slow. The successful preflight used a temporary copy of the exact shared snapshot on a Linux memory filesystem, with the [weight checksum verified against the Hub](https://huggingface.co/api/models/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc). Keep the persistent shared copy. See [WSL file-system guidance](https://learn.microsoft.com/en-us/windows/wsl/filesystems).

## Check the implementation in order

Start with the scripted [Pi sessions](../pi/README.md) and [non-GPU checks](../tests/). The latter include Linux isolation, threshold arithmetic, simulated sampling, gradients on small tensors, checkpoint handling and the local monitor. Check any skips. A skipped isolation test leaves isolation unverified.

```bash
npm test --prefix pi
uv run --frozen pytest -q -m 'not gpu'
```

Review failures before proceeding. The [registered sequence](../reports/preregistration.md#pilot-and-locking-rule) places model execution after publishing the implementation on GitHub and Hugging Face and reviewing the initial checks. The [GPU marker](../pyproject.toml) selects real model checks. These include [reference initialization and updates](../tests/test_task.py), the [worker protocol](../tests/test_worker.py) and [Qwen sampling, replay and adapter gradients](../tests/test_qwen.py). Record the first model execution time for the research budget, including tests before the first CLI stage. Run the GPU steps serially and keep other workloads off that device.

```bash
mkdir -p .local
test -e .local/start || date +%s > .local/start
uv run --frozen pytest -q -s -m gpu
```

## Calibrate, then attempt one development group

Record the machine, power mode, software versions and available memory. [Calibration](../src/grok/runner.py) discards a separate warmup before measuring 400 reference updates on each of three seeds. For durations in seconds, the common allowance is `B = ceil(200 × median(durations))`. The registered drift rule repeats the set once if its maximum exceeds 1.25 times the minimum. Preserve both sets. Resolve persistent drift before pilot comparisons.

```bash
uv run --frozen python -m grok calibrate
```

The [CLI](../src/grok/__main__.py) writes `results/calibration.json` with the durations and allowance and refuses to overwrite an existing calibration. Keep this file and the original start time in `.local/start` across restarts. The [pilot design](../reports/experiments/experiment-01/experiment.md) calls for four fresh attempts using the same policy weights. A group can finish without an optimizer step when rewards tie. Report that case separately from a successful update, a rejected edit or a worker fault.

```bash
uv run --frozen python -m grok pilot --groups 1
```

## Review a method and resume

The [development pilot](../src/grok/pilot.py) saves candidate code under `.local/reviewed/<digest>.py`, named by its SHA-256 digest. It automatically admits the original syntax tree and bounded literal edits to AdamW learning rate, decay and betas. Other syntactically valid changes pause for source review. Open the saved file as text and compare it with [the starting method](../src/grok/task/method.py). Check generality, use of data, timing, eligibility and isolation under [the registered rules](../reports/preregistration.md#clock-and-verifier). Do not execute a candidate outside the worker.

After review, record the decision in the sibling `<digest>.review` file. Put exactly `accept` or `reject` on the first line and the review rationale below it. An undecided case should stay paused. A rejected candidate is ineligible. A paused final submission already has a capture, while an interrupted development call can require the session to replay. Preserve the earlier log.

Resume with the same pilot command, model size, source revision, calibration and checkout. `--groups 1` is an absolute target. Completed slots live below `checkpoints/pilot-01-2B/group-0000/`. The group checkpoint `checkpoints/pilot-01-2B/state.pt` contains adapter, optimizer and random generator state. Leave these local files in place. The pilot checks the initial 12-hour allowance before starting new work. Follow the [registration](../reports/preregistration.md) on any extension, four tied groups or a memory-related change of model size.

Before any formal comparison, verify the captured decisions and eligibility of edits, reproduce one update after checkpoint restoration and freeze evaluation cadence and sample counts. One development group cannot establish that reinforcement learning helps.

## Inspect local events

In another terminal, repeat the environment block and launch the [monitor](../src/grok/reporting.py).

```bash
uv run --frozen python -m grok.reporting
```

Open [the loopback dashboard](http://127.0.0.1:8765/). Its local feed reads the most recently modified `logs/*.jsonl`. A new session changes the displayed file. Select an experiment to see the latest training curve, inspect outcomes or filter full prompts and responses. Pause suspends browser polling only. Stop the monitor with Ctrl+C. Use `--port` and `--logs` to change the port and log directory.

Keep raw logs, local checkpoints, credentials and unreleased seeds private. Preserve failed attempts with their run records. Publish reviewed measurements separately in [the public data file](data.json). The [static dashboard](index.html) does not need access to raw traces.

## Rebuild the public evidence

The [calibration table and plots](../reports/measurements.md) share one source. In the released checkout, use the commands below. Typst reads measurements directly from the archive and dashboard.

```bash
uv run --frozen python scripts/measurements.py
typst compile --root . reports/paper.typ reports/paper.pdf
```

For a new local pilot, run `uv run --frozen python scripts/export_pilot.py logs/*-pilot.jsonl` after closing the logs. Inspect the proposed numeric records and action digests under `.local/release-check`. Compare the first response digests across interruptions. Tool names come from model output, so check them for unintended content. Copy only reviewed evidence to `results/pilot.jsonl` and `results/pilot-checks/`. Preserve every failed submission. Rebuild and run the test suites again. The exporter never uploads files.
