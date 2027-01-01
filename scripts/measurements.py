"""Rebuild the calibration dashboard and report with uv run --frozen python scripts/measurements.py.

Read only the two reviewed calibration artifacts. Never publish from the live logs directory.
The input contract comes from grok.__main__.logger, grok.runner.calibrate and grok.runner.run_method.
"""

import json
import math
import statistics
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRACE = "../results/calibration.jsonl"


def check_sample(rows, attempt, sample):
    """Reconstruct synchronized seconds from measured intervals and accuracy from correct counts."""
    events = []
    ns = 0
    for update, (line, row) in zip(range(0, 401, 25), rows, strict=True):
        if (row["event"] != "snapshot" or row["phase"] != "calibration"
                or row["update"] != update):
            raise ValueError(f"Unexpected snapshot at line {line}")
        # Build a new record so host telemetry, prompts and arbitrary source fields cannot leak out.
        item = dict(event="snapshot", phase="calibration", experiment=1, attempt=attempt, sample=sample,
                    time=datetime.fromisoformat(row["time"]).isoformat(), update=update)
        if update:
            dt = row["training_ns"]
            if type(dt) is not int or not 0 < dt <= row["round_trip_ns"]:
                raise ValueError(f"Invalid training interval at line {line}")
            ns += dt
            for name in ("peak_mib", "loss"):
                value = row[name]
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid {name} at line {line}")
                item[name] = value
        item["seconds"] = ns / 1e9
        if item["seconds"] != row["seconds"]:
            raise ValueError(f"Clock mismatch at line {line}")
        for name, total in (("train", 3830), ("validation", 8939)):
            count = row[f"{name}_correct"]
            if type(count) is not int or not 0 <= count <= total or count / total != row[name]:
                raise ValueError(f"Invalid {name} accuracy at line {line}")
            item[name] = count / total
        events.append(item)
    return events


def read_calibration(source):
    """Cross-check the log and summary against the preregistered calibration procedure."""
    summary = json.loads((source / "calibration.json").read_text(encoding="utf-8-sig"))
    lines = (source / "calibration.jsonl").read_text(encoding="utf-8-sig").splitlines()
    rows = []
    for line, text in enumerate(lines, 1):
        row = json.loads(text)
        if row.get("experiment") != 1 or row.get("event") not in {"system", "snapshot", "calibration", "cap"}:
            raise ValueError(f"Expected a calibration-only log at line {line}")
        if row["event"] != "system":
            rows.append((line, row))
    sets = summary["attempts"]
    # Each set has 3 samples × 17 snapshots and one duration summary. The cap comes last.
    if (len(sets) not in (1, 2) or summary["interval"] != 25 or len(rows) != len(sets) * 52 + 1
            or rows[-1][1]["event"] != "cap" or any(rows[-1][1].get(k) != v for k, v in summary.items())):
        raise ValueError("Incomplete calibration or mismatched cap record")

    events, report, decisions = [], [], []
    for attempt, record in enumerate(sets):
        group = rows[52 * attempt:52 * (attempt + 1)]
        durations = []
        samples = []
        for sample in range(1, 4):
            segment = group[(sample - 1) * 17:sample * 17]
            curve = check_sample(segment, attempt, sample)
            end = curve[-1]
            durations.append(end["seconds"])
            samples.extend(curve)
            peak = max(item.get("peak_mib", 0) for item in curve)
            link = f"{TRACE}#L{segment[0][0]}-L{segment[-1][0]}"
            report.append(f"| {attempt + 1} | [{sample}]({link}) | {end['seconds']:.6f} | "
                          f"{end['train']:.2%} | {end['validation']:.2%} | {peak:.2f} |")
        logged = group[-1][1]
        if (record != dict(attempt=attempt, durations=durations) or logged["event"] != "calibration"
                or logged["attempt"] != attempt or logged["durations"] != durations):
            raise ValueError("Duration summary disagrees with snapshots")
        # The runner compares the durations directly, before any rounding for display.
        stable = max(durations) <= 1.25 * min(durations)
        if stable != (attempt == len(sets) - 1):
            raise ValueError("Unexpected retry or no stable calibration")
        spread = max(durations) / min(durations)
        median = statistics.median(durations)
        decision = "accepted" if stable else "unstable"
        decisions.append(f"| [{attempt + 1}]({TRACE}#L{group[-1][0]}) | {median:.6f} | "
                         f"{spread:.6f}× | {decision} |")
        for event in samples:
            event["spread"] = spread
            if stable:
                event["budget"] = math.ceil(200 * median)
        events.extend(samples)
    if summary["budget"] != events[-1]["budget"]:
        raise ValueError("Budget disagrees with measured median")
    return events, report, decisions


def publish(root=ROOT):
    """Generate both outputs only after all measurement checks have passed."""
    events, table, decisions = read_calibration(root / "results")
    budget = events[-1]["budget"]
    report = [
        "# Reference transformer timing calibration",
        "",
        f"**Training allowance for development · {budget} seconds.** This calibration measures the "
        "unedited transformer. It produces no agent rewards, scored attempts or completed experiments.",
        "",
        "The [registered rule](preregistration.md#pilot-and-locking-rule) accepts a set when the longest "
        "duration divided by the shortest is at most 1.25. Multiply the accepted median by 200 and round "
        "up to the next whole second if needed. The calculation uses unrounded durations.",
        "",
        "| Set | Median seconds | Max/min | Decision |",
        "|---:|---:|---:|:---|",
        *decisions,
        "",
        "Each sample links to its [raw snapshots](../results/calibration.jsonl). Accuracy is measured "
        "after 400 full-batch updates. The [worker](../src/grok/task/worker.py) resets PyTorch peak "
        "allocation after warmup. Peak MiB is the largest reported tensor allocation in that worker, "
        "including any preceding evaluation after the reset. Total device memory use can be higher.",
        "",
        "| Set | Sample | Training seconds | Train accuracy | Validation accuracy | Peak MiB |",
        "|---:|:---|---:|---:|---:|---:|",
        *table,
        "",
        "[Recorded cap and durations](../results/calibration.json) · [Calibration code](../src/grok/runner.py) "
        "· [Public curves](../docs/data.json)",
        "",
        "Regenerate this report and the public curves with `uv run --frozen python scripts/measurements.py`.",
        "",
    ]
    site = root / "docs/data.json"
    if site.exists():
        existing = json.loads(site.read_text(encoding="utf-8"))
        if existing["completed"] or any(e.get("phase") != "calibration" for e in existing["events"]):
            raise ValueError("Refusing to erase non-calibration measurements")
    # Strict JSON for browser compatibility. https://docs.python.org/3/library/json.html#json.dumps
    payload = json.dumps(dict(completed=[], events=events), indent=2, allow_nan=False)
    for path, text in ((site, payload + "\n"), (root / "reports/measurements.md", "\n".join(report))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    publish()
