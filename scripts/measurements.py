"""Rebuild calibration and pilot reports with uv run --frozen python scripts/measurements.py.

Read reviewed results only. Never publish from the live logs directory.
The input contract comes from grok.__main__.logger, grok.runner.calibrate and grok.runner.run_method.
"""

import json
import math
import statistics
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRACE = "../results/calibration.jsonl"


def check_sample(rows, attempt, sample, phase="calibration"):
    """Reconstruct synchronized seconds from measured intervals and accuracy from correct counts."""
    events = []
    ns = 0
    for i, (line, row) in enumerate(rows):
        update = i * 25
        if (row["event"] != "snapshot" or row["phase"] != phase
                or row["update"] != update):
            raise ValueError(f"Unexpected snapshot at line {line}")
        # Build a new record so host telemetry, prompts and arbitrary source fields cannot leak out.
        item = dict(event="snapshot", phase=phase, experiment=1, attempt=attempt, sample=sample,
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


def pilot_outcome(row, curve, slot, budget):
    """Reconstruct the first-crossing decision from the scored run, never from a development trial."""
    status, seconds = row["status"], row["seconds"]
    if (row["slot"] != slot or status not in {"hit", "timeout", "invalid", "no_submission"}
            or seconds != (curve[-1]["seconds"] if curve else 0)):
        raise ValueError("Invalid pilot outcome or timing")
    terminal = next((point for point in curve if point["seconds"] >= budget or point["validation"] >= .99), None)
    if terminal:
        expected = "timeout" if seconds >= budget else "hit"
        if terminal is not curve[-1] or status != expected:
            raise ValueError("Scored run continued beyond its first terminal check")
    elif status in {"hit", "timeout"} or (curve and status == "no_submission"):
        raise ValueError("Missing or inconsistent scored observations")
    cost = seconds if status == "hit" else budget
    reward = 1 - cost / budget
    if row["capped"] != cost or row["reward"] != reward:
        raise ValueError("Pilot cap or reward mismatch")
    item = dict(event="outcome", phase="score", experiment=1, attempt=slot // 4, sample=slot % 4 + 1,
                time=datetime.fromisoformat(row["time"]).isoformat(), seconds=seconds,
                status=status, reward=reward, budget=budget)
    if "elapsed" in row:
        elapsed = row["elapsed"]
        if type(elapsed) not in (int, float) or not seconds <= elapsed < math.inf:
            raise ValueError("Invalid total elapsed time")
        item["elapsed"] = elapsed
    return item, cost


def pilot(path, budget):
    """Pair each outcome with its own trial-free trace. Drop interrupted traces and cached replays."""
    episodes, results, steps = set(), {}, {}
    events, table, curve = [], [], []
    slot = None
    for line, text in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        row = json.loads(text)
        kind = row.get("event")
        if row.get("experiment") != 1 or kind not in {"episode", "snapshot", "outcome", "group"}:
            raise ValueError(f"Unexpected pilot input at line {line}")
        if kind == "episode":
            group, index = row["group"], row["index"]
            if type(group) is not int or group < 0 or type(index) is not int or not 0 <= index < 4:
                raise ValueError("Invalid pilot slot")
            slot, curve = 4 * group + index, []
            episodes.add(slot)
        elif kind == "group":
            group = row["group"]
            if type(group) is not int or group < 0 or type(row["changed"]) is not bool:
                raise ValueError("Invalid group record")
            if len(row["rewards"]) != 4 or any(
                not 0 <= value <= 1 or results.get(4 * group + i, value) != value
                for i, value in enumerate(row["rewards"])
            ):
                raise ValueError("Group rewards disagree with observed outcomes")
            steps[group] = row["changed"]
            slot, curve = None, []
        elif slot is None:
            raise ValueError("Missing episode record")
        elif kind == "snapshot":
            if row["phase"] == "score":
                curve.append((line, row))
            elif row["phase"] != "trial" or curve:
                raise ValueError("Unexpected pilot phase")
        else:
            if slot in results:
                raise ValueError("Duplicate scored outcome")
            records = check_sample(curve, slot // 4, slot % 4 + 1, "score")
            item, cost = pilot_outcome(row, records, slot, budget)
            results[slot] = item["reward"]
            events.extend(records)
            events.append(item)
            table.append(f"| [{slot}](../results/pilot.jsonl#L{line}) | {item['status']} | "
                         f"{item['seconds']:.6f} | {cost:.6f} | {item['reward']:.6f} |")
            slot, curve = None, []
    report = [
        "", "## Development pilot · Experiment 1", "",
        f"[Reviewed records](../results/pilot.jsonl) cover {len(episodes)} distinct slots, "
        f"{len(results)} scored outcome{'s' if len(results) != 1 else ''} and "
        f"{sum(steps.values())} reported optimizer step{'s' if sum(steps.values()) != 1 else ''}. "
        "Repeated cached slots count once. Missing outcomes carry no inferred reward. "
        "Only scored runs with a recorded outcome contribute curves. "
        "These development observations cannot establish an improvement over the frozen policy.",
    ]
    if table:
        report.extend(["", "| Slot | Status | Training seconds | Capped seconds | Reward |",
                       "|---:|:---|---:|---:|---:|", *table])
    return events, report


def curve_svg(curve):
    """Display every observation of the first successful reference submission."""
    end = curve[-1]["seconds"]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 390">',
             '<rect width="840" height="390" rx="14" fill="#f5f8ff"/>',
             '<g font-family="DejaVu Sans, sans-serif" fill="#172549" font-size="15">',
             '<text x="35" y="35" font-size="19" font-weight="bold">Experiment 1 · Session 2</text>',
             '<text x="615" y="35" fill="#2050bf">Training</text>',
             '<text x="705" y="35" fill="#a44111">Validation</text>']
    for i in range(5):
        x,y = 76+180*i,315-60*i
        parts += [f'<path d="M76 {y}H796" stroke="#d4ddea"/>',
                  f'<text x="64" y="{y+5}" text-anchor="end">{25*i}%</text>',
                  f'<text x="{x}" y="341" text-anchor="middle">{end*i/4:.2f}</text>']
    for name,color in (("train","#2050bf"),("validation","#a44111")):
        points = " ".join(f"{76+720*r['seconds']/end:.2f},{315-240*r[name]:.2f}" for r in curve)
        parts.append(f'<polyline points="{points}" stroke="{color}" stroke-width="3" fill="none"/>')
    return "".join([*parts,'<text x="436" y="374" text-anchor="middle">Training seconds</text></g></svg>'])


def publish(root=ROOT):
    """Generate both outputs only after all measurement checks have passed."""
    events, table, decisions = read_calibration(root / "results")
    budget = events[-1]["budget"]
    report = [
        "# Measurements", "", "## Reference transformer timing calibration",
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
    pilot_path = root / "results/pilot.jsonl"
    if pilot_path.exists():
        scores, section = pilot(pilot_path, budget)
        events.extend(scores)
        report.extend([*section, ""])
        second = [s for s in scores if s["attempt"] == 0 and s["sample"] == 2]
        if second and second[-1].get("status") == "hit" and second[-1]["seconds"] > 0:
            curve = second[:-1]
            gap = next((r for r in curve if r["train"] >= .99 and r["validation"] <= .1),None)
            if gap and len(curve) > 1:
                report += ["### First successful pilot submission", "",
                           "![Training and validation accuracy](../docs/first-crossing.svg)", "",
                           "| Check | Update | Training seconds | Train | Validation |",
                           "|---|---:|---:|---:|---:|",
                           *[f"| {label} | {r['update']} | {r['seconds']:.3f} | {r['train']:.2%} | {r['validation']:.2%} |"
                             for label,r in zip(("First gap","Previous check","First hit"),(gap,*curve[-2:]))],
                           "", "One trajectory, no uncertainty estimate. See the [source review](experiments/experiment-01/learnings.md).",""]
                (root / "docs/first-crossing.svg").write_text(curve_svg(curve),encoding="utf-8")
    site = root / "docs/data.json"
    if site.exists():
        existing = json.loads(site.read_text(encoding="utf-8"))
        old_scores = [e for e in existing["events"] if e.get("phase") != "calibration"]
        if existing["completed"] or old_scores != [e for e in events if e["phase"] == "score"][:len(old_scores)]:
            raise ValueError("Refusing to erase previously published measurements")
    # Strict JSON for browser compatibility. https://docs.python.org/3/library/json.html#json.dumps
    payload = json.dumps(dict(completed=[], events=events), indent=2, allow_nan=False)
    for path, text in ((site, payload + "\n"), (root / "reports/measurements.md", "\n".join(report))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    publish()
