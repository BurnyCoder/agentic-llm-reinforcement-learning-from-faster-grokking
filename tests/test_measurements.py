"""Reproduce the two calibration outputs from synthetic CLI records, without a model."""

import json
import runpy
from pathlib import Path

import pytest


publish = runpy.run_path(str(Path(__file__).parents[1] / "scripts/measurements.py"))["publish"]


def fixture(root, *, retry=False):
    """Make complete calibration logs with exact integer timings and optional unstable first set."""
    stamp = "2027-01-01T00:01:00+00:00"
    events, attempts = [], []

    def log(kind, **fields):
        events.append(dict(time=stamp, experiment=1, event=kind, **fields))

    log("system", gpu="PRIVATE_TELEMETRY")
    samples = [[1.0, 1.125, 1.25]]
    if retry:
        samples.insert(0, [1.0, 1.5, 1.125])
    for i, durations in enumerate(samples):
        for sample, duration in enumerate(durations):
            step_ns = int(duration * 1e9) // 16
            for block in range(17):
                stats = dict(peak_mib=100.25 + sample, loss=5.0 / block, training_ns=step_ns,
                             round_trip_ns=step_ns + 5) if block else {}
                seconds = step_ns * block / 1e9
                log("snapshot", phase="calibration", update=25 * block, seconds=seconds,
                    elapsed=seconds + 1, train=1915 / 3830, validation=42 / 8939,
                    train_correct=1915, validation_correct=42, **stats)
        attempts.append(dict(attempt=i, durations=durations))
        log("calibration", **attempts[-1])
    summary = dict(attempts=attempts, interval=25, budget=225, created=stamp)
    log("cap", **summary)
    log("system", gpu="PRIVATE_TELEMETRY")
    source = root / "results"
    source.mkdir()
    (source / "calibration.json").write_text(json.dumps(summary))
    path = source / "calibration.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    return path, events


@pytest.mark.parametrize("retry", [False, True])
def test_publish_and_keep_calibration_out_of_scores(tmp_path, retry):
    fixture(tmp_path, retry=retry)
    publish(tmp_path)
    site = tmp_path / "docs/data.json"
    report = tmp_path / "reports/measurements.md"
    raw = site.read_text(encoding="utf-8")
    text = report.read_text(encoding="utf-8")
    data = json.loads(raw)
    assert data["completed"] == []
    assert len(data["events"]) == (1 + retry) * 3 * 17
    assert all(e["event"] == "snapshot" and e["phase"] == "calibration" for e in data["events"])
    assert all("reward" not in e for e in data["events"])
    final = data["events"][-1]
    assert final["budget"] == 225 and final["spread"] == 1.25
    assert final["peak_mib"] == 102.25 and final["sample"] == 3 and final["attempt"] == int(retry)
    assert "PRIVATE_TELEMETRY" not in raw + text
    if retry:
        assert "1.500" in text and "unstable" in text
    for label in ("225", "50.00%", "0.47%", "102.25", "1.250", "accepted",
                  "../results/calibration.jsonl", "../results/calibration.json"):
        assert label in text
    publish(tmp_path)
    assert raw == site.read_text(encoding="utf-8") and text == report.read_text(encoding="utf-8")


@pytest.mark.parametrize("problem", ["mixed", "missing", "duration", "budget", "counts", "clock", "phase"])
def test_reject_inconsistent_or_private_input_before_writing(tmp_path, problem):
    path, rows = fixture(tmp_path)
    if problem == "mixed":
        rows.append(dict(event="prompt", messages=["PRIVATE"]))
    elif problem == "missing":
        rows.pop(4)
    elif problem == "duration":
        rows[-3]["durations"][0] += 1
    elif problem == "budget":
        rows[-2]["budget"] += 1
    elif problem == "counts":
        rows[3]["train_correct"] -= 1
    elif problem == "clock":
        rows[2]["training_ns"] += 1
    else:
        rows[1]["phase"] = "score"
    path.write_text("".join(json.dumps(e) + "\n" for e in rows))
    with pytest.raises(ValueError):
        publish(tmp_path)
    assert not (tmp_path / "docs/data.json").exists()
    assert not (tmp_path / "reports/measurements.md").exists()
