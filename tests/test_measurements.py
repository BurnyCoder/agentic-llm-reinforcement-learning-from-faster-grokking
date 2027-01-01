"""Reproduce the two calibration outputs from synthetic CLI records, without a model."""

import json
import runpy
from pathlib import Path

import pytest


publish = runpy.run_path(str(Path(__file__).parents[1] / "scripts/measurements.py"))["publish"]


def test_figure_has_one_point_per_snapshot():
    """Include the origin and use elapsed training seconds on the horizontal axis."""
    import xml.etree.ElementTree as ET
    chart = runpy.run_path(str(Path(__file__).parents[1] / "scripts/measurements.py"))["curve_svg"]
    svg = chart([dict(train=0,validation=0,seconds=0),dict(train=1,validation=.99,seconds=3.5)])
    lines = ET.fromstring(svg).findall(".//{http://www.w3.org/2000/svg}polyline")
    assert len(lines)==2 and all(len(line.attrib["points"].split())==2 for line in lines)
    assert "3.50" in svg and "Training seconds" in svg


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


def pilot_trace(root):
    """A development trial plus one scored hit and a resumed no-submission slot."""
    _, calibration = fixture(root)
    header = dict(time=calibration[0]["time"], experiment=1)
    session = dict(header, event="episode", group=0, index=0, cached=False)
    trial = [dict(row, phase="trial") for row in calibration[1:3]]
    score = [dict(row, phase="score") for row in calibration[1:18]]
    score[-1].update(validation_correct=8850, validation=8850 / 8939)
    hit = dict(header, event="outcome", slot=0, status="hit", seconds=1., capped=1., reward=1 - 1 / 225)
    failure = dict(header, event="outcome", slot=1, status="no_submission", seconds=0., capped=225, reward=0.)
    return [session, *trial, *score, hit, dict(session, cached=True), dict(session, index=1), failure]


def run_publication(root, rows):
    """Write only the reviewed event subset as supplied by the pilot release."""
    (root / "results/pilot.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    publish(root)
    data = json.loads((root / "docs/data.json").read_text(encoding="utf-8"))
    assert data["completed"] == []
    return [row for row in data["events"] if row["phase"] != "calibration"]


def test_pilot_interruption_and_resumed_scores(tmp_path):
    rows = pilot_trace(tmp_path)
    assert run_publication(tmp_path, rows[:8]) == []  # Interrupted during a score.
    report = tmp_path / "reports/measurements.md"
    assert "0 scored" in report.read_text(encoding="utf-8")
    published = run_publication(tmp_path, rows)
    assert len(published) == 19 and all(row["phase"] == "score" for row in published)
    assert [row["status"] for row in published if row["event"] == "outcome"] == ["hit", "no_submission"]
    assert "2 scored" in report.read_text(encoding="utf-8")
    assert run_publication(tmp_path, rows) == published


def test_group_and_cached_slots(tmp_path):
    rows = pilot_trace(tmp_path)
    episode, failure = rows[-2:]
    for i in range(2, 4):
        rows.extend([dict(episode, index=i), dict(failure, slot=i)])
    rows.extend(dict(episode, cached=True, index=i) for i in range(4))
    rows.append(dict(event="group", experiment=1, group=0, changed=True,
                     rewards=[1 - 1 / 225, 0., 0., 0.]))
    published = run_publication(tmp_path, rows)
    assert sum(e["event"] == "outcome" for e in published) == 4
    rows[-1]["rewards"][0] = 0.
    with pytest.raises(ValueError):
        run_publication(tmp_path, rows)


@pytest.mark.parametrize("problem", ["reward", "capped", "seconds", "counts", "threshold", "clock", "private"])
def test_reject_inconsistent_pilot(tmp_path, problem):
    rows = pilot_trace(tmp_path)
    if problem in {"reward", "capped", "seconds"}:
        rows[-4][problem] = 0.5
    elif problem == "threshold":
        rows[-5].update(validation_correct=8849, validation=8849 / 8939)
    elif problem == "counts":
        rows[-5]["train_correct"] -= 1
    elif problem == "clock":
        rows[-5]["training_ns"] += 1
    else:
        rows.append(dict(event="prompt", messages=["PRIVATE"]))
    with pytest.raises(ValueError):
        run_publication(tmp_path, rows)
