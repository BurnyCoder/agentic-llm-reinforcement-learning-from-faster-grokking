"""Exercise the standalone worker without giving it any validation targets."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from grok.task import worker


@pytest.mark.parametrize("steps", [True, 0, -1, 1.5, "25", None])
def test_invalid_training_counts(steps):
    """Malformed requests must fail before invoking the method or CUDA."""
    with pytest.raises(ValueError, match="steps"):
        worker.check_steps(steps)


def test_worker_places_timestamps_between_input_and_output(monkeypatch):
    """Check that the measured interval includes completion of queued CUDA work."""
    from unittest.mock import Mock

    events = []
    monkeypatch.setattr(worker.torch.cuda, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(worker, "monotonic_ns", lambda: events.append("tick") or len(events))
    model, method = Mock(), Mock()
    model.train.side_effect = lambda: events.append("train")
    method.step.side_effect = lambda *args: events.append("step")
    _, begin, end = worker.train(method, model, None, None, None, None, 2)
    assert events == ["sync", "tick", "train", "step", "step", "sync", "tick"]
    assert (begin, end) == (2, 7)


@pytest.mark.gpu
def test_cuda_worker_protocol():
    """A complete local CUDA conversation uses only the project's original method."""
    same = {"op": "predict", "x": [[9, 4, 113], [0, 0, 113]]}
    commands = [
        {"seed": 1001, "x": [[7, 5, 113], [112, 6, 113]], "y": [12, 5]},
        same, same, {"op": "train", "steps": 2}, same, {"op": "quit"},
    ]
    transcript = "".join(json.dumps(item) + "\n" for item in commands)
    run = subprocess.run(
        [sys.executable, str(Path(worker.__file__).resolve())],
        input=transcript, capture_output=True, text=True, timeout=120,
    )
    assert run.returncode == 0, run.stderr
    ready, first, repeated, trained, final = map(json.loads, run.stdout.splitlines())
    assert ready == {"ready": True}
    assert first == repeated
    assert trained["peak_mib"] > 0 and trained["loss"] > 0
    assert 0 < trained["begin_ns"] < trained["end_ns"]
    # Compare against a separately seeded cold start. A leaked warmup would
    # have changed both Adam's state and the learning-rate schedule.
    from grok.task import method
    import torch

    worker.seed_streams(commands[0]["seed"])
    model = method.build().to("cuda")
    opt, scheduler = method.optimizer(model)
    x, y = (torch.tensor(commands[0][key], device="cuda") for key in ("x", "y"))
    for _ in range(2):
        loss = method.step(model, opt, scheduler, x, y)
    assert trained["loss"] == pytest.approx(loss.item(), abs=1e-5)
    for prediction in (first, final):
        assert len(prediction["predictions"]) == 2
        assert all(0 <= n < 114 for n in prediction["predictions"])
