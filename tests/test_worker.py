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
    for prediction in (first, final):
        assert len(prediction["predictions"]) == 2
        assert all(0 <= n < 114 for n in prediction["predictions"])
