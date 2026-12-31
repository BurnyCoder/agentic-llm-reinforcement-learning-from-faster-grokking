"""Isolation and label custody before any generated code is admitted."""
import sys
import pytest
from grok.runner import scores, sandbox, calibration_budget


def test_prediction_contract():
    assert scores([113, 0], [1, 0]) == 1
    for bad in ([1], [True, 0], [-1, 0], [1, 114], [0, "0"]):
        with pytest.raises(ValueError):
            scores(bad, [1, 0])


def test_extrapolate_and_reject_drift():
    assert calibration_budget([.7,.67,.8]) == 140
    with pytest.raises(ValueError):
        calibration_budget([.5,.9,.7])


def test_training_only_excludes_enclosing_request(monkeypatch):
    """A synthetic 50 ns round trip contains 30 ns of charged work."""
    from grok import runner
    clock = runner.Clock()
    monkeypatch.setattr(runner, "monotonic_ns", iter([100, 150, 200, 250]).__next__)

    def request(op, steps):
        assert (op, steps) == ("train", 25)
        return dict(begin_ns=110, end_ns=140, loss=1., peak_mib=2.)

    stats = runner.train_interval(request, 25, clock)
    assert clock.ns == 30 and stats["round_trip_ns"] == 50 and stats["training_ns"] == 30
    with pytest.raises(runner.CandidateError):
        runner.train_interval(request, 25, clock)
    assert clock.ns == 30


@pytest.mark.skipif(sys.platform != "linux", reason="Linux namespaces required")
def test_sandbox(tmp_path, monkeypatch):
    import subprocess
    monkeypatch.setenv("PRIVATE_TEST", "secret")
    source = tmp_path / "method.py"
    source.write_text("pass")
    probe = """import os, socket, pathlib
assert 'PRIVATE_TEST' not in os.environ
assert not pathlib.Path('/mnt/c').exists()
assert not pathlib.Path('/work/.git').exists()
assert not pathlib.Path('/work/evaluation.py').exists()
assert pathlib.Path('/work/method.py').read_text() == 'pass'
assert not os.access('/work/method.py', os.W_OK)
assert not pathlib.Path('/home/burny').exists()
assert set(name for _, name in socket.if_nameindex()) <= {'lo'}
print('isolated')
"""
    p = subprocess.run(sandbox(source, gpu=False) + ["-c", probe],
                       capture_output=True, timeout=15, text=True)
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip() == "isolated"
