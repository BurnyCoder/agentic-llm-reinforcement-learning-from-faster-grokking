"""Restore exactly one policy and preserve the time cap on failures."""
import pytest
import torch
from grok.pilot import save, restore, experiment, development, eligibility
from grok.runner import REFERENCE


def test_restore(tmp_path):
    p = torch.nn.Linear(1,1)
    opt = torch.optim.AdamW(p.parameters())
    fn = tmp_path / "policy.pt"
    opt.zero_grad()
    p(torch.ones(1,1)).sum().backward()
    opt.step()
    ref = p.weight.detach().clone()
    save(fn,p,opt,1,"2B",1)
    with torch.no_grad():
        p.weight.zero_()
    assert restore(fn,p,opt,1,"2B") == 1
    assert torch.equal(p.weight,ref)
    with pytest.raises(ValueError):
        restore(fn,p,opt,27,"2B")


def test_review_and_seeds(tmp_path):
    assert experiment(1).target == "generalization"
    assert development(0,0) != development(0,1)
    assert development(0,0) != development(1,0)
    eligibility(REFERENCE,tmp_path)
    eligibility(REFERENCE.replace("lr=0.001","lr=0.002"),tmp_path)
    with pytest.raises(PermissionError):
        eligibility(REFERENCE+"\nprint(0)",tmp_path)
    assert list(tmp_path.glob("*.py"))


def test_recover_turn_preserves_sample_and_random_state(tmp_path):
    """A changed prompt must fail instead of creating a second candidate."""
    from grok.pilot import resume_event
    path = tmp_path / "turn.pt"
    initial = torch.get_rng_state()
    def generate():
        return torch.rand(3)
    sample = resume_event(path,{"task":"edit"},generate)
    next_draw = torch.rand(3)
    torch.set_rng_state(initial)
    same = resume_event(path,{"task":"edit"},lambda: pytest.fail("drew again"))
    assert torch.equal(sample,same)
    assert torch.equal(next_draw,torch.rand(3))
    with pytest.raises(RuntimeError,match="history"):
        resume_event(path,{"task":"submit"},generate)


def test_missing_gpu_telemetry_is_explicit(monkeypatch):
    """Missing auxiliary telemetry must not erase a pilot's progress or imply zero usage."""
    import subprocess
    from grok.__main__ import resources
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("nvidia-smi",10)
    monkeypatch.setattr(subprocess,"run",timeout)
    events = []
    resources(lambda event,**kwargs: events.append(kwargs))
    assert events[0]["gpu"] is None and "timed out" in events[0]["gpu_error"]
