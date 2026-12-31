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
