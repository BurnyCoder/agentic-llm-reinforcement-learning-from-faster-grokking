"""Check the single-update estimator against the GRPO loss at the sampling policy."""
import pytest
import torch
from grok.training import advantages, loss_part, update


def test_success_ties_are_not_time_ties():
    assert advantages([.7,.6,.5,.4]) == pytest.approx([.15,.05,-.05,-.15])
    with pytest.raises(ValueError):
        advantages([.2,.3,.4,float("nan")])


def test_segmentation_preserves_gradient():
    x = torch.tensor([.1,.4,.7], requires_grad=True)
    full = loss_part(x, x.detach(), .15, 3)
    split = sum(loss_part(a,a.detach(),.15,3) for a in x.split([1,2]))
    assert torch.allclose(full, split)
    expected = torch.full((3,), -.15/12)
    for loss in [split, full]:
        assert torch.allclose(torch.autograd.grad(loss,x)[0], expected)
    with pytest.raises(ValueError):
        loss_part(x, x.detach()+1., .15, 3)


def test_tie_does_not_apply_momentum():
    p = torch.nn.Parameter(torch.tensor([0.]))
    opt = torch.optim.AdamW([p],lr=.1)
    def replay(call):
        return p*call
    group = [[(i,torch.zeros(1))] for i in range(4)]
    assert update(group,[0,0,0,1],opt,replay)
    old = p.item()
    assert old > 0
    assert not update(group,[0,0,0,0],opt,replay)
    assert old == p.item() and opt.state[p]["step"] == 1
