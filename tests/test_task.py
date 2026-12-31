"""Verify the frozen starting method before accepting edits.

The paper describes final-position inference in Appendix A.
https://arxiv.org/pdf/2301.05217#page=13
The executable specification resolves omitted biases, score scaling and the marker.
https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/transformers.py#L158-L312
"""

import random

import pytest
import torch
from torch.nn import functional as F

from grok.task import method
from grok.task.data import split


@pytest.mark.parametrize("seed", [0, 1001, 1002, 1003])
def test_ordered_pairs(seed):
    """Independently recover example order from shuffled flat indices."""
    original = random.getstate()
    x, y, xv, yv = split(seed)
    assert random.getstate() == original  # Don't change the agent's sampling state.
    assert x.shape == (3830, 3) and xv.shape == (8939, 3)
    assert y.shape == (3830,) and yv.shape == (8939,)
    assert all(t.device.type == "cpu" and t.dtype == torch.long for t in (x, y, xv, yv))
    indices = list(range(113**2))
    random.Random(seed).shuffle(indices)
    # Exact equality to a permutation checks both uniqueness and disjointness.
    pairs = [divmod(index, 113) for index in indices]
    assert torch.cat((x, xv)).tolist() == [[a, b, 113] for a, b in pairs]
    assert torch.cat((y, yv)).tolist() == [sum(pair) % 113 for pair in pairs]
    assert x.untyped_storage().data_ptr() != xv.untyped_storage().data_ptr()
    assert y.untyped_storage().data_ptr() != yv.untyped_storage().data_ptr()


def _last_position(net, x):
    """Independent oracle. Follow just the final query through one head at a time."""
    states = net.embed.T[x] + net.position
    last = states[:, 2]
    values = []
    for k, q, v in zip(net.key, net.query, net.value, strict=True):
        # All three keys are visible to the last query in a causal layer.
        score = ((states @ k.T) * (last @ q.T).unsqueeze(1)).sum(-1)
        weight = (score / (32**0.5)).softmax(-1)
        values.append(((states @ v.T) * weight.unsqueeze(-1)).sum(1))
    residual = last + torch.cat(values, dim=-1) @ net.project.T
    hidden = torch.relu(residual @ net.expand.T + net.hidden_bias)
    return (residual + hidden @ net.reduce.T + net.output_bias) @ net.readout


@pytest.mark.gpu
def test_initialization_and_first_eleven_updates():
    """Check all logits, losses, gradients, learning rates and optimizer steps on CUDA."""
    assert torch.cuda.is_available(), "The model parity check requires local CUDA."
    torch.set_float32_matmul_precision("highest")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1001)
        net = method.build()
    # Reference weight order matters. There is no random draw for either bias.
    generator = torch.Generator().manual_seed(1001)
    shapes = {
        "embed": (128, 114), "position": (3, 128),
        "key": (4, 32, 128), "query": (4, 32, 128), "value": (4, 32, 128),
        "project": (128, 128), "expand": (512, 128), "hidden_bias": (512,),
        "reduce": (128, 512), "output_bias": (128,), "readout": (128, 114),
    }
    assert set(dict(net.named_parameters())) == shapes.keys()
    for name, shape in shapes.items():
        scale = (114 if name == "readout" else 128) ** 0.5
        expected = torch.zeros(shape) if name.endswith("_bias") else (
            torch.randn(shape, generator=generator) / scale
        )
        torch.testing.assert_close(getattr(net, name), expected, atol=0, rtol=0)

    net.cuda()
    x, y = (t.cuda() for t in split(1002)[:2])
    opt, schedule = method.optimizer(net)
    # Capture actual step inputs before zero_grad clears them. Compare those
    # against autograd from the independent final-query implementation.
    # https://docs.pytorch.org/docs/2.16/generated/torch.optim.Optimizer.register_step_pre_hook.html
    grads = {}
    rates = []

    def observe(optimizer, args, kwargs):
        rates.append(optimizer.param_groups[0]["lr"])
        grads.update({name: p.grad.clone() for name, p in net.named_parameters()})

    opt.register_step_pre_hook(observe)
    # Explicit moment equations isolate optimizer errors from numerical
    # differences between the two mathematically equivalent forward passes.
    # https://docs.pytorch.org/docs/2.16/generated/torch.optim.AdamW.html
    first = {name: torch.zeros_like(p) for name, p in net.named_parameters()}
    second = {name: torch.zeros_like(p) for name, p in net.named_parameters()}
    for k in range(1, 12):
        rate = 0.001 * ((k - 1) / 10)
        before = {name: p.detach().clone() for name, p in net.named_parameters()}
        oracle = _last_position(net, x)
        assert oracle.shape == (3830, 114)
        with torch.no_grad():
            torch.testing.assert_close(net(x), oracle, atol=3e-5, rtol=1e-4)
        reference = F.cross_entropy(oracle, y)
        gradients = torch.autograd.grad(reference, tuple(net.parameters()))
        grads.clear()
        loss = method.step(net, opt, schedule, x, y)
        assert len(rates) == k and rates[-1] == pytest.approx(rate, abs=1e-12)
        assert loss.ndim == 0 and not loss.requires_grad and loss.dtype == torch.float32
        torch.testing.assert_close(loss, reference.detach(), atol=2e-6, rtol=2e-6)
        for (name, p), g in zip(net.named_parameters(), gradients, strict=True):
            torch.testing.assert_close(grads[name], g, atol=3e-6, rtol=2e-4)
            first[name].lerp_(grads[name], 0.1)
            second[name].lerp_(grads[name].square(), 0.02)
            numerator = first[name] / (1 - 0.9**k)
            denominator = (second[name] / (1 - 0.98**k)).sqrt() + 1e-8
            expected = before[name] * (1 - rate) - rate * numerator / denominator
            torch.testing.assert_close(p, expected, atol=1e-7, rtol=1e-6)
