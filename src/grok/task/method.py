"""Editable classifier for length-three sequences. The caller seeds and moves the model."""

from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


def _weight(*shape, scale=128):
    """Draw independent CPU parameters before the caller moves them to the GPU."""
    return nn.Parameter(torch.randn(*shape, device="cpu", dtype=torch.float32) / sqrt(scale))


class Transformer(nn.Module):
    """A causal block with four attention heads and two residual connections."""

    def __init__(self):
        super().__init__()
        self.embed = _weight(128, 114)
        self.position = _weight(3, 128)
        self.key = _weight(4, 32, 128)
        self.query = _weight(4, 32, 128)
        self.value = _weight(4, 32, 128)
        self.project = _weight(128, 128)
        self.expand = _weight(512, 128)
        self.hidden_bias = nn.Parameter(self.embed.new_zeros(512))
        self.reduce = _weight(128, 512)
        self.output_bias = nn.Parameter(self.embed.new_zeros(128))
        self.readout = _weight(128, 114, scale=114)
        # Buffers follow device moves but stay out of the optimizer.
        self.register_buffer("future", self.embed.new_ones(3, 3).triu(1).bool())

    def forward(self, x):
        """Return all class logits at the last position, shape [batch, 114]."""
        state = F.embedding(x, self.embed.T) + self.position

        def heads(weight):
            # https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.linear.html
            return F.linear(state, weight.flatten(0, 1)).reshape(-1, 3, 4, 32).transpose(1, 2)

        # Query rows attend only to keys at or before their own position.
        scores = heads(self.query) @ heads(self.key).transpose(-1, -2)
        attention = (scores.masked_fill(self.future, -1e10) / sqrt(32)).softmax(-1)
        values = (attention @ heads(self.value)).transpose(1, 2).flatten(2)
        residual = state + F.linear(values, self.project)
        hidden = F.relu(F.linear(residual, self.expand) + self.hidden_bias)
        output = residual + (F.linear(hidden, self.reduce) + self.output_bias)
        return (output @ self.readout)[:, -1]


def build():
    """Construct a fresh classifier on the CPU."""
    return Transformer()


def optimizer(model):
    """Apply weight decay to every parameter and warm up for ten updates."""
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, betas=(0.9, 0.98), weight_decay=1.0)
    # LambdaLR initializes at index zero. The first call updates only Adam's moments.
    # https://docs.pytorch.org/docs/2.16/generated/torch.optim.lr_scheduler.LambdaLR.html
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(i / 10, 1.0))
    return opt, schedule


def step(model, opt, scheduler, x, y):
    """Apply one full-batch update. Return the pre-update loss on the same device."""
    # https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.log_softmax.html
    log_probs = F.log_softmax(model(x).float(), dim=-1)
    loss = -log_probs.gather(1, y[:, None]).mean()
    loss.backward()
    opt.step()
    scheduler.step()
    opt.zero_grad(set_to_none=True)
    return loss.detach()
