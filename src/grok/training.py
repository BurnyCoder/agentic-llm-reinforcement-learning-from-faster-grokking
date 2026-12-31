"""One synchronous update per four Pi sessions. Reference TRL v1.21.0
https://github.com/huggingface/trl/blob/v1.21.0/trl/trainer/grpo_trainer.py#L3167-L3226
No repeated optimization epochs. Recompute each action in its original context.
"""
import math
import torch


def advantages(rewards):
    """Center scores without magnifying tiny differences or dropping four hits."""
    if len(rewards) != 4 or any(not 0 <= value <= 1 for value in rewards):
        raise ValueError("Expected four bounded scores")
    mean = math.fsum(rewards) / 4
    return [value - mean for value in rewards]


def loss_part(logp, sampled, advantage, tokens):
    """At the unchanged policy the ratio is one. Its gradient is the score function."""
    if (logp.shape != sampled.shape or logp.numel() > tokens or tokens < 1
            or not torch.isfinite(logp).all() or not torch.isfinite(sampled).all()
            or not torch.allclose(logp.detach(), sampled.to(logp), atol=.08, rtol=.01)):
        raise ValueError("Sample and replay disagree")
    # Use TRL's single-step detached denominator. Sampling probabilities audit replay.
    ratio = (logp - logp.detach()).exp()
    return -advantage * ratio.sum() / (4 * tokens)


def update(group, rewards, optimizer, replay):
    """Stream calls one at a time. Never average per call or update on a tie."""
    if len(group) != 4:
        raise ValueError("Incomplete group")
    centered = advantages(rewards)
    optimizer.zero_grad(set_to_none=True)
    if not any(centered):
        return False
    for calls, advantage in zip(group, centered, strict=True):
        tokens = sum(old.numel() for _, old in calls)
        for call, old in calls:
            if old.numel():
                loss_part(replay(call), old, advantage, tokens).backward()
    params = [p for par in optimizer.param_groups for p in par["params"]]
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    if norm.item() == 0:
        raise RuntimeError("No learning signal after replay")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return True
