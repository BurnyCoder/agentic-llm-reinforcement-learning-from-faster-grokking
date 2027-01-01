"""Verify the token contract without model weights, then check one real CUDA call after release."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from grok.policy import normalize, parse
from grok.qwen import Qwen


@pytest.fixture
def policy():
    """Provide canned logits so the CPU tests exercise indexing and normalization only."""
    agent = Qwen.__new__(Qwen)
    agent.device = torch.device("cpu")
    agent.log = Mock()
    agent.tokenizer = Mock(eos_token_id=3, pad_token_id=0)
    agent.stop_ids = [3,0]
    agent.tokenizer.apply_chat_template.return_value = torch.tensor([[1, 2]])
    agent.tokenizer.decode.return_value = "<tool_call>test</tool_call>"
    agent.model = Mock()
    return agent


@pytest.mark.parametrize("stop", [0,3])
def test_generation_keeps_stop_probability_but_strips_stop_text(policy,stop):
    """Processed scores already include temperature. The two rows favor different tokens."""
    scores = (torch.tensor([[0., 1., 2., 3.]]), torch.tensor([[1., 2., 3., 0.]]))
    policy.model.generate.return_value = SimpleNamespace(
        sequences=torch.tensor([[1, 2, 1, stop]]), scores=scores,
    )
    tools = [{"type": "function", "function": {"name": "test"}}]
    text, (prompt, actions), sampled = policy.generate([], tools)
    template = policy.tokenizer.apply_chat_template.call_args.kwargs
    assert template["enable_thinking"] is False and template["tools"] == tools
    args = policy.model.generate.call_args.kwargs
    assert args["temperature"] == .8 and args["top_p"] == 1 and args["top_k"] == 0
    assert args["do_sample"] and args["max_new_tokens"] == 512
    assert text == "<tool_call>test</tool_call>"
    assert args["eos_token_id"] == [3,0]
    assert prompt.tolist() == [1, 2] and actions.tolist() == [1, stop]
    assert policy.tokenizer.decode.call_args.args[0].tolist() == [1]
    expected = torch.cat(scores).softmax(-1)[[0, 1], [1, stop]].log()
    torch.testing.assert_close(sampled, expected)


def test_context_overflow_fails_before_generation(policy):
    """The agent must never lose early tool messages through silent left truncation."""
    policy.tokenizer.apply_chat_template.return_value = torch.ones((1, 8192), dtype=torch.long)
    with pytest.raises(ValueError, match="context"):
        policy.generate([], [])
    policy.model.generate.assert_not_called()


def test_replay_alignment_and_gradient(policy):
    """Cross multiple CE chunks and compare against a dense reference including the final token."""
    prompt = torch.tensor([1, 0, 2])
    actions = torch.arange(65) % 4
    logits = torch.linspace(-1., 1., 65 * 4).view(1, 65, 4).requires_grad_()
    policy.model.return_value = SimpleNamespace(logits=logits)
    actual = policy.replay((prompt, actions))
    args = policy.model.call_args.kwargs
    assert args["input_ids"][0].tolist() == prompt.tolist() + actions[:-1].tolist()
    assert args["logits_to_keep"] == 65 and args["use_cache"] is False
    expected = (logits[0] / .8).log_softmax(-1)[torch.arange(65), actions]
    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual.sum(), logits)[0]
    expected_grad = torch.autograd.grad(expected.sum(), logits)[0]
    torch.testing.assert_close(actual_grad, expected_grad)


def _edit_history(tokenizer):
    """Round-trip a Python edit, a tool response and a follow-up through the pinned template."""
    code = 'def f():\n    return "a b"'
    raw = f"<tool_call>\n<function=edit>\n<parameter=code>\n{code}\n</parameter>\n</function>\n</tool_call>"
    messages = normalize([
        {"role": "user", "content": "Apply the edit."},
        parse(raw, 0),
        {"role": "tool", "content": "Applied.", "tool_call_id": "call_0_0"},
        {"role": "user", "content": "Reply only with OK."},
    ])
    rendered = tokenizer.apply_chat_template(
        messages, enable_thinking=False, add_generation_prompt=True, tokenize=False,
    )
    prefix = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert prefix + raw in rendered and "<tool_response>\nApplied." in rendered
    assert rendered.endswith(prefix)
    return messages


@pytest.mark.gpu
def test_real_qwen_sampling_replay_and_adapter_gradients():
    """Reject numerical drift beyond the update gate before spending training time."""
    from grok.__main__ import logger, now
    from pathlib import Path
    log = logger(Path("logs") / f"{now():%Y%m%dT%H%M%S%f}-replay.jsonl")
    torch.manual_seed(42)
    policy = Qwen("2B", log)
    response, call, sampled = policy.generate(_edit_history(policy.tokenizer), [])
    log("response", content=response)
    assert all(t.device.type == "cpu" and t.ndim == 1 for t in (*call, sampled))
    assert sampled.dtype == torch.float32 and len(sampled) == len(call[1]) > 0
    replayed = policy.replay(call)
    log("replay", max_difference=(replayed.detach().cpu()-sampled).abs().max().item(),
        tokens=len(sampled))
    torch.testing.assert_close(replayed.detach().cpu(), sampled, atol=.08, rtol=.01)
    replayed.mean().backward()
    params = [p for p in policy.model.parameters() if p.requires_grad]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    assert any(p.grad.count_nonzero() for p in params)
