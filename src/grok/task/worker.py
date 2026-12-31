"""CUDA worker. The parent owns time, validation labels, scores and process limits.

Launch as a script beside the proposed method inside the isolated work directory.
The method shares this process. Copies protect against ordinary stateful evaluation,
but a hostile Python module could still alter global state or the reply stream.
"""

import copy
import json
import random
import sys
from contextlib import redirect_stdout
from importlib import util
from pathlib import Path

import numpy as np
import torch


def load_method():
    """Load exactly the adjacent editable file, independent of import search order."""
    spec = util.spec_from_file_location("method", Path(__file__).with_name("method.py"))
    module = util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check_steps(steps):
    """Count complete updates. In particular, a boolean is not a valid count."""
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")


def seed_streams(seed):
    """Keep the original CPU initialization seed and separate the other streams."""
    torch.random.default_generator.manual_seed(seed)
    torch.cuda.manual_seed((seed + 1) % (1 << 64))
    random.seed(seed + 2)
    np.random.seed((seed + 3) % (1 << 32))


def predict(model, rows):
    """Evaluate an isolated snapshot without advancing the training RNG streams."""
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        # fork_rng saves both the CPU state and the listed CUDA generator.
        # https://docs.pytorch.org/docs/2.16/random.html#torch.random.fork_rng
        with torch.random.fork_rng(devices=[0]), torch.inference_mode():
            snapshot = copy.deepcopy(model).eval()
            logits = snapshot(torch.tensor(rows, device="cuda", dtype=torch.long))
            if logits.shape != (len(rows), 114) or not logits.is_cuda or not logits.is_floating_point():
                raise ValueError("expected CUDA floating-point logits of shape [batch,114]")
            if not torch.isfinite(logits).all().item():
                raise ValueError("nonfinite predictions")
            return {"predictions": logits.argmax(dim=1).tolist()}
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def reply(stream, record):
    """Finish work on every stream before the host may stop the clock."""
    # https://docs.pytorch.org/docs/2.16/generated/torch.cuda.synchronize.html
    torch.cuda.synchronize()
    print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream, flush=True)


def serve(stream):
    """Handle a single method and split. Uncaught errors go to stderr and end the run."""
    initial = json.loads(sys.stdin.readline())
    if set(initial) != {"x", "y", "seed"}:
        raise ValueError("expected only the training inputs, labels and initialization seed")
    if not torch.cuda.is_available():
        raise RuntimeError("local CUDA is required")
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    seed_streams(initial["seed"])
    method = load_method()
    x = torch.tensor(initial["x"], dtype=torch.long, device="cuda")
    y = torch.tensor(initial["y"], dtype=torch.long, device="cuda")
    model = method.build().to("cuda")
    opt, scheduler = method.optimizer(model)
    reply(stream, {"ready": True})

    for line in sys.stdin:
        command = json.loads(line)
        match command["op"]:
            case "predict":
                reply(stream, predict(model, command["x"]))
            case "train":
                check_steps(command["steps"])
                model.train()
                for _ in range(command["steps"]):
                    loss = method.step(model, opt, scheduler, x, y)
                if loss.ndim != 0 or loss.requires_grad or not loss.is_cuda:
                    raise ValueError("step must return a detached CUDA scalar")
                # This is the worker's lifetime PyTorch allocation peak in MiB.
                peak = torch.cuda.max_memory_allocated() / (1 << 20)
                reply(stream, {"loss": loss.item(), "peak_mib": peak})
            case "quit":
                return
            case _:
                raise ValueError("unknown worker operation")
    raise EOFError("host disconnected without quit")


if __name__ == "__main__":
    # Keep ordinary method print statements off the line-oriented protocol.
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        serve(output)
