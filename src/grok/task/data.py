"""Trusted inputs for modular addition. Keep this module outside the editable files."""

import random

import torch


def split(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return CPU training inputs, training labels, validation inputs and validation labels.

    Follow the ordered pairs, marker token, Python shuffle and floor split at
    https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/transformers.py#L437-L452
    """
    modulus = 113
    pairs = [(a, b, modulus) for a in range(modulus) for b in range(modulus)]
    # A private generator reproduces the shuffle without affecting other seed streams.
    # https://docs.python.org/3/library/random.html#random.Random
    random.Random(seed).shuffle(pairs)
    boundary = int(0.3 * len(pairs))

    def tensors(rows):
        # Separate allocations prevent a training tensor from aliasing validation storage.
        inputs = torch.tensor(rows, dtype=torch.long, device="cpu")
        labels = (inputs[:, 0] + inputs[:, 1]).remainder(modulus)
        return inputs, labels

    return (*tensors(pairs[:boundary]), *tensors(pairs[boundary:]))
