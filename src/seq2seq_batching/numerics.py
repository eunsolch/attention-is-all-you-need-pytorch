"""How far two calculations of the same thing may differ. The limits were fixed before the first comparison and are never raised.

The measure for hidden values and logits is the relative error of each token's vector: the length of the difference, divided by
the length of the reference. For a gradient or an update of the weights, it is the same for all numbers together.

Where the numbers come from: a float32 result is rounded with a relative error of up to 6e-8. A sum over about 1,000 products
collects sqrt(1,000) of them, about 2e-6, and the 15 parts of six layers collect sqrt(15) of these: 7e-6, rounded up to 1e-5.
float64 rounds 2**29 times finer, so 1e-13 leaves some room there. A gradient passes through the model twice and may differ by
ten times as much.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

import torch

OUTPUT = {torch.float64: 1e-13, torch.float32: 1e-5}
GRADIENT = {torch.float64: 1e-12, torch.float32: 1e-4}


def relative_error(found: torch.Tensor, reference: torch.Tensor) -> float:
    """The largest relative error of all vectors along the last dimension."""
    if found.shape != reference.shape:
        raise ValueError(f"shapes differ: {tuple(found.shape)} and {tuple(reference.shape)}")
    found, reference = found.detach().cpu().double(), reference.detach().cpu().double()
    error = (found - reference).norm(dim=-1) / reference.norm(dim=-1).clamp_min(1e-300)
    return error.max().item() if error.isfinite().all() else math.inf  # a comparison with NaN is never true, and would hide it


def together(tensors: Iterable[torch.Tensor]) -> torch.Tensor:
    """All numbers as one vector, for the relative error of a whole gradient."""
    return torch.cat([t.detach().cpu().double().flatten() for t in tensors])
