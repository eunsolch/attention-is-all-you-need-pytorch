"""Loss per real target token, and one update of the weights from several batches.

The mean of the batch means is not the mean of all tokens: a batch with few words would count as much as a full one. So every
batch adds its sum of losses, divided by the number of real target tokens of the whole group. Then the gradient does not depend
on how the group was divided, apart from rounding.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
import torch.nn.functional as F
from torch import nn

from .config import PAD


def loss_sum(logits: torch.Tensor, expected: torch.Tensor, smoothing: float = 0.0) -> torch.Tensor:
    """Sum of the losses of all real tokens. Padding adds nothing."""
    return F.cross_entropy(logits.flatten(0, 1), expected.flatten(), ignore_index=PAD, reduction="sum", label_smoothing=smoothing)


def teacher_forcing(target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """What the decoder reads (<bos> and the tokens), and what it has to say at each place (the tokens and <eos>)."""
    return target[:, :-1], target[:, 1:]


def accumulate(model: nn.Module, batches: Iterable[tuple[torch.Tensor, torch.Tensor]], tokens: int, smoothing: float = 0.0, after_batch: Callable[[], object] = lambda: None) -> torch.Tensor:
    """Adds the gradient of the mean loss over ``tokens`` real target tokens, batch by batch, and returns that loss."""
    total = None
    for source, target in batches:
        given, expected = teacher_forcing(target)
        loss = loss_sum(model(source, given), expected, smoothing) / tokens
        loss.backward()
        total = loss.detach() if total is None else total + loss.detach()
        del loss
        after_batch()
    if total is None:
        raise ValueError("a group without batches has no loss")
    return total
