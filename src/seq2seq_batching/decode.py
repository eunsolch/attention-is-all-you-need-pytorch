"""Translate step by step: always the most likely next token, until <eos>."""
from __future__ import annotations

import torch

from .config import BOS, EOS, PAD
from .model import Transformer


@torch.inference_mode()
def greedy(model: Transformer, source: torch.Tensor, most_tokens: int | None = None) -> list[list[int]]:
    """The tokens of each translation, without <bos> and <eos>. ``source`` is padded on the right and ends with <eos> in each row.

    The whole target is calculated again for each new token. A cache would avoid that, but this project is not about it.
    """
    if model.training:
        raise ValueError("call model.eval() first: dropout would change the translation")
    if most_tokens is not None and not 1 <= most_tokens <= model.config.max_length:
        raise ValueError(f"between 1 and {model.config.max_length} tokens are possible, not {most_tokens}")
    allowed = 2 * (source != PAD).sum(1) + 10 if most_tokens is None else torch.full((source.size(0),), most_tokens, device=source.device)
    allowed = allowed.clamp(max=model.config.max_length)  # for each row by itself, so that the other rows of a batch change nothing
    memory = model.encode(source)
    target = torch.full((source.size(0), 1), BOS, device=source.device)
    finished = torch.zeros(source.size(0), dtype=torch.bool, device=source.device)
    for step in range(1, int(allowed.max()) + 1):
        logits = model.output(model.decode(target, memory, source)[:, -1])
        logits[:, [PAD, BOS]] = float("-inf")  # neither can stand inside a sentence
        chosen = logits.argmax(-1).masked_fill(finished, PAD)
        target = torch.cat((target, chosen[:, None]), dim=1)
        finished |= (chosen == EOS) | (allowed <= step)
        if finished.all():
            break
    return [[t for t in row if t not in (PAD, EOS)] for row in target[:, 1:].tolist()]
