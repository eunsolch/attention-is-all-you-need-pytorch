"""How much a batch costs, calculated from the lengths alone. These are counts and not measurements of time or memory."""
from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np


def attention_work(pairs, source, target, layers: tuple[int, int] = (3, 3)):
    """Comparisons of a query with a key, per head: B S² in each encoder layer, B T² + B S T in each decoder layer.

    Every padded place counts, because dense attention calculates it before the mask removes it.
    """
    encoder, decoder = layers
    return pairs * (encoder * source**2 + decoder * (target**2 + source * target))


class Work(NamedTuple):
    pairs: int
    batches: int
    real_source: int
    real_target: int
    padded_source: int  # all places, with the real ones
    padded_target: int
    attention: int
    largest_batch: int  # places for source and target
    largest_target: int
    largest_attention: int
    shapes: int  # different (pairs, source, target)

    @property
    def padding(self) -> float:
        """Share of all places that hold only padding."""
        return 1 - (self.real_source + self.real_target) / (self.padded_source + self.padded_target)


def work(batches: Sequence[np.ndarray], source: np.ndarray, target: np.ndarray, layers: tuple[int, int] = (3, 3)) -> Work:
    """The sum over all batches. ``source`` and ``target`` are the lengths of all pairs, and a batch holds their numbers."""
    shape = np.array([(len(b), source[b].max(), target[b].max()) for b in batches], dtype=np.int64)
    pairs, s, t = shape.T
    attention = attention_work(pairs, s, t, layers)
    return Work(
        pairs=int(pairs.sum()), batches=len(batches), real_source=int(sum(int(source[b].sum()) for b in batches)), real_target=int(sum(int(target[b].sum()) for b in batches)),
        padded_source=int((pairs * s).sum()), padded_target=int((pairs * t).sum()), attention=int(attention.sum()),
        largest_batch=int((pairs * (s + t)).max()), largest_target=int((pairs * t).max()), largest_attention=int(attention.max()), shapes=len({tuple(x) for x in shape.tolist()}))
