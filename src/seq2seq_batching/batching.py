"""Three ways to divide the same sentence pairs into batches.

One update of the weights always uses one group of pairs (512 in this project). A strategy only decides how the group is
divided into batches that are calculated one after the other. So all strategies see the same pairs in every update.

    random    fixed number of pairs, in the random order of the group
    length    sorted by the longer side, then a fixed number of pairs
    budget    sorted in the same way, then as many pairs as fit into a budget of padded tokens, but at most 128
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from .config import PAD
from .work import attention_work

GROUP = 512
MOST_PAIRS = 128


def update_groups(count: int, seed: int, epoch: int, size: int = GROUP) -> list[np.ndarray]:
    """All pairs once, in an order that depends only on seed and epoch. The last group holds what is left."""
    order = np.random.default_rng((seed, epoch)).permutation(count)
    return [order[i : i + size] for i in range(0, count, size)]


def _pieces(group: np.ndarray, size: int) -> list[np.ndarray]:
    return [group[i : i + size] for i in range(0, len(group), size)]


def by_length(group: np.ndarray, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Longest first. Pairs of equal length keep the random order of the group."""
    return group[np.argsort(-np.maximum(source[group], target[group]), kind="stable")]


@dataclass(frozen=True)
class Strategy:
    """``pairs`` for a fixed number, ``budget`` for a limit of pairs x (longest source + longest target).

    A target token costs more memory than a source token, because it has an output value for every word of the vocabulary. So
    the padded target tokens of a batch may fill at most half of the budget. ``most_pairs`` limits batches of short sentences:
    with a budget of 16,384 tokens it ends more than half of the batches. ``attention`` is an optional further limit, for the
    work of ``work.attention_work``. A budget alone does not limit that work: it still grows with the length of the sentences.
    """

    kind: str
    pairs: int | None = None
    budget: int | None = None
    most_pairs: int = MOST_PAIRS
    attention: int | None = None
    layers: tuple[int, int] = (3, 3)

    def __post_init__(self):
        if self.kind in ("random", "length"):
            if self.budget is not None or self.attention is not None or not self.pairs or self.pairs < 1:
                raise ValueError(f"{self.kind} needs pairs, and nothing else")
        elif self.kind == "budget":
            if self.pairs is not None or not self.budget or self.budget < 2 or self.most_pairs < 1 or (self.attention is not None and self.attention < 1):
                raise ValueError("budget needs a budget of at least 2 tokens, and limits above 0")
        else:
            raise ValueError(f"unknown strategy {self.kind!r}")

    @property
    def name(self) -> str:
        return f"{self.kind}-{self.pairs or self.budget}"

    def fits(self, pairs: int, source: int, target: int) -> bool:
        return (pairs <= self.most_pairs and pairs * (source + target) <= self.budget and 2 * pairs * target <= self.budget
                and (self.attention is None or attention_work(pairs, source, target, self.layers) <= self.attention))

    def divide(self, group: np.ndarray, source: np.ndarray, target: np.ndarray) -> list[np.ndarray]:
        """The batches of one group. Every pair is in exactly one of them.

        A single pair that is longer than the budget gets a batch of its own. It is never dropped or cut.
        """
        if self.kind == "random":
            return _pieces(group, self.pairs)
        group = by_length(group, source, target)
        if self.kind == "length":
            return _pieces(group, self.pairs)
        found, start, longest = [], 0, (0, 0)
        for i, pair in enumerate(group):
            longer = max(longest[0], int(source[pair])), max(longest[1], int(target[pair]))
            if i > start and not self.fits(i - start + 1, *longer):
                found.append(group[start:i])
                start, longer = i, (int(source[pair]), int(target[pair]))
            longest = longer
        return [*found, group[start:]] if len(group) else []


def size_class(pairs: int, longest: int = 128) -> dict[str, Strategy]:
    """The three strategies with the same largest possible batch: ``pairs`` rows with ``longest`` source and target tokens."""
    return {"random": Strategy("random", pairs=pairs), "length": Strategy("length", pairs=pairs), "budget": Strategy("budget", budget=2 * pairs * longest)}


def pad(rows: Sequence[np.ndarray]) -> torch.Tensor:
    """Rows of different length as one tensor, filled up on the right."""
    if not len(rows) or any(not len(row) or (np.asarray(row) == PAD).any() for row in rows):
        raise ValueError("every row needs at least one token, and none of them may be the padding token")
    filled = np.full((len(rows), max(map(len, rows))), PAD, dtype=np.int64)
    for place, row in zip(filled, rows):
        place[: len(row)] = row
    return torch.from_numpy(filled)
