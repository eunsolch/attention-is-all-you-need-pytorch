"""What is measured, on which pairs, and in which order. docs/protocol.md explains the choices."""
from __future__ import annotations

import itertools
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from seq2seq_batching.batching import GROUP, Strategy, pad, size_class
from seq2seq_batching.config import BOS, EOS, SPECIAL_TOKENS, TransformerConfig
from seq2seq_batching.model import Transformer

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
MODEL = TransformerConfig()
CLASSES, KINDS, DEVICES = (16, 32, 64), ("random", "length", "budget"), ("cpu", "mps")
LABELS = {"random": "Random", "length": "Length-aware", "budget": "Token budget"}
DEVICE_LABELS = {"cpu": "CPU", "mps": "Apple GPU", "cuda": "NVIDIA GPU"}
THREADS, ROUNDS, REPEATS, UPDATES = 4, 6, 3, 4
RATE = 1e-4


class Lengths(NamedTuple):
    source: np.ndarray
    target: np.ndarray


class Workload(NamedTuple):
    """Pairs with random words and the lengths of real training pairs. The time does not depend on the words."""

    source: list[np.ndarray]
    target: list[np.ndarray]
    lengths: Lengths
    groups: list[np.ndarray]


def lengths(path: Path = RESULTS / "lengths.npz") -> Lengths:
    """Source and target length of every training pair. Only these numbers are published, not the sentences."""
    with np.load(path, allow_pickle=False) as f:
        return Lengths(f["source"].astype(np.int64), f["target"].astype(np.int64))


def workload(number: int, everything: Lengths, updates: int = UPDATES, group: int = GROUP) -> Workload:
    """The pairs of round ``number``: other ones in each round, but the same for every strategy. -1 is the warm-up."""
    rng = np.random.default_rng((2026, number + 1))
    chosen = rng.choice(len(everything.source), updates * group, replace=False)
    found = Lengths(everything.source[chosen], everything.target[chosen])
    first = len(SPECIAL_TOKENS)
    source = [np.array([*rng.integers(first, MODEL.vocab_size, n - 1), EOS]) for n in found.source]
    target = [np.array([BOS, *rng.integers(first, MODEL.vocab_size, n - 1), EOS]) for n in found.target]
    return Workload(source, target, found, list(np.arange(updates * group).reshape(updates, group)))


def strategy(pairs: int, kind: str) -> Strategy:
    return size_class(pairs)[kind]


def cells(number: int) -> list[tuple[int, str]]:
    """All cells of a round. The three strategies of a class follow each other, and six rounds contain each of their orders once."""
    orders, classes = list(itertools.permutations(KINDS)), CLASSES[number % 3 :] + CLASSES[: number % 3]
    return [(pairs, kind) for pairs in classes for kind in orders[(number + 2 * CLASSES.index(pairs)) % 6]]


def tensors(work: Workload, batch: np.ndarray, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    return pad([work.source[i] for i in batch]).to(device), pad([work.target[i] for i in batch]).to(device)


def new_training(device: str) -> tuple[Transformer, torch.optim.Optimizer]:
    torch.manual_seed(0)
    model = Transformer(MODEL).to(device).train()
    return model, torch.optim.Adam(model.parameters(), lr=RATE, betas=(0.9, 0.98), eps=1e-9)
