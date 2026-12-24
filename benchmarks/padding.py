"""Padding and attention work of all strategies over the whole training part. Calculated from the sentence lengths, nothing is measured.

    python -m benchmarks.padding --out docs/results      # some seconds, always the same result
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from seq2seq_batching.batching import GROUP, Strategy, size_class, update_groups
from seq2seq_batching.work import Work, attention_work, work

from . import plan

EPOCHS, SEED = 5, 0
GROUP_SIZES = (128, 256, 512, 1024, 2048)
SORT_KEYS: dict[str, Callable] = {"longer side": np.maximum, "source + target": np.add, "target": lambda s, t: t, "source": lambda s, t: s}


def summary(found: Work, pairs: int) -> dict:
    return {**found._asdict(), "padding": round(found.padding, 6), "attention_per_pair": round(found.attention / pairs, 2), "pairs_per_batch": round(found.pairs / found.batches, 2)}


def whole(strategy: Strategy, lengths: plan.Lengths, group: int = GROUP, epochs: int = EPOCHS) -> dict:
    """All pairs in several epochs, as they are divided in training."""
    batches = [b for epoch in range(1, epochs + 1) for g in update_groups(len(lengths.source), SEED, epoch, group) for b in strategy.divide(g, *lengths)]
    return summary(work(batches, *lengths), epochs * len(lengths.source))


def other_order(strategy: Strategy, lengths: plan.Lengths, key: Callable) -> dict:
    """The same strategy, if it sorted by something else: every group arrives already sorted, and the lengths used for sorting are all equal."""
    batches = []
    for g in update_groups(len(lengths.source), SEED, 1):
        g = g[np.argsort(-key(lengths.source[g], lengths.target[g]), kind="stable")]
        if strategy.kind == "length":
            batches += [g[i : i + strategy.pairs] for i in range(0, len(g), strategy.pairs)]
            continue
        start, s, t = 0, 0, 0
        for i, pair in enumerate(g):
            longer = max(s, int(lengths.source[pair])), max(t, int(lengths.target[pair]))
            if i > start and not strategy.fits(i - start + 1, *longer):
                batches.append(g[start:i])
                start, longer = i, (int(lengths.source[pair]), int(lengths.target[pair]))
            s, t = longer
        batches.append(g[start:])
    return summary(work(batches, *lengths), len(lengths.source))


def new_shapes(strategy: Strategy, lengths: plan.Lengths, epochs: int = 20) -> dict:
    """How many batches have a shape that did not occur before. PyTorch prepares each new shape for the Apple GPU once."""
    seen, new, batches = set(), [], 0
    for epoch in range(1, epochs + 1):
        before = len(seen)
        for g in update_groups(len(lengths.source), SEED, epoch):
            for b in strategy.divide(g, *lengths):
                seen.add((len(b), int(lengths.source[b].max()), int(lengths.target[b].max())))
                batches += 1
        new.append(len(seen) - before)
    return {"batches": batches, "new_in_each_epoch": new}


def analyse(lengths: plan.Lengths) -> dict:
    source, target = lengths
    limit = 9 * 128 * 128 * 8  # attention work of 8 pairs of the greatest length
    return {
        "pairs": len(source), "real_tokens": int(source.sum() + target.sum()), "attention_without_padding": int(attention_work(1, source, target).sum()), "epochs": EPOCHS,
        "classes": {str(n): {kind: whole(s, lengths) for kind, s in size_class(n).items()} for n in plan.CLASSES},
        "group_sizes": {str(g): {kind: whole(size_class(32)[kind], lengths, g, 1) for kind in plan.KINDS} for g in GROUP_SIZES},
        "sort_keys": {name: {kind: other_order(size_class(32)[kind], lengths, key) for kind in ("length", "budget")} for name, key in SORT_KEYS.items()},
        "attention_limit": {"limit": limit, **{name: whole(Strategy("budget", budget=8192, attention=a), lengths, epochs=1) for name, a in (("without", None), ("with", limit))}},
        "new_shapes": {str(n): {kind: new_shapes(s, lengths) for kind, s in size_class(n).items()} for n in plan.CLASSES}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "padding.json").write_text(json.dumps(analyse(plan.lengths()), indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
