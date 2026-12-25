"""Train the same Transformer with different ways of forming batches, side by side. docs/protocol.md has the rules.

    python -m seq2seq_batching.train speed       # which batch size is fastest for random batches, about 15 minutes
    python -m seq2seq_batching.train rates       # three learning rates on validation data, about an hour
    python -m seq2seq_batching.train final       # all strategies, three repeats, about 8 hours on an Apple M2

An interrupted run continues with the same command and loses at most one epoch. The test part is never read here.

All arms of one run live in one process and take turns after some updates, in changing order. A laptop without a fan gets slower
when it is warm; in this way the heat of one hour meets all arms alike. In every update, all arms see the same group of pairs.
"""
from __future__ import annotations

import argparse
import fcntl
import itertools
import json
import math
import os
import pickle
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import corpus, evaluate, machine
from .batching import Strategy, pad, size_class, update_groups
from .config import TransformerConfig
from .devices import reserved, return_free_memory, synchronize
from .loss import accumulate
from .model import Transformer
from .prepare import Part, prepared_folder

REST_SECONDS = 60


@dataclass(frozen=True)
class Arm:
    """One of the trainings that are compared. Arms of a run start with the same weights and differ only in these settings."""

    name: str
    strategy: Strategy
    learning_rate: float
    dropout_seed: int = 0


@dataclass(frozen=True)
class Settings:
    seed: int
    epochs: int
    arms: tuple[Arm, ...]
    warmup: int = 400  # updates
    smoothing: float = 0.1
    largest_gradient: float = 1.0
    turns: int = 4  # in each epoch
    model: TransformerConfig = TransformerConfig()
    device: str = "mps"


def learning_rate(update: int, highest: float, warmup: int) -> float:
    """A straight rise, then a fall with the square root of the number of updates, as in the paper. ``update`` starts at 1."""
    return highest * min(update / warmup, math.sqrt(warmup / update))


def order_of_turns(arms: int, turn: int) -> tuple[int, ...]:
    """Every possible order of the arms in turn, so that no arm is always first or always follows the same one."""
    orders = list(itertools.permutations(range(arms)))
    return orders[turn * (1 if len(orders) <= 6 else 7) % len(orders)]


class _Dropout:
    """The state of the random numbers of one arm, because all arms share the generator of the device."""

    def __init__(self, device: str, seed: int):
        self.source = {"mps": torch.mps, "cuda": torch.cuda}.get(device, torch)
        self.source.manual_seed(seed)
        self.state = self.source.get_rng_state()

    def __enter__(self):
        self.source.set_rng_state(self.state)

    def __exit__(self, *_):
        self.state = self.source.get_rng_state()


class Training:
    """Model, optimizer and random numbers of one arm."""

    def __init__(self, arm: Arm, settings: Settings):
        torch.manual_seed(settings.seed)
        self.arm, self.settings, self.updates = arm, settings, 0
        self.model = Transformer(settings.model).to(settings.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=arm.learning_rate, betas=(0.9, 0.98), eps=1e-9)
        self.dropout = _Dropout(settings.device, 1000 * (settings.seed + 1) + arm.dropout_seed)

    def update(self, part: Part, group: np.ndarray) -> dict:
        """One step of the optimizer with all pairs of the group."""
        s, device = self.settings, self.settings.device
        self.updates += 1
        rate = learning_rate(self.updates, self.arm.learning_rate, s.warmup)
        for parameters in self.optimizer.param_groups:
            parameters["lr"] = rate
        tokens = int(part.target_lengths[group].sum())
        synchronize(device)
        started = time.perf_counter()
        batches = self.arm.strategy.divide(group, part.source_lengths, part.target_lengths)
        divided = time.perf_counter()
        self.optimizer.zero_grad(set_to_none=True)
        tensors = ((pad([part.source[i] for i in b]).to(device), pad([part.target[i] for i in b]).to(device)) for b in batches)
        cleaned: list[bool] = []
        highest = [0]

        def after_batch() -> None:
            highest[0] = max(highest[0], reserved(device) or 0)
            cleaned.append(return_free_memory(device))

        loss = accumulate(self.model, tensors, tokens, s.smoothing, after_batch)
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), s.largest_gradient)
        self.optimizer.step()
        loss, norm = loss.item(), norm.item()
        synchronize(device)
        finished = time.perf_counter()
        if not math.isfinite(loss) or not math.isfinite(norm):
            raise FloatingPointError(f"{self.arm.name}, update {self.updates}: loss {loss}, gradient {norm}")
        return {"arm": self.arm.name, "update": self.updates, "seconds": round(finished - started, 6), "dividing_seconds": round(divided - started, 6), "batches": len(batches),
                "tokens": tokens + int(part.source_lengths[group].sum()), "loss": loss, "gradient": norm, "rate": rate, "thermal": machine.thermal_state(), "reserved_mb": round(highest[0] / 2**20), "cleaned": sum(cleaned)}

    def state(self) -> dict:
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(), "dropout": self.dropout.state, "updates": self.updates}

    def load(self, state: dict) -> None:
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.dropout.state, self.updates = state["dropout"].cpu(), state["updates"]


def _wait_for_power() -> None:
    while machine.on_mains() is False:
        print("waiting for mains power", file=sys.stderr, flush=True)
        time.sleep(REST_SECONDS)


def _write(path: Path, save, keep: Path | None = None) -> None:
    """All or nothing: an interruption while writing leaves the old file. ``keep`` is a place for the old file afterwards."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    save(temporary)
    with temporary.open("rb") as f:  # really on the disk before it replaces something, even if the whole computer stops
        fcntl.fcntl(f, fcntl.F_FULLFSYNC) if hasattr(fcntl, "F_FULLFSYNC") else os.fsync(f.fileno())
    if keep and path.exists():
        path.replace(keep)
    temporary.replace(path)


def _newest_checkpoint(*places: Path) -> dict | None:
    """The first of these files that can be read. The second one is an epoch older."""
    found = [p for p in places if p.exists()]
    for path in found:
        try:
            return torch.load(path, weights_only=True, map_location="cpu")
        except (RuntimeError, EOFError, OSError, pickle.UnpicklingError) as exc:
            print(f"{path.name} cannot be read: {type(exc).__name__}", file=sys.stderr, flush=True)
    if found:
        raise RuntimeError(f"no checkpoint in {places[0].parent.name} can be read")
    return None


def _facts(settings: Settings) -> dict:
    return json.loads(json.dumps(asdict(settings)))


def run(settings: Settings, part: Part, validation: Part, folder: Path, after_epoch=None) -> dict:
    """All arms of one run. Writes every update, the best weights of each arm by validation loss, and ``run.json`` at the end."""
    facts, finished, commit = _facts(settings), folder / "run.json", machine.commit()
    checkpoint, older = folder / "last.pt", folder / "last-1.pt"
    if finished.exists():
        result = json.loads(finished.read_text(encoding="utf-8"))
        if result["settings"] != facts:
            raise ValueError(f"{folder.name} contains a run with other settings")
        return result
    folder.mkdir(parents=True, exist_ok=True)
    trainings = [Training(arm, settings) for arm in settings.arms]
    epochs: list[dict] = []
    starts: list[dict] = []
    if saved := _newest_checkpoint(checkpoint, older):
        record = json.loads(saved["record"])
        if record["settings"] != facts:
            raise ValueError(f"{folder.name} contains a run with other settings")
        epochs, starts = record["epochs"], record["starts"]
        for training in trainings:
            training.load(saved["arms"][training.arm.name])
    starts.append({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": commit, "after_epoch": len(epochs), "environment": machine.environment()})
    for epoch in range(len(epochs) + 1, settings.epochs + 1):
        groups, rows, began = update_groups(len(part), settings.seed, epoch), [], time.perf_counter()
        for turn, chosen in enumerate(np.array_split(np.arange(len(groups)), settings.turns)):
            for position, number in enumerate(order_of_turns(len(trainings), (epoch - 1) * settings.turns + turn)):
                training = trainings[number]
                _wait_for_power()
                if settings.device == "mps":
                    torch.mps.empty_cache()  # no arm starts with the memory that another one has left behind
                training.model.train()
                with training.dropout:
                    rows += [{"epoch": epoch, "turn": turn, "position": position, "group": int(i), **training.update(part, groups[i])} for i in chosen]
        found = {}
        for training in trainings:
            scores = found[training.arm.name] = evaluate.summary(evaluate.pair_scores(training.model, validation))
            if scores["loss"] < min((e["validation"][training.arm.name]["loss"] for e in epochs), default=math.inf):
                _write(folder / f"best-{training.arm.name}.pt", lambda path, t=training: torch.save(t.model.state_dict(), path))
        epochs.append({"epoch": epoch, "validation": found, "seconds": round(time.perf_counter() - began, 1)})
        _write(folder / f"updates-{epoch:02}.jsonl", lambda path, r=rows: path.write_text("".join(json.dumps(x) + "\n" for x in r), encoding="utf-8"))
        record = json.dumps({"settings": facts, "epochs": epochs, "starts": starts})
        _write(checkpoint, lambda path, r=record: torch.save({"record": r, "arms": {t.arm.name: t.state() for t in trainings}}, path), keep=older)
        print(f"{folder.name} epoch {epoch}: " + ", ".join(f"{name} {f['loss']:.4f}" for name, f in found.items()) + f" ({epochs[-1]['seconds']:.0f} s, thermal {machine.thermal_state()})", flush=True)
        if after_epoch:
            after_epoch(epoch)
    result = {"settings": facts, "parameters": sum(p.numel() for p in trainings[0].model.parameters()), "training_pairs": len(part), "validation_pairs": len(validation), "starts": starts, "epochs": epochs,
              "best_epoch": {arm.name: min(epochs, key=lambda e: e["validation"][arm.name]["loss"])["epoch"] for arm in settings.arms}}
    _write(finished, lambda path: path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8"))
    checkpoint.unlink()
    older.unlink(missing_ok=True)
    return result


def updates(folder: Path) -> list[dict]:
    """Every update of a run, in the order in which they were calculated."""
    return [json.loads(line) for path in sorted(folder.glob("updates-*.jsonl")) for line in path.read_text(encoding="utf-8").splitlines()]


# The pilot runs use another seed than the final ones.
PILOT_SEED, SEEDS = 100, (0, 1, 2)
CLASSES, RATES = (16, 32, 64), (5e-4, 1e-3, 2e-3)


def speed_settings(device: str = "mps") -> Settings:
    return Settings(PILOT_SEED, 1, tuple(Arm(f"random-{n}", size_class(n)["random"], 1e-3) for n in CLASSES), device=device)


def rate_settings(pairs: int, device: str = "mps", epochs: int = 12) -> Settings:
    return Settings(PILOT_SEED, epochs, tuple(Arm(f"rate-{rate:g}", size_class(pairs)["budget"], rate) for rate in RATES), device=device)


def fastest_class(rows: list[dict]) -> int:
    """The class in which random batches need the least time for the median update. So the baseline is not weakened."""
    seconds = {n: [r["seconds"] for r in rows if r["arm"] == f"random-{n}"] for n in CLASSES}
    if not all(seconds.values()):
        raise ValueError("the speed run has not ended: python -m seq2seq_batching.train speed")
    return min(CLASSES, key=lambda n: float(np.median(seconds[n])))


def chosen_rate(result: dict) -> tuple[float, int]:
    """The rate with the lowest validation loss, and the number of epochs for the final runs: four more than it needed, at most 20.

    If the loss was still falling in the last epoch of the pilot, nobody knows how many it needs. Then it is 20.
    """
    best = min(RATES, key=lambda rate: min(e["validation"][f"rate-{rate:g}"]["loss"] for e in result["epochs"]))
    needed = result["best_epoch"][f"rate-{best:g}"]
    return best, 20 if needed == len(result["epochs"]) else min(20, needed + 4)


def final_settings(pairs: int, rate: float, epochs: int, device: str = "mps") -> list[Settings]:
    """Three repeats. The first one has a fourth arm: random batches again, with other dropout. It shows how much chance alone does."""
    arms = tuple(Arm(kind, strategy, rate) for kind, strategy in size_class(pairs).items())
    again = Arm("random-again", size_class(pairs)["random"], rate, dropout_seed=1)
    return [Settings(seed, epochs, (*arms, again) if seed == SEEDS[0] else arms, device=device) for seed in SEEDS]


def pilot_choice(runs: Path) -> tuple[int, float, int]:
    """Batch size, learning rate and epochs, calculated from the pilot runs by the rules above."""
    pairs = fastest_class(updates(runs / "speed"))
    return pairs, *chosen_rate(json.loads((runs / "rates" / "run.json").read_text(encoding="utf-8")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("speed", "rates", "final"))
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    folder, runs = prepared_folder(), corpus.data_folder() / "runs"
    part, validation = Part.load(folder / "train.npz"), Part.load(folder / "validation.npz")
    if args.what == "speed":
        run(speed_settings(args.device), part, validation, runs / "speed")
        print("fastest class for random batches:", fastest_class(updates(runs / "speed")))
    elif args.what == "rates":
        print("learning rate and epochs:", *chosen_rate(run(rate_settings(fastest_class(updates(runs / "speed")), args.device), part, validation, runs / "rates")))
    else:
        for settings in final_settings(*pilot_choice(runs), args.device):
            run(settings, part, validation, runs / f"final-{settings.seed}")


if __name__ == "__main__":
    main()
