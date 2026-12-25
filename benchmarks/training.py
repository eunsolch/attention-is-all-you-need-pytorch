"""Collect the raw results of the trainings, and calculate what docs/protocol.md asks for.

    python -m benchmarks.training --out docs/results      # copies numbers from the local data folder, no text and no weights
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from seq2seq_batching import corpus
from seq2seq_batching.train import SEEDS, fastest_class, updates

COLUMNS = {"arm": str, "epoch": int, "turn": int, "position": int, "group": int, "update": int, "seconds": float, "dividing_seconds": float, "batches": int, "tokens": int, "loss": float, "gradient": float,
           "rate": float, "thermal": int, "reserved_mb": int, "cleaned": int}
SMALLEST_EFFECT = 1.02


def write_updates(runs: dict[int, list[dict]], path: Path) -> None:
    """Every update of every final training, in the order in which they were calculated."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["repeat", *COLUMNS])
        for seed, rows in runs.items():
            writer.writerows([seed, *(f"{r[c]:.7g}" if COLUMNS[c] is float else r[c] for c in COLUMNS)] for r in rows)


def read_updates(path: Path) -> dict[int, list[dict]]:
    found: dict[int, list[dict]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            found.setdefault(int(row["repeat"]), []).append({c: kind(row[c]) for c, kind in COLUMNS.items()})
    return found


def collect(source: Path, out: Path) -> None:
    speed, rates = (json.loads((source / name / "run.json").read_text(encoding="utf-8")) for name in ("speed", "rates"))
    rows = updates(source / "speed")
    pilot = {"speed": {"settings": speed["settings"], "starts": speed["starts"], "seconds": {arm["name"]: [round(r["seconds"], 4) for r in rows if r["arm"] == arm["name"]] for arm in speed["settings"]["arms"]},
                       "fastest_class": fastest_class(rows)}, "rates": rates}
    out.mkdir(parents=True, exist_ok=True)
    (out / "pilot.json").write_text(json.dumps(pilot, indent=1) + "\n", encoding="utf-8")
    folders = {seed: source / f"final-{seed}" for seed in SEEDS}
    if all((f / "run.json").exists() for f in folders.values()):
        write_updates({seed: updates(f) for seed, f in folders.items()}, out / "updates.csv")
        (out / "training.json").write_text(json.dumps([json.loads((f / "run.json").read_text(encoding="utf-8")) for f in folders.values()], indent=1) + "\n", encoding="utf-8")
    if (source / "test.json").exists():
        (out / "test.json").write_text((source / "test.json").read_text(encoding="utf-8"), encoding="utf-8")


def by_turn(rows: list[dict]) -> dict[tuple[int, int], dict[str, float]]:
    """{(epoch, turn): {arm: seconds of the median update}}. In a turn, all arms calculate the same updates one after the other."""
    found: dict = {}
    for r in rows:
        found.setdefault((r["epoch"], r["turn"]), {}).setdefault(r["arm"], []).append(r["seconds"])
    return {turn: {arm: statistics.median(s) for arm, s in arms.items()} for turn, arms in found.items()}


def time_ratios(runs: dict[int, list[dict]], slow: str, fast: str) -> dict:
    """How many times faster ``fast`` was, from neighbouring turns: the median of each repeat, and what all repeats say together."""
    repeats = {seed: [arms[slow] / arms[fast] for arms in by_turn(rows).values()] for seed, rows in runs.items() if {slow, fast} <= {r["arm"] for r in rows}}
    medians = [statistics.median(r) for r in repeats.values()]
    verdict = "faster" if min(medians) > SMALLEST_EFFECT else "slower" if max(medians) < 1 / SMALLEST_EFFECT else "no clear difference"
    return {"ratio": statistics.median(medians), "lowest": min(medians), "highest": max(medians), "turns": sum(map(len, repeats.values())), "lowest_turn": min(map(min, repeats.values())),
            "highest_turn": max(map(max, repeats.values())), "verdict": verdict}


def best_losses(records: list[dict]) -> dict[int, dict[str, float]]:
    """{repeat: {arm: lowest validation loss}}"""
    return {r["settings"]["seed"]: {arm: min(e["validation"][arm]["loss"] for e in r["epochs"]) for arm in r["best_epoch"]} for r in records}


def quality(records: list[dict], arm: str) -> dict:
    """The rule of the protocol: better or worse only if all repeats agree, and each differs by more than chance alone did."""
    losses = best_losses(records)
    chance = abs(losses[0]["random-again"] - losses[0]["random"])
    differences = [losses[seed][arm] - losses[seed]["random"] for seed in losses]
    agree = all(d < 0 for d in differences) or all(d > 0 for d in differences)
    verdict = "no clear difference" if not agree or min(map(abs, differences)) <= chance else "better" if differences[0] < 0 else "worse"
    return {"differences": differences, "chance": chance, "verdict": verdict}


def twins_apart(records: list[dict], last: int = 10) -> float:
    """The largest difference that dropout alone made in one of the last epochs. In the best epoch it can be small by chance."""
    epochs = next(r for r in records if "random-again" in r["best_epoch"])["epochs"][-last:]
    return max(abs(e["validation"]["random-again"]["loss"] - e["validation"]["random"]["loss"]) for e in epochs)


def update_hours(rows: list[dict], arm: str) -> float:
    """Time of all updates of one arm, without validation and without the turns of the others."""
    return sum(r["seconds"] for r in rows if r["arm"] == arm) / 3600


def hours_to_loss(record: dict, rows: list[dict], arm: str, loss: float) -> float | None:
    """Update time until the end of the first epoch with at most this validation loss."""
    for e in record["epochs"]:
        if e["validation"][arm]["loss"] <= loss:
            return sum(r["seconds"] for r in rows if r["arm"] == arm and r["epoch"] <= e["epoch"]) / 3600
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    collect(corpus.data_folder() / "runs", parser.parse_args().out)


if __name__ == "__main__":
    main()
