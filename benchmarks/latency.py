"""Time of a training update with every strategy, as described in docs/protocol.md.

    python -m benchmarks.latency --out artifacts/my-mac

Needs mains power and a Mac that does nothing else, for about an hour and a half on an Apple M2. The corpus is not needed: the
sentence lengths in docs/results are enough. Each measurement is written to the file at once, and rejected ones stay there.
After an interruption the same command continues with what is missing.
"""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

import torch

from seq2seq_batching import machine
from seq2seq_batching.batching import Strategy
from seq2seq_batching.devices import return_free_memory, synchronize
from seq2seq_batching.loss import loss_sum, teacher_forcing
from seq2seq_batching.work import work

from . import plan
from .conditions import Conditions, cpu_times, no_rule_for, problems, read_conditions, share

REST_SECONDS, ATTEMPTS = 20, 4


def train_step(model, optimizer, batches: Iterable[tuple[torch.Tensor, torch.Tensor]], tokens: int, wait=lambda: None, after_batch=lambda: False) -> dict[str, float]:
    """One update from several batches, and the milliseconds of its parts.

    A GPU works on while Python continues, so the parts are only right if ``wait`` waits for the device after each of them.
    That costs time itself. Without it only the time of the whole update counts, which always ends with waiting.
    ``after_batch`` returns free memory to the system if necessary. ``cleaned`` counts how often, and ``cleaning`` is its time.
    """
    spent, total, cleaned = dict.fromkeys(("forward", "backward", "cleaning", "step"), 0.0), None, 0
    optimizer.zero_grad(set_to_none=True)
    for source, target in batches:
        start = time.perf_counter()
        given, expected = teacher_forcing(target)
        loss = loss_sum(model(source, given), expected) / tokens
        wait()
        middle = time.perf_counter()
        loss.backward()
        wait()
        spent["forward"] += middle - start
        spent["backward"] += time.perf_counter() - middle
        total = loss.detach() if total is None else total + loss.detach()
        del loss
        start = time.perf_counter()
        cleaned += bool(after_batch())
        spent["cleaning"] += time.perf_counter() - start
    start = time.perf_counter()
    optimizer.step()
    total.item()  # a real training reads the loss, too
    wait()
    spent["step"] = time.perf_counter() - start
    return {**{name: round(1000 * seconds, 4) for name, seconds in spent.items()}, "cleaned": cleaned}


def one_pass(model, optimizer, load: plan.Workload, strategy: Strategy, device: str, *, parts: bool = False, whole: bool = False) -> list[dict]:
    """All updates of the workload once. ``whole`` also times dividing the group, padding, and moving the tensors to the device."""
    found = []
    for group in load.groups:
        tokens = int(load.lengths.target[group].sum())
        if not whole:
            ready = [plan.tensors(load, b, device) for b in strategy.divide(group, *load.lengths)]
        synchronize(device)
        start = time.perf_counter()
        if whole:
            ready = (plan.tensors(load, b, device) for b in strategy.divide(group, *load.lengths))
        spent = train_step(model, optimizer, ready, tokens, (lambda: synchronize(device)) if parts else (lambda: None), lambda: return_free_memory(device))
        synchronize(device)
        found.append({"ms": round(1000 * (time.perf_counter() - start), 4), **(spent if parts else {"cleaned": spent["cleaned"]})})
    return found


def measure(load: plan.Workload, strategy: Strategy, device: str, model, optimizer) -> dict:
    """``first``: most batch shapes are new to PyTorch. ``update``: the same updates again, the main result. ``parts``: forward,
    backward, cleaning and optimizer step, with waiting between them. ``whole``: from lists of numbers to new weights.

    A CPU prepares nothing for a new shape and has nothing to wait for, so there one pass gives the main result and its parts.
    """
    if device == "cpu":
        return {"update": one_pass(model, optimizer, load, strategy, device, parts=True), "whole": one_pass(model, optimizer, load, strategy, device, whole=True)}
    return {"first": one_pass(model, optimizer, load, strategy, device), "update": one_pass(model, optimizer, load, strategy, device),
            "parts": one_pass(model, optimizer, load, strategy, device, parts=True), "whole": one_pass(model, optimizer, load, strategy, device, whole=True)}


def wait_until_ready(name: str, *, repeat: bool = False) -> Conditions:
    """Waits for the thermal state "nominal", as long as it takes, and returns the conditions at that moment.

    A measurement starts only on mains power. Without it, the first attempt stops the program, and a repeated one waits.
    """
    told = False
    while True:
        now = read_conditions(1.0)  # nothing was measured yet
        if stop := no_rule_for(now):
            raise SystemExit(stop)
        if not now.mains and not repeat:
            raise SystemExit(f"stopped before {name}: the Mac is not on mains power")
        if now.mains and now.thermal == 0:
            return now
        if not told:
            print(f"{name}: waiting for {'a cool Mac' if now.mains else 'mains power'}", file=sys.stderr, flush=True)
            told = True
        time.sleep(REST_SECONDS)


def new_shapes(load: plan.Workload, warmup: plan.Workload, strategy: Strategy) -> int:
    """Batches of the workload with a shape that occurs neither in the warm-up nor earlier in the same pass."""
    def shapes(w: plan.Workload) -> list[tuple[int, int, int]]:
        return [(len(b), int(w.lengths.source[b].max()), int(w.lengths.target[b].max())) for g in w.groups for b in strategy.divide(g, *w.lengths)]

    return len(set(shapes(load)) - set(shapes(warmup)))


def cell(device: str, number: int, position: int, pairs: int, kind: str, attempt: int, check: bool, updates: int, group: int) -> None:
    """One strategy in this process. Prints one line. A repeated attempt gets a new process, because here no batch shape is new any more."""
    torch.set_num_threads(plan.THREADS)
    everything, strategy = plan.lengths(), plan.strategy(pairs, kind)
    load, warmup = plan.workload(number, everything, updates, group), plan.workload(-1, everything, 1, group)
    model, optimizer = plan.new_training(device)
    count = work([b for g in load.groups for b in strategy.divide(g, *load.lengths)], *load.lengths)
    gc.disable()
    before = wait_until_ready(f"{device}, {strategy.name}", repeat=attempt > 1) if check else None
    one_pass(model, optimizer, warmup, strategy, device)  # not recorded
    spent = cpu_times()
    result = measure(load, strategy, device, model, optimizer)
    now = read_conditions(share(tuple(b - a for a, b in zip(spent, cpu_times()))))
    stop = no_rule_for(now) if check else None
    found = [stop] if stop else problems(now, device) if check else []
    print(json.dumps({
        "device": device, "round": number, "position": position, "pairs": pairs, "kind": kind, "strategy": strategy.name, "attempt": attempt, "threads": torch.get_num_threads(),
        "accepted": not found, "problems": found, "before": before and {k: v for k, v in before._asdict().items() if k != "performance_share"}, "conditions": now._asdict(),
        "work": count._asdict(), "new_shapes": new_shapes(load, warmup, strategy), **result}), flush=True)
    if stop:
        raise SystemExit(stop)


def start_cell(device: str, number: int, position: int, pairs: int, kind: str, attempt: int, check: bool, updates: int, group: int, target: Path) -> tuple[int, bool]:
    """``cell`` in a new process: its return code, and whether a measurement was accepted."""
    command = [sys.executable, "-m", "benchmarks.latency", "--cell", device, str(number), str(position), str(pairs), kind, str(attempt), str(updates), str(group), *([] if check else ["--no-check"])]
    accepted = False
    with target.open("a", encoding="utf-8") as f, subprocess.Popen(command, cwd=plan.ROOT, stdout=subprocess.PIPE, text=True) as child:
        for line in child.stdout:
            f.write(line)
            f.flush()
            accepted |= json.loads(line)["accepted"]
    return child.returncode, accepted


def planned(devices: tuple[str, ...], rounds: int, rows: list[dict]) -> list[tuple]:
    """Everything that is not in ``rows`` yet, round by round, and in each round device by device."""
    done = {(r["device"], r["round"], r["pairs"], r["kind"]) for r in rows if r["accepted"]}
    return [(device, number, position, pairs, kind) for number in range(rounds) for device in devices for position, (pairs, kind) in enumerate(plan.cells(number))
            if (device, number, pairs, kind) not in done]


def run(out: Path, devices: tuple[str, ...] = plan.DEVICES, *, check: bool = True, rest: float = 3, rounds: int = plan.ROUNDS, updates: int = plan.UPDATES, group: int = 512) -> None:
    target, record = out / "latency.jsonl", out / "latency_environment.json"
    rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()] if target.exists() else []
    left = planned(devices, rounds, rows)
    if not left:
        raise FileExistsError(f"{target.name} is complete; choose another folder")
    out.mkdir(parents=True, exist_ok=True)
    facts = {"environment": machine.environment(), "devices": list(devices), "threads": plan.THREADS, "dtype": "float32", "rounds": rounds, "updates": updates, "pairs_in_an_update": group,
             "conditions_checked": check, "model": plan.MODEL.__dict__}
    starts = []
    if record.exists():
        earlier = json.loads(record.read_text(encoding="utf-8"))
        starts = earlier.pop("starts")
        if earlier != json.loads(json.dumps(facts)):
            raise ValueError(f"{record.name} describes another machine, other software or another plan; choose another folder")
    starts.append({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": machine.commit()})
    record.write_text(json.dumps({**facts, "starts": starts}, indent=2) + "\n", encoding="utf-8")
    for i, (device, number, position, pairs, kind) in enumerate(left):
        for attempt in range(1, ATTEMPTS + 1):
            time.sleep(rest if attempt == 1 else REST_SECONDS)
            code, accepted = start_cell(device, number, position, pairs, kind, attempt, check, updates, group, target)
            if code:
                raise SystemExit(f"{kind}, {pairs} pairs stopped in round {number + 1}. The same command continues.")
            if accepted:
                break
        else:
            raise SystemExit(f"stopped: {ATTEMPTS} attempts for {kind}, {pairs} pairs were rejected")
        print(f"{i + 1} of {len(left)}: round {number + 1}, {device}, {pairs} pairs, {kind}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--devices", nargs="+", default=list(plan.DEVICES), choices=("cpu", "mps", "cuda"))
    parser.add_argument("--no-check", action="store_true", help="measure without looking at power, heat and cores, for example on Linux")
    parser.add_argument("--cell", nargs=8, metavar=("DEVICE", "ROUND", "POSITION", "PAIRS", "KIND", "ATTEMPT", "UPDATES", "GROUP"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cell:
        device, number, position, pairs, kind, attempt, updates, group = args.cell
        cell(device, int(number), int(position), int(pairs), kind, int(attempt), not args.no_check, int(updates), int(group))
    elif args.out:
        run(args.out, tuple(args.devices), check=not args.no_check)
    else:
        parser.error("--out is needed")


if __name__ == "__main__":
    main()
