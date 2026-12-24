"""Memory of a training update with every strategy, each in processes of its own, as described in docs/protocol.md.

    python -m benchmarks.memory --out artifacts/my-mac

Needs macOS, about 25 minutes. Other programs hardly change these numbers, so the Mac may be used meanwhile. After an
interruption the same command continues.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from seq2seq_batching import machine
from seq2seq_batching.devices import return_free_memory

from . import plan
from .conditions import bytes_in_use, footprint_mb, reset_peak
from .latency import one_pass, train_step

STOP = 4.5 * 2**30


class Highest(TorchDispatchMode):
    """Reads a counter of memory in use after every operation, because neither counter knows its own peak: PyTorch's for the Apple GPU,
    and that of the memory allocator for the CPU. Memory that one operation takes and returns inside itself is not seen."""

    def __init__(self, counter):
        super().__init__()
        self.counter, self.peak = counter, 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self.peak = max(self.peak, self.counter())
        return out


def worker(device: str, number: int, pairs: int, kind: str, what: str, updates: int, group: int) -> None:
    """Prints one line. ``in-use`` reads the counter after every operation. ``reserved`` runs undisturbed and reads what PyTorch has
    taken from the system for the GPU, with the free pieces that it keeps. Here nothing is returned to the system, unlike in the
    training, so it stops at ``STOP`` before the Mac runs out of memory."""
    torch.set_num_threads(plan.THREADS)
    gpu, everything, strategy = device == "mps", plan.lengths(), plan.strategy(pairs, kind)
    load, small = plan.workload(number, everything, updates, group), plan.workload(-1, everything, 1, 8)
    model, optimizer = plan.new_training(device)
    counter = torch.mps.current_allocated_memory if gpu else bytes_in_use
    found = {"device": device, "workload": number, "pairs": pairs, "kind": kind, "strategy": strategy.name, "what": what, "threads": torch.get_num_threads(),
             "weights_bytes": sum(p.nbytes for p in model.parameters())}
    if what == "reserved":
        one_pass(model, optimizer, small, strategy, device)  # the optimizer gets its memory
        gc.collect()
        torch.mps.empty_cache()
        found["before_bytes"] = torch.mps.driver_allocated_memory()
        after_each, stopped = [], False

        def batches_until_stop(chosen):
            nonlocal stopped
            for batch in strategy.divide(chosen, *load.lengths):
                if stopped := torch.mps.driver_allocated_memory() > STOP:
                    return
                yield plan.tensors(load, batch, device)

        for chosen in load.groups:
            train_step(model, optimizer, batches_until_stop(chosen), int(load.lengths.target[chosen].sum()))
            after_each.append(torch.mps.driver_allocated_memory())
            if stopped or after_each[-1] > STOP:
                stopped = True
                break
        found |= {"reserved_bytes": max(after_each), "after_each_update": after_each, "stopped": stopped, "in_use_after_bytes": counter()}
    else:
        with Highest(counter):  # also what the libraries, and the counting itself, take once and keep
            one_pass(model, optimizer, small, strategy, device)
        optimizer.zero_grad(set_to_none=True)
        gc.collect()
        if gpu:
            torch.mps.empty_cache()
        found |= {"before_bytes": counter(), "footprint_before_mb": round(footprint_mb()["now"], 1)}
        reset_peak()
        highest, batches = Highest(counter), []

        def one_after_the_other(group):
            """The update asks for the next batch when the last one is finished: the moment to note its peak."""
            for batch in strategy.divide(group, *load.lengths):
                highest.peak = 0
                yield plan.tensors(load, batch, device)
                batches.append([len(batch), int(load.lengths.source[batch].max()), int(load.lengths.target[batch].max()), highest.peak])

        for chosen in load.groups:
            with highest:
                train_step(model, optimizer, one_after_the_other(chosen), int(load.lengths.target[chosen].sum()), after_batch=lambda: return_free_memory(device))
        found |= {"peak_bytes": max(b[3] for b in batches), "footprint_peak_mb": round(footprint_mb()["peak"], 1), "batches": batches}
    print(json.dumps(found), flush=True)


def start_worker(*arguments) -> dict:
    """``worker`` in a new process. macOS normally keeps large freed blocks and charges them to the process, which would hide what
    a strategy really needs. MallocLargeCache=0 stops that. It is used only here and never for the measurement of time."""
    done = subprocess.run([sys.executable, "-m", "benchmarks.memory", "--worker", *map(str, arguments)], cwd=plan.ROOT, stdout=subprocess.PIPE, text=True, check=True, env={**os.environ, "MallocLargeCache": "0"})
    return json.loads(done.stdout)


def planned(devices: tuple[str, ...], repeats: int) -> list[tuple]:
    return [(device, number, pairs, kind, what) for number in range(repeats) for device in devices for what in (("in-use", "reserved") if device == "mps" else ("in-use",))
            for pairs in plan.CLASSES for kind in plan.KINDS]


def run(out: Path, devices: tuple[str, ...] = plan.DEVICES, repeats: int = plan.REPEATS, updates: int = plan.UPDATES, group: int = 512) -> None:
    target, unfinished = out / "memory.json", out / "memory_unfinished.jsonl"
    if target.exists():
        raise FileExistsError(f"{target} exists; choose another folder")
    out.mkdir(parents=True, exist_ok=True)
    start = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": machine.commit()}
    runs = [json.loads(line) for line in unfinished.read_text(encoding="utf-8").splitlines()] if unfinished.exists() else []
    done = {(r["device"], r["workload"], r["pairs"], r["kind"], r["what"]) for r in runs}
    for arguments in planned(devices, repeats):
        if arguments in done:
            continue
        r = {**start_worker(*arguments, updates, group), "commit": start["commit"]}
        runs.append(r)
        with unfinished.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        value = r["peak_bytes" if r["what"] == "in-use" else "reserved_bytes"] - (r["before_bytes"] if r["what"] == "in-use" else 0)
        print(f"workload {r['workload'] + 1}, {r['device']}, {r['strategy']}, {r['what']}: {value / 2**20:.0f} MB", flush=True)
    target.write_text(json.dumps({**start, "environment": machine.environment(), "variables": {"MallocLargeCache": "0"}, "updates": updates, "pairs_in_an_update": group, "runs": runs}) + "\n", encoding="utf-8")
    unfinished.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--devices", nargs="+", default=list(plan.DEVICES), choices=plan.DEVICES)
    parser.add_argument("--worker", nargs=7, metavar=("DEVICE", "WORKLOAD", "PAIRS", "KIND", "WHAT", "UPDATES", "GROUP"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        device, number, pairs, kind, what, updates, group = args.worker
        worker(device, int(number), int(pairs), kind, what, int(updates), int(group))
    elif args.out:
        run(args.out, tuple(args.devices))
    else:
        parser.error("--out is needed")


if __name__ == "__main__":
    main()
