"""Statistics of the raw samples. Rejected measurements are never used."""
from __future__ import annotations

import math
import statistics

from . import plan

SMALLEST_EFFECT = 1.02  # a ratio closer to 1 is not called faster or slower
PASSES = ("first", "update", "parts", "whole")


def accepted(rows: list[dict]) -> dict[tuple[str, int, str, int], dict]:
    """{(device, pairs, kind, round): measurement}"""
    found = {}
    for r in rows:
        if r["accepted"]:
            key = (r["device"], r["pairs"], r["kind"], r["round"])
            if key in found:
                raise ValueError(f"two accepted measurements for {key}")
            found[key] = r
    return found


def seconds(row: dict, name: str = "update", part: str = "ms") -> float:
    """All updates of one measurement together."""
    return math.fsum(u[part] for u in row[name]) / 1000


def real_tokens(row: dict) -> int:
    return row["work"]["real_source"] + row["work"]["real_target"]


def cells(rows: list[dict]) -> dict[tuple[str, int, str], dict]:
    """{(device, pairs, kind): values}. Every round has other sentences, so times are given per 1,000 real tokens as well."""
    found: dict = {}
    for (device, pairs, kind, _), r in sorted(accepted(rows).items(), key=lambda x: x[0][3]):
        found.setdefault((device, pairs, kind), []).append(r)
    result = {}
    for key, runs in found.items():
        single = sorted(u["ms"] for r in runs for u in r["update"])
        parts = "update" if key[0] == "cpu" else "parts"
        result[key] = {
            "rounds": len(runs), "updates": len(single), "update_ms": statistics.median(single), "lowest_ms": single[0], "highest_ms": single[-1],
            "tokens_per_second": statistics.median(real_tokens(r) / seconds(r) for r in runs),
            "tokens_per_second_range": [f(real_tokens(r) / seconds(r) for r in runs) for f in (min, max)],
            **{f"{p}_ms": statistics.median(u[p] for r in runs for u in r[parts]) for p in ("forward", "backward", "cleaning", "step")},
            "cleaned_per_update": statistics.mean(u["cleaned"] for r in runs for u in r["update"]), "new_shapes": statistics.mean(r["new_shapes"] / r["work"]["batches"] for r in runs),
            **{f"{name}_ms": statistics.median(u["ms"] for r in runs for u in r[name]) for name in ("first", "whole") if name in runs[0]},
            "batches_per_update": statistics.mean(r["work"]["batches"] / len(r["update"]) for r in runs)}
    return result


def compare(rows: list[dict], slow: str, fast: str, rounds: int = plan.ROUNDS, name: str = "update") -> dict[tuple[str, int], dict]:
    """How many times faster ``fast`` is than ``slow`` in the same class, judged round by round with the same sentences."""
    values, found = accepted(rows), {}
    for device, pairs in dict.fromkeys(k[:2] for k in values):
        if name not in values[next(k for k in values if k[:2] == (device, pairs))]:
            continue
        ratios = []
        for number in range(rounds):
            try:
                a, b = values[device, pairs, slow, number], values[device, pairs, fast, number]
            except KeyError as missing:
                raise ValueError(f"not measured: {missing}") from None
            if real_tokens(a) != real_tokens(b):
                raise ValueError(f"round {number}: the strategies did not process the same tokens")
            ratios.append(seconds(a, name) / seconds(b, name))
        verdict = "faster" if min(ratios) > SMALLEST_EFFECT else "slower" if max(ratios) < 1 / SMALLEST_EFFECT else "no clear difference"
        found[device, pairs] = {"ratio": statistics.median(ratios), "lowest": min(ratios), "highest": max(ratios), "verdict": verdict}
    return found


def calculated(rows: list[dict], slow: str, fast: str) -> dict[int, dict[str, float]]:
    """{pairs: how many times more places and attention work ``slow`` has than ``fast``}: counted, for the same rounds in which the time was measured."""
    values, found = accepted(rows), {}
    device = next(iter(values))[0]  # every device calculates the same batches
    for pairs in dict.fromkeys(k[1] for k in values):
        both = [(values[device, pairs, slow, r]["work"], values[device, pairs, fast, r]["work"]) for d, n, k, r in values if (d, n, k) == (device, pairs, slow)]
        found[pairs] = {"places": statistics.median((a["padded_source"] + a["padded_target"]) / (b["padded_source"] + b["padded_target"]) for a, b in both), "attention": statistics.median(a["attention"] / b["attention"] for a, b in both)}
    return found


def memory(runs: list[dict]) -> dict[tuple[str, int, str], dict]:
    """Bytes: the highest in use above weights and optimizer, and everything that PyTorch reserved for the GPU. Median and range of the
    workloads, and in how many of them the reserved memory reached the limit at which the measurement stops."""
    found: dict = {}
    stopped: dict = {}
    for r in runs:
        value = r["peak_bytes"] - r["before_bytes"] if r["what"] == "in-use" else r["reserved_bytes"]
        found.setdefault((r["device"], r["pairs"], r["kind"]), {}).setdefault(r["what"], []).append(value)
        stopped[r["device"], r["pairs"], r["kind"], r["what"]] = stopped.get((r["device"], r["pairs"], r["kind"], r["what"]), 0) + r.get("stopped", False)
    return {key: {what: {"median": statistics.median(v), "lowest": min(v), "highest": max(v), "stopped": stopped[(*key, what)]} for what, v in kinds.items()} for key, kinds in found.items()}
