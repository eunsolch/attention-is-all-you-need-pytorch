"""The published results are complete, follow the rules, agree with the pages that quote them, and are anonymous."""
import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

from benchmarks import memory, plan, stats
from benchmarks.conditions import Conditions, no_rule_for, problems
from seq2seq_batching.work import work

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results"
MB = 2**20
PRIVATE = re.compile(r"/Users/|/home/|/private/|[\w.+-]+@[\w-]+\.\w{2,}|\b[\w-]+\.(local|lan)\b")


def read(name: str):
    text = (RESULTS / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()] if name.endswith(".jsonl") else json.loads(text)


# --- The rules ------------------------------------------------------------------------------


def test_the_rules_are_the_ones_from_before_the_measurements():
    assert hashlib.sha256((ROOT / "docs/protocol.md").read_bytes()).hexdigest() == "966a9b19007a42b011b86b7ae9990d58f3856c177ee0436397bdbeef491eb42c"
    assert (stats.SMALLEST_EFFECT, plan.ROUNDS, plan.UPDATES, plan.GROUP, plan.REPEATS) == (1.02, 6, 4, 512, 3)


def test_the_time_benchmark_is_complete_and_followed_the_rules():
    facts, rows = read("latency_environment.json"), read("latency.jsonl")
    assert (facts["threads"], facts["rounds"], facts["updates"], facts["pairs_in_an_update"], facts["dtype"]) == (4, 6, 4, 512, "float32") and facts["conditions_checked"]
    assert (facts["environment"]["processor"], facts["environment"]["memory_gb"]) == ("Apple M2", 8)
    assert [s["commit"] for s in facts["starts"]] == ["26787c03082fa15e592b950b7fb5b68031d4b148"]  # without local changes, and the one that published the rules
    expected = {(d, n, k, r) for d in plan.DEVICES for n in plan.CLASSES for k in plan.KINDS for r in range(6)}
    accepted = [(r["device"], r["pairs"], r["kind"], r["round"]) for r in rows if r["accepted"]]
    assert len(accepted) == len(expected) == 108 and set(accepted) == expected
    everything = plan.lengths()
    for number in range(6):
        load = plan.workload(number, everything)
        for device in plan.DEVICES:
            order = {r["position"]: (r["pairs"], r["kind"]) for r in rows if (r["round"], r["device"]) == (number, device)}
            assert [order[i] for i in sorted(order)] == plan.cells(number)
        for r in (r for r in rows if r["round"] == number):
            found = work([b for g in load.groups for b in plan.strategy(r["pairs"], r["kind"]).divide(g, *load.lengths)], *load.lengths)
            assert r["work"] == found._asdict()  # really the published sentence lengths, divided by the strategy that the row names
    for r in rows:
        now = Conditions(**r["conditions"])
        assert r["problems"] == ([no_rule_for(now)] if no_rule_for(now) else problems(now, r["device"])) and r["accepted"] == (not r["problems"])
        assert r["before"] == {"mains": True, "low_power": False, "thermal": 0} and r["threads"] == 4
        assert {name: len(r[name]) for name in stats.PASSES if name in r} == ({"update": 4, "whole": 4} if r["device"] == "cpu" else dict.fromkeys(stats.PASSES, 4))


def test_the_memory_run_is_complete():
    found = read("memory.json")
    assert "local changes" not in found["commit"] and found["variables"] == {"MallocLargeCache": "0"} and (found["updates"], found["pairs_in_an_update"]) == (4, 512)
    runs, everything = found["runs"], plan.lengths()
    assert [(r["device"], r["workload"], r["pairs"], r["kind"], r["what"]) for r in runs] == memory.planned(plan.DEVICES, plan.REPEATS) and len(runs) == 81
    for r in runs:
        assert r["weights_bytes"] == 4 * 7_577_600 and r["threads"] == 4
        if r["what"] == "in-use":
            load = plan.workload(r["workload"], everything)
            shapes = [[len(b), int(load.lengths.source[b].max()), int(load.lengths.target[b].max())] for g in load.groups for b in plan.strategy(r["pairs"], r["kind"]).divide(g, *load.lengths)]
            assert [b[:3] for b in r["batches"]] == shapes and r["peak_bytes"] == max(b[3] for b in r["batches"])
        else:
            assert r["reserved_bytes"] == max(r["after_each_update"]) and (r["stopped"] or (len(r["after_each_update"]) == 4 and r["reserved_bytes"] <= memory.STOP))


# --- The pages ------------------------------------------------------------------------------


def tracked():
    listed = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    if listed.returncode or not listed.stdout:
        pytest.skip("not a Git repository")
    return [ROOT / name for name in listed.stdout.splitlines() if (ROOT / name).exists()]


def test_nothing_private_is_published():
    for path in tracked():
        if path.suffix not in (".png", ".npz") and path != Path(__file__):
            found = {m[0] for m in PRIVATE.finditer(path.read_text(encoding="utf-8"))}
            assert not found, f"{path.name}: {found}"
