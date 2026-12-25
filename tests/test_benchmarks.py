import itertools
import json
import sys

import numpy as np
import pytest
import torch

from benchmarks import conditions, latency, memory, padding, plan, stats
from seq2seq_batching.config import BOS, EOS, PAD
from seq2seq_batching.work import work

LENGTHS = plan.lengths()


def test_the_published_lengths_are_those_of_the_statistics():
    facts = json.loads((plan.RESULTS / "statistics.json").read_text())["train"]
    assert len(LENGTHS.source) == facts["pairs"] and LENGTHS.source.sum() == facts["source_tokens"] and LENGTHS.target.sum() == facts["target_tokens"]
    assert max(LENGTHS.source.max(), LENGTHS.target.max()) <= 128


def test_a_round_has_its_own_pairs_which_are_the_same_every_time():
    first, again, other = (plan.workload(n, LENGTHS, 2, 64) for n in (0, 0, 1))
    assert all(np.array_equal(a, b) for a, b in zip(first.source + first.target, again.source + again.target))
    assert not np.array_equal(first.lengths.source, other.lengths.source)
    for s, t, n, m in zip(first.source, first.target, *first.lengths):
        assert len(s) == n and s[-1] == EOS and len(t) == m + 1 and t[0] == BOS and t[-1] == EOS and PAD not in s and PAD not in t
    assert sorted(np.concatenate(first.groups).tolist()) == list(range(128))


def test_six_rounds_have_every_order_of_the_strategies_in_every_class():
    rounds = [plan.cells(n) for n in range(plan.ROUNDS)]
    assert all(sorted(r) == sorted(itertools.product(plan.CLASSES, plan.KINDS)) for r in rounds)
    for pairs in plan.CLASSES:
        orders = [tuple(kind for p, kind in r if p == pairs) for r in rounds]
        assert len(set(orders)) == 6
        assert all([p for p, _ in r].index(pairs) % 3 == 0 for r in rounds)  # the three strategies stand together
        assert len({[p for p, _ in r].index(pairs) for r in rounds}) == 3


def test_the_three_strategies_of_a_class_have_the_same_limit_and_the_same_work_to_do():
    load = plan.workload(3, LENGTHS)
    for pairs in plan.CLASSES:
        found = [work([b for g in load.groups for b in plan.strategy(pairs, kind).divide(g, *load.lengths)], *load.lengths) for kind in plan.KINDS]
        assert len({(w.pairs, w.real_source, w.real_target) for w in found}) == 1
        assert all(w.largest_batch <= 256 * pairs and w.largest_target <= 128 * pairs for w in found)


@pytest.fixture
def small_run(tmp_path, monkeypatch):
    """One class is enough here: each cell needs a process of its own. The plan of all nine cells has a test above."""
    monkeypatch.setattr(plan, "CLASSES", (16,))
    latency.run(tmp_path, ("cpu",), check=False, rest=0, rounds=1, updates=2, group=16)
    return tmp_path


def test_a_small_run_measures_every_cell_and_continues(small_run):
    rows = [json.loads(line) for line in (small_run / "latency.jsonl").read_text().splitlines()]
    assert sorted((r["pairs"], r["kind"]) for r in rows) == sorted(itertools.product(plan.CLASSES, plan.KINDS)) and all(r["accepted"] and r["threads"] == plan.THREADS for r in rows)
    for r in rows:
        assert len(r["update"]) == len(r["whole"]) == 2
        for u in r["update"]:
            parts = [u[p] for p in ("forward", "backward", "cleaning", "step")]
            assert min(parts) > 0 and 0.9 * u["ms"] < sum(parts) <= u["ms"] * 1.001 and u["cleaned"] == 0
    with pytest.raises(FileExistsError):
        latency.run(small_run, ("cpu",), check=False, rest=0, rounds=1, updates=2, group=16)
    assert len(latency.planned(("cpu",), 1, rows[:1])) == 2
    with pytest.raises(ValueError, match="another"):
        (small_run / "short").mkdir()
        (small_run / "short" / "latency_environment.json").write_text((small_run / "latency_environment.json").read_text())
        latency.run(small_run / "short", ("cpu",), check=False, rest=0, rounds=2, updates=2, group=16)


def test_the_measured_update_is_a_real_one():
    """The benchmark must do the same as the training: same loss, and the weights change."""
    load, (model, optimizer) = plan.workload(0, LENGTHS, 1, 12), plan.new_training("cpu")
    before = [p.detach().clone() for p in model.parameters()]
    batches = [plan.tensors(load, b, "cpu") for b in plan.strategy(16, "budget").divide(load.groups[0], *load.lengths)]
    spent = latency.train_step(model, optimizer, batches, int(load.lengths.target.sum()))
    assert set(spent) == {"forward", "backward", "cleaning", "step", "cleaned"}
    assert all(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


@pytest.mark.parametrize("settings, expected", [
    ({}, "xx wt tftbttrt tftbttrt tst wt"),  # the tensors are ready before the clock starts, and it stops after waiting
    ({"parts": True}, "xx wt tfwtbwttrt tfwtbwttrt tswt wt"),  # waiting after each part
    ({"whole": True}, "wt x tftbttrt x tftbttrt tst wt"),  # the clock includes making the tensors
])
def test_the_clock_includes_the_right_steps(recorded, settings, expected):
    load, (model, optimizer) = plan.workload(0, LENGTHS, 1, 12), plan.new_training("cpu")
    order = recorded(latency, "tensors", model, optimizer)
    found = latency.one_pass(model, optimizer, load, plan.Strategy("random", pairs=6), "cpu", **settings)
    assert "".join(order) == expected.replace(" ", "") and found[0]["cleaned"] == 2


def test_an_update_before_the_measurement_is_not_recorded(monkeypatch, capsys):
    passes = []
    monkeypatch.setattr(latency, "one_pass", lambda model, optimizer, load, *_, **settings: passes.append((len(load.groups), settings)) or [{"ms": 1.0}] * len(load.groups))
    latency.cell("cpu", 0, 0, 16, "length", 1, False, 2, 16)
    assert passes == [(1, {}), (2, {"parts": True}), (2, {"whole": True})] and len(json.loads(capsys.readouterr().out)["update"]) == 2


def row(kind, number, ms, pairs=32, device="cpu", tokens=1000, accepted=True):
    updates = [{"ms": ms, "forward": ms / 2, "backward": ms / 4, "cleaning": 0.0, "step": ms / 8, "cleaned": 1}] * 2
    return {"device": device, "pairs": pairs, "kind": kind, "round": number, "accepted": accepted, "update": updates, "whole": [{"ms": ms * 1.1}] * 2, "work": {"real_source": tokens, "real_target": tokens, "batches": 8}, "new_shapes": 4}


def test_faster_needs_every_round_and_more_than_two_percent():
    def verdict(slow, fast):
        return stats.compare([row("random", i, t) for i, t in enumerate(slow)] + [row("length", i, t) for i, t in enumerate(fast)], "random", "length", 3)["cpu", 32]

    assert verdict((20, 30, 40), (10, 10, 10)) == {"ratio": 3, "lowest": 2, "highest": 4, "verdict": "faster"}
    assert verdict((20, 30, 10.1), (10, 10, 10))["verdict"] == "no clear difference"
    assert verdict((9, 9, 9), (10, 10, 10))["verdict"] == "slower"
    with pytest.raises(ValueError, match="not measured"):
        verdict((1, 2), (1, 2))
    with pytest.raises(ValueError, match="same tokens"):
        stats.compare([row("random", 0, 1), row("length", 0, 1, tokens=999)], "random", "length", 1)
    with pytest.raises(ValueError, match="two accepted"):
        stats.accepted([row("random", 0, 1), row("random", 0, 1)])


def test_values_of_a_cell_by_hand():
    found = stats.cells([row("random", 0, 500), row("random", 1, 1000), row("random", 2, 2000), row("random", 2, 1, accepted=False)])["cpu", 32, "random"]
    assert (found["rounds"], found["updates"], found["update_ms"], found["lowest_ms"], found["highest_ms"]) == (3, 6, 1000, 500, 2000)
    assert found["tokens_per_second"] == 1000 and found["tokens_per_second_range"] == [500, 2000]  # 2,000 real tokens in two updates
    assert (found["forward_ms"], found["whole_ms"], found["batches_per_update"]) == (500, 1100, 4) and "first_ms" not in found
    assert found["cleaned_per_update"] == 1 and found["new_shapes"] == 0.5


@pytest.mark.skipif(sys.platform != "darwin", reason="reads counters of macOS")
def test_memory_of_a_small_group_grows_with_the_batch():
    found = {pairs: memory.start_worker("cpu", 0, pairs, "length", "in-use", 1, 64) for pairs in (16, 64)}
    for pairs, r in found.items():
        assert sum(b[0] for b in r["batches"]) == 64 and max(b[0] for b in r["batches"]) == pairs
        assert r["peak_bytes"] == max(b[3] for b in r["batches"]) > r["before_bytes"]
    use = {pairs: r["peak_bytes"] - r["before_bytes"] for pairs, r in found.items()}
    logits = {pairs: max(b[0] * b[2] for b in r["batches"]) * 8000 * 4 for pairs, r in found.items()}
    assert use[64] > use[16] > logits[16] and use[64] > logits[64]


def test_memory_statistics_by_hand():
    runs = [{"device": "mps", "pairs": 16, "kind": "random", "what": "in-use", "before_bytes": 10, "peak_bytes": p} for p in (15, 30, 20)] + [
        {"device": "mps", "pairs": 16, "kind": "random", "what": "reserved", "before_bytes": 10, "reserved_bytes": 99, "stopped": True}]
    assert stats.memory(runs) == {("mps", 16, "random"): {"in-use": {"median": 10, "lowest": 5, "highest": 20, "stopped": 0}, "reserved": {"median": 99, "lowest": 99, "highest": 99, "stopped": 1}}}


def test_an_interrupted_memory_run_continues(tmp_path, monkeypatch):
    calls = []

    def worker(device, number, pairs, kind, what, updates, group):
        calls.append((device, number, pairs, kind, what))
        if len(calls) == 5:
            raise KeyboardInterrupt
        return {"device": device, "workload": number, "pairs": pairs, "kind": kind, "what": what, "strategy": kind, "peak_bytes": 2, "before_bytes": 1}

    monkeypatch.setattr(memory, "start_worker", worker)
    with pytest.raises(KeyboardInterrupt):
        memory.run(tmp_path, ("cpu",), repeats=1)
    assert not (tmp_path / "memory.json").exists()
    memory.run(tmp_path, ("cpu",), repeats=1)
    runs = json.loads((tmp_path / "memory.json").read_text())["runs"]
    assert len(calls) == 10 and [(r["device"], r["workload"], r["pairs"], r["kind"], r["what"]) for r in runs] == memory.planned(("cpu",), 1) and not (tmp_path / "memory_unfinished.jsonl").exists()


def test_a_repetition_waits_for_mains_power(monkeypatch):
    states = [conditions.Conditions(False, False, 0, 1.0), conditions.Conditions(True, False, 1, 1.0), conditions.Conditions(True, False, 0, 1.0)]
    monkeypatch.setattr(latency, "read_conditions", lambda share: states.pop(0))
    monkeypatch.setattr(latency.time, "sleep", lambda s: None)
    assert latency.wait_until_ready("x", repeat=True).mains and not states
    states.append(conditions.Conditions(False, False, 0, 1.0))
    with pytest.raises(SystemExit, match="mains power"):
        latency.wait_until_ready("x")


def test_new_shapes_leave_out_the_warm_up_and_repetitions():
    def load(*sizes):
        return plan.Workload([], [], plan.Lengths(np.array(sizes), np.array(sizes)), [np.arange(len(sizes))])

    pairs = plan.Strategy("random", pairs=1)
    assert latency.new_shapes(load(3, 4, 4, 5), load(5, 9), pairs) == 2


def test_reasons_for_a_repetition():
    good = conditions.Conditions(True, False, 0, 0.99)
    assert conditions.problems(good, "cpu") == [] and conditions.no_rule_for(good) is None
    assert conditions.problems(good._replace(mains=False), "mps") and conditions.problems(good._replace(thermal=2), "mps") and conditions.problems(good._replace(performance_share=0.5), "cpu")
    assert not conditions.problems(good._replace(performance_share=0.5), "mps")
    assert "low-power" in conditions.no_rule_for(good._replace(low_power=True)) and conditions.no_rule_for(good._replace(thermal=None))


def test_the_calculated_analysis():
    few = plan.Lengths(LENGTHS.source[:3000], LENGTHS.target[:3000])
    found = padding.analyse(few)
    for kinds in found["classes"].values():
        assert len({(k["pairs"], k["real_source"], k["real_target"]) for k in kinds.values()}) == 1
        assert kinds["random"]["padding"] > kinds["length"]["padding"] and kinds["random"]["attention"] > kinds["length"]["attention"] > found["attention_without_padding"] * padding.EPOCHS
    same = padding.whole(plan.strategy(32, "budget"), few, epochs=1)
    assert found["sort_keys"]["longer side"]["budget"] == same  # the other way of sorting is the same calculation
    assert found["attention_limit"]["with"]["largest_attention"] <= found["attention_limit"]["limit"] < found["attention_limit"]["without"]["largest_attention"]
    shapes = found["new_shapes"]["32"]["length"]
    assert len(shapes["new_in_each_epoch"]) == 20 and shapes["new_in_each_epoch"][0] > shapes["new_in_each_epoch"][-1]
