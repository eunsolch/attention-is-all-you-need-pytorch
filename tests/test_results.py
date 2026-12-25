"""The published results are complete, follow the rules, agree with the pages that quote them, and are anonymous."""
import hashlib
import itertools
import json
import re
import statistics
import subprocess
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks import memory, plan, report, stats, training
from benchmarks.conditions import Conditions, no_rule_for, problems
from seq2seq_batching.batching import update_groups
from seq2seq_batching.numerics import GRADIENT
from seq2seq_batching.train import chosen_rate, final_settings, learning_rate
from seq2seq_batching.work import attention_work, work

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


def test_the_trainings_are_complete_and_followed_the_rules():
    records, runs, pilot, everything = read("training.json"), training.read_updates(RESULTS / "updates.csv"), read("pilot.json"), plan.lengths()
    (rate, epochs), pairs = chosen_rate(pilot["rates"]), pilot["speed"]["fastest_class"]
    assert [r["settings"] for r in records] == [json.loads(json.dumps(asdict(s))) for s in final_settings(pairs, rate, epochs)] and (pairs, rate, epochs) == (16, 2e-3, 20)
    for r in records:
        settings, rows = r["settings"], runs[r["settings"]["seed"]]
        assert [(s["commit"], s["after_epoch"]) for s in r["starts"]] == [("26787c03082fa15e592b950b7fb5b68031d4b148", 0)] and r["parameters"] == 7_577_600
        assert [e["epoch"] for e in r["epochs"]] == list(range(1, 21)) and (r["training_pairs"], r["validation_pairs"]) == (len(everything.source), 1373)
        assert r["best_epoch"] == {a: min(r["epochs"], key=lambda e: e["validation"][a]["loss"])["epoch"] for a in r["best_epoch"]}
        arms = {a["name"]: [u for u in rows if u["arm"] == a["name"]] for a in settings["arms"]}
        assert sum(map(len, arms.values())) == len(rows)
        for arm in arms.values():
            assert [(u["epoch"], u["group"], u["update"]) for u in arm] == [(e, g, 87 * (e - 1) + g + 1) for e in range(1, 21) for g in range(87)]
            assert all(u["rate"] == pytest.approx(learning_rate(u["update"], rate, settings["warmup"]), rel=1e-5) for u in arm)
            assert [u["tokens"] for u in arm] == [u["tokens"] for u in arms["random"]]  # the same real tokens in every update
        for epoch in (1, 20):
            for number, group in enumerate(update_groups(len(everything.source), settings["seed"], epoch)):
                for kind in plan.KINDS:
                    row = arms[kind][87 * (epoch - 1) + number]
                    assert (row["tokens"], row["batches"]) == (sum(int(side[group].sum()) for side in everything), len(plan.strategy(16, kind).divide(group, *everything)))


def test_the_test_part_was_opened_after_the_trainings_with_all_their_models():
    found, records = read("test.json"), read("training.json")
    assert found["commit"] == "79b4edfdac4e6f5b785d0ab75347e1af887db346"
    for r in records:
        began, seconds = datetime.fromisoformat(r["starts"][-1]["time"]), sum(e["seconds"] for e in r["epochs"])
        assert began + timedelta(seconds=seconds) < datetime.fromisoformat(found["opened"])
    assert list(found["models"]) == [f"{a['name']}-{r['settings']['seed']}" for r in records for a in r["settings"]["arms"]] and len(found["models"]) == 10
    for name, m in found["models"].items():
        record = records[m["seed"]]
        assert name == f"{m['arm']}-{m['seed']}" and m["best_epoch"] == record["best_epoch"][m["arm"]]
        assert m["validation"]["right_source"]["loss"] == pytest.approx(record["epochs"][m["best_epoch"] - 1]["validation"][m["arm"]]["loss"], rel=1e-5)  # really the weights of this training
        for part, books in (("validation", 2), ("test", 1)):
            assert len(m[part]["books"]) == books and m[part]["empty_translations"] == 0
            assert {v["tokens"] for v in (m[part]["right_source"], m[part]["wrong_source"])} == {found["models"]["random-0"][part]["right_source"]["tokens"]} == {sum(b["tokens"] for b in m[part]["books"].values())}
            assert all("tok:intl" in m[part][s]["bleu_signature"] and "version:2.6.0" in m[part][s]["chrf_signature"] for s in ("right_source", "wrong_source"))
    assert list(found["against_random_95"]) == [n for n, m in found["models"].items() if m["arm"] != "random"]


def test_only_six_short_sentences_of_the_corpus_are_published():
    examples = read("test.json")["examples"]
    assert len(examples) == 6 and all(set(e) == {"source", "reference", "translation"} and 6 <= len(e["source"].split()) <= 14 for e in examples)


# --- The pages ------------------------------------------------------------------------------

README_TABLES = {"overview", "padding", "follows", "trained", "data", "examples"}
PAGES = {"README.md": README_TABLES, "docs/results/README.md": set(report.TABLES) - README_TABLES}


@pytest.fixture(scope="module")
def data():
    return report.load()


def test_the_figures_and_the_csv_were_made_from_these_results(data, tmp_path):
    record = read("figures.json")
    assert record["drawn_from"] == report.hashes(RESULTS, report.SOURCES) and record["figures"] == report.hashes(RESULTS, record["figures"])
    assert set(record["figures"]) == {p.name for p in RESULTS.glob("*.png")} and len(record["figures"]) == 4
    shown = "".join((ROOT / page).read_text(encoding="utf-8") for page in PAGES)
    assert not [name for name in record["figures"] if f"{name})" not in shown]
    report.write_csv(data, tmp_path / "benchmark.csv")
    assert (tmp_path / "benchmark.csv").read_bytes() == (RESULTS / "benchmark.csv").read_bytes()


@pytest.mark.parametrize("page", PAGES)
def test_tables_in_the_documentation_match_the_raw_results(data, page):
    text = (ROOT / page).read_text(encoding="utf-8")
    blocks = re.findall(r"<!-- (\w+) -->\n(.*?)<!-- end -->", text, flags=re.S)
    assert {name for name, _ in blocks} == PAGES[page] and all(body.startswith("| ") for _, body in blocks) and report.fill_tables(text, data) == text


def time_and_memory_in_the_text(data) -> dict[str, list[str]]:
    """Sentences of the pages, written with the numbers that follow from the raw results."""
    cells, ratios, used, classes = data["cells"], data["ratios"], data["bytes"], data["padding"]["classes"]
    first, second, both = report.STEPS
    share = {k: [classes[str(n)][k]["padding"] for n in plan.CLASSES] for k in plan.KINDS}
    span = lambda values, form: f"{form.format(min(values))} to {form.format(max(values))}"  # noqa: E731
    epochs = data["padding"]["epochs"]
    sizes, limit = data["padding"]["group_sizes"], data["padding"]["attention_limit"]
    more = [1 / data["calculated"][second][n]["places"] - 1 for n in plan.CLASSES]
    config = plan.MODEL
    new = [cells["mps", n, k]["new_shapes"] for n in plan.CLASSES for k in plan.KINDS]
    later = [cells["mps", n, k]["first_ms"] / cells["mps", n, k]["update_ms"] - 1 for n in plan.CLASSES for k in plan.KINDS]
    peak = {key: v["in-use"] for key, v in used.items()}
    apart = [max(v) / min(v) - 1 for d in plan.DEVICES for n in plan.CLASSES for v in [[peak[d, n, k]["median"] for k in plan.KINDS]]]

    updates = {k: [(name, r["round"], u) for r in data["latency"] if r["accepted"] and (r["device"], r["pairs"], r["kind"]) == ("mps", 16, k) for name in stats.PASSES for u in r[name]] for k in ("length", "budget")}
    returned = [(name, number, u["ms"] / 1000) for name, number, u in updates["length"] if u["cleaned"]]
    long = [s for name, _, s in returned if name == "update"]
    passes = {(k, name): [u["cleaned"] > 0 for r in data["latency"] if r["accepted"] and (r["device"], r["pairs"], r["kind"]) == ("mps", 16, k) for u in r[name]] for k in plan.KINDS for name in ("update", "whole")}
    usual = {k: statistics.median(u["ms"] / 1000 for name, _, u in updates[k] if name == "update" and not u["cleaned"]) for k in updates}
    odd = next(r for r in data["latency"] if (r["device"], r["strategy"], r["round"]) == ("cpu", "random-64", 4))
    odd, others = sorted(u["ms"] / 1000 for u in odd["update"]), cells["cpu", 64, "random"]["update_ms"] / 1000

    facts, before, after = data["statistics"], data["statistics"]["train_before_length_limit"], data["statistics"]["train"]
    removed, cut = facts["split"]["removed"], before["pairs"] - after["pairs"]
    tokens = [p["source_tokens"] + p["target_tokens"] for p in (after, before)]
    assert removed["validation_shares_a_side_with_test"] == 2 and facts["test"]["pairs"] == sum(facts["test"]["books"].values()) == facts["corpus"]["books"]["Twain_Mark-Tom_Sawyer"]

    batches = {d: np.array([[*b, r["before_bytes"]] for r in data["memory"]["runs"] if r["what"] == "in-use" and r["device"] == d for b in r["batches"]], float) for d in plan.DEVICES}
    fit = {what: [np.corrcoef(count(*b[:, :3].T), b[:, 3] - b[:, 4])[0, 1] ** 2 for b in batches.values()] for what, count in (("target", lambda n, s, t: n * t), ("attention", attention_work))}

    middle = [[facts[part][f"{side}_length"][k] for side in ("source", "target")] for part in ("train_before_length_limit", "train") for k in ("p50", "mean", "p99")]
    assert middle[0] == middle[3] and 0.6 < statistics.mean(share["random"]) < 0.7  # "the median stays", "about two thirds of the places"
    assert min(used["mps", 64, "random"]["reserved"][k] for k in ("median", "lowest")) > 2 * peak["mps", 64, "random"]["highest"]  # "more than twice"

    # What the sentences say without a number
    verdicts = {name: {pair: {k: v["verdict"] for k, v in ratios[pair, name].items()} for pair in report.STEPS} for name in ("update", "whole")}
    assert all(set(verdicts[name][pair].values()) == {"faster"} for name in verdicts for pair in (first, both))
    assert verdicts["update"][second] == {**{(d, n): "no clear difference" for d in plan.DEVICES for n in plan.CLASSES}, ("cpu", 32): "slower", ("cpu", 64): "slower"}
    assert {k: v for k, v in verdicts["whole"][second].items() if k[0] == "mps"} == {("mps", 16): "faster", ("mps", 32): "faster", ("mps", 64): "slower"}
    assert all(cells[d, n, "length"]["update_ms"] < cells[d, n, "random"]["update_ms"] / 2 for d in plan.DEVICES for n in plan.CLASSES)  # "less than half the time"
    assert all(0.09 < 1 / ratios[second, "update"]["cpu", n]["ratio"] - 1 < 0.115 for n in (32, 64))  # "by about 10%"
    for (_, n), v in ratios[first, "update"].items():  # the time is much closer to the places than to the attention work
        found = data["calculated"][first][n]
        assert abs(v["ratio"] / found["places"] - 1) < 0.1 and found["attention"] / v["ratio"] > 1.35
    assert all(0.24 < peak[d, 16, k]["median"] / peak[d, 64, k]["median"] < 0.28 for d in plan.DEVICES for k in plan.KINDS)  # "about a quarter"
    assert all(cells[d, 16, k]["update_ms"] <= 1.005 * cells[d, n, k]["update_ms"] for d in plan.DEVICES for n in plan.CLASSES for k in ("length", "budget"))
    assert [used["mps", 64, k]["reserved"]["stopped"] for k in plan.KINDS] == [3, 0, 1] and not sum(used["mps", n, k]["reserved"]["stopped"] for n in (16, 32) for k in plan.KINDS)
    assert len(returned) == 6 == len({number for _, number, _ in returned}) and len(long) == 4 and not [u for _, _, u in updates["budget"] if u["cleaned"]]
    assert {k: sum(p) for k, p in passes.items() if sum(p)} == {("random", "update"): 21, ("length", "update"): 4} and {len(p) for p in passes.values()} == {24}
    assert cells["mps", 16, "random"]["update_ms"] > cells["mps", 16, "random"]["whole_ms"]
    without = statistics.median(statistics.median(u["ms"] for name, r, u in updates["length"] if (name, r) == ("update", n) and not u["cleaned"]) / statistics.median(u["ms"] for name, r, u in updates["budget"] if (name, r) == ("update", n)) for n in range(6))
    shown = {n: [cells["mps", n, k]["update_ms"] for k in ("random", "length")] for n in plan.CLASSES}
    gain = {name: [ratios[first, name]["mps", n]["ratio"] for n in plan.CLASSES] for name in ("update", "whole")}
    everything, ended = plan.lengths(), []  # by the limit of 128 pairs alone: one more pair would fit the budget
    largest = plan.strategy(64, "budget")
    for epoch in range(1, epochs + 1):
        for group in update_groups(len(everything.source), 0, epoch):
            divided = largest.divide(group, *everything)
            for batch, following in itertools.zip_longest(divided, divided[1:]):
                width = [max(int(side[batch].max()), int(side[following[0]])) for side in everything] if following is not None else [0, 0]
                ended.append(len(batch) == largest.most_pairs and following is not None and 129 * max(sum(width), 2 * width[1]) <= largest.budget)
    assert len(ended) == classes["64"]["budget"]["batches"] and 0.5 < statistics.mean(ended) < 0.6  # "more than half of its batches end at the limit of 128 pairs"
    longer = [s / statistics.median(u["ms"] / 1000 for n, _, u in updates["length"] if n == name and not u["cleaned"]) for name, _, s in returned]
    assert len({min(plan.KINDS, key=lambda k: peak[d, n, k]["median"]) for d in plan.DEVICES for n in plan.CLASSES}) > 1  # "none is always the lowest"
    assert [r["strategy"] for r in data["latency"] if not r["accepted"]] == ["random-64"]

    return {
        "README.md": [
            f"{span(share['random'], '{:.0%}')} of everything the model calculates with. Sorting brings that down to {span(share['length'], '{:.0%}')}. The token budget needs a little more, {span(share['budget'], '{:.0%}')}",
            f"{classes['16']['budget']['batches'] / epochs:,.0f} instead of {classes['16']['random']['batches'] / epochs:,.0f} per epoch",
            f"padding would fall from {sizes['512']['length']['padding']:.0%} to {sizes['2048']['length']['padding']:.0%} in the class of 32",
            f"below {GRADIENT[torch.float64]:.0e} in float64 and {GRADIENT[torch.float32]:.0e} in float32".replace("e-0", "e-"),
            f"the lengths of all {after['pairs']:,} training pairs", f"{removed['train_shares_a_side']} pairs that share a side with the other parts",
            f"{removed['train_duplicates']} duplicates, and {cut} pairs with more than {facts['longest']} tokens on a side ({cut / before['pairs']:.1%} of the pairs, {1 - tokens[0] / tokens[1]:.1%} of the tokens)",
            f"has {min(more):.0%} to {max(more):.0%} more places", f"Their medians differ by at most {max(apart):.0%}",
            f"the two do not match ({shown[16][0] / shown[16][1]:.1f} and {ratios[first, 'update']['mps', 16]['ratio']:.1f})",
            f"smaller, {span(gain['whole'], '{:.1f}')} times instead of {span(gain['update'], '{:.1f}')} ([end to end]",
            f"The {ratios[second, 'update']['mps', 16]['ratio']:.2f} is not a gain of the budget:** in four of six rounds", f"the ratio is about {without:.1f} ([details]",
            f"the output layer multiplies {config.width} x {config.vocab_size:,} = {config.width * config.vocab_size / 1e6:.1f} million numbers and one feed-forward layer {2 * config.width * config.mlp_width / 1e6:.1f} million",
            f"2 x 128 x {config.width} = {2 * 128 * config.width / 1e6:.2f} million",
            f"the budget needs {cells['mps', 16, 'budget']['batches_per_update']:.0f} batches per update instead of {cells['mps', 16, 'length']['batches_per_update']:.0f}",
            f"it is {ratios[second, 'whole']['mps', 16]['ratio']:.2f} times as fast there, and {ratios[second, 'whole']['mps', 32]['ratio']:.2f} times in the middle class",
            f"Up to {max(new):.0%} of the batches", f"the first pass takes at most {max(later):.0%} longer",
            f"grow beyond {memory.STOP / 2**30:.1f} GB within four updates, although at most {peak['mps', 64, 'random']['highest'] / 2**30:.1f} GB are in use",
        ],
        "docs/results/README.md": [
            f"{facts['corpus']['pairs']:,} pairs in the corpus. From the training part, {removed['train_shares_a_side']} pairs were removed because one side also stands in another part, then {removed['train_duplicates']} duplicates, then {cut} pairs",
            f"the median stays at {middle[0][0]} English and {middle[0][1]} German tokens, the mean falls from {middle[1][0]:.1f} and {middle[1][1]:.1f} to {middle[4][0]:.1f} and {middle[4][1]:.1f}, and the 99th percentile from {middle[2][0]} and {middle[2][1]} to {middle[5][0]} and {middle[5][1]}",
            f"no batch needs more than {limit['with']['largest_attention'] / 1e6:.2f} million comparisons instead of {limit['without']['largest_attention'] / 1e6:.2f} million. The price is {limit['with']['batches'] / limit['without']['batches'] - 1:.0%} more batches",
            f"**{ratios[second, 'update']['mps', 16]['ratio']:.2f} from length-aware batches to the budget is not a gain", f"**{ratios[both, 'update']['mps', 16]['ratio']:.2f} from random batches to the budget is too high",
            f"In the main pass, {sum(passes['random', 'update'])} of 24 updates with random batches returned memory", f"there the ratio is {ratios[both, 'whole']['mps', 16]['ratio']:.2f}", f"The {ratios[first, 'update']['mps', 16]['ratio']:.2f} from random to length-aware batches is not too high",
            f"the update alone ({cells['mps', 16, 'random']['update_ms']:,.0f} ms) than end to end ({cells['mps', 16, 'random']['whole_ms']:,.0f} ms)", f"takes {min(longer):.1f} to {max(longer):.1f} times as long as the others", f"with {min(long):.1f} to {max(long):.1f} s", f"The median of the other 20 updates is {usual['length']:.2f} s, against {usual['budget']:.2f} s with the budget",
            f"One of {len(data['latency'])} measurements was repeated", f"two of the four updates with random batches of 64 on the CPU took {odd[2]:.1f} s instead of about {others:.1f} s" if round(odd[2], 1) == round(odd[3], 1) else f"took {odd[2]:.1f} and {odd[3]:.1f} s instead of about {others:.1f} s",
            f"the highest ratio of {ratios[first, 'update']['cpu', 64]['highest']:.2f}", f"differ by at most {max(apart):.0%}",
            f"is {fit['target'][0]:.3f} on both devices, and {min(fit['attention']):.2f} or {max(fit['attention']):.2f} for the attention work, over all {sum(map(len, batches.values())):,} batches",
        ],
    }


def training_in_the_text(data) -> dict[str, list[str]]:
    """The same for the final trainings."""
    records, runs, cells, (first, second, both) = data["training"], data["updates"], data["cells"], report.STEPS
    speed = {pair: training.time_ratios(runs, *pair) for pair in report.STEPS}
    losses, found = training.best_losses(records), {k: training.quality(records, k) for k in ("length", "budget")}
    lower = [-d for k in found for d in found[k]["differences"]]
    apart, chance = training.twins_apart(records), found["length"]["chance"]
    minutes = {k: [60 * training.update_hours(runs[r["settings"]["seed"]], k) for r in records] for k in plan.KINDS}
    until = [training.hours_to_loss(r, runs[r["settings"]["seed"]], k, losses[r["settings"]["seed"]]["random"]) for r in records for k in found]
    updates = [u for rows in runs.values() for u in rows]
    median = {k: statistics.median(u["seconds"] for u in updates if u["arm"] == k) for k in plan.KINDS}
    warmer = [1000 * median[k] / cells["mps", 16, k]["whole_ms"] - 1 for k in plan.KINDS]
    each = {k: (cells["mps", 16, k]["whole_ms"] - cells["mps", 16, k]["update_ms"]) / cells["mps", 16, k]["batches_per_update"] for k in found}
    batches = {k: cells["mps", 16, k]["batches_per_update"] for k in found}
    whole = data["ratios"][second, "whole"]["mps", 16]["ratio"]

    # What the sentences say without a number
    assert all(speed[pair]["verdict"] == "faster" for pair in speed) and speed[second]["lowest_turn"] > 1 and speed[second]["turns"] == 240
    assert {f["verdict"] for f in found.values()} == {"better"} and min(lower) > 0 and None not in until  # "in none of the three repeats was a strategy worse"
    assert sum(d > apart for d in lower) == 1  # "only one of the six differences is clearly larger"
    assert all(len({round(m) for m in minutes[k]}) == 1 for k in found)  # one number for three repeats in the first sentence of the README
    assert all(epoch == 20 for r in records for epoch in r["best_epoch"].values())
    saved = (batches["length"] - batches["budget"]) * statistics.mean(each.values())
    assert abs(saved / (cells["mps", 16, "length"]["whole_ms"] - cells["mps", 16, "budget"]["whole_ms"]) - 1) < 0.1  # "as much as the whole difference"

    return {
        "README.md": [
            f"took {min(minutes['random']):.0f} to {max(minutes['random']):.0f} minutes of updates with random batches, {minutes['length'][0]:.0f} with sorted batches, and {minutes['budget'][0]:.0f} with a token budget",
            f"In the training it was {speed[second]['ratio']:.2f} times as fast as sorting alone",
            f"Length-aware batches were {speed[first]['ratio']:.2f} times as fast as random ones, and the token budget {speed[both]['ratio']:.2f} times",
            f"after {60 * min(until):.0f} to {60 * max(until):.0f} minutes of updates instead of {min(minutes['random']):.0f} or {max(minutes['random']):.0f}",
            f"It was {speed[second]['ratio']:.2f} times as fast as sorting alone, and faster in every one of {speed[second]['turns']} turns. That agrees with the {whole:.2f} measured end to end",
            f"takes about {statistics.mean(each.values()):.0f} ms (calculated from the two sorted strategies), and the budget needs {batches['length'] - batches['budget']:.0f} batches fewer per update",
            f"by {min(lower):.3f} to {max(lower):.3f}", f"ended just {chance:.4f} apart", f"up to {apart:.3f} apart",
        ],
        "docs/results/README.md": [
            f"[end to end](#end-to-end): {speed[second]['ratio']:.2f} and {whole:.2f}",
            f"the end-to-end time is {each['length']:.1f} ms per batch longer than the update alone with length-aware batches, and {each['budget']:.1f} ms with the budget. With {batches['length']:.1f} and {batches['budget']:.1f} batches",
            f"was \"serious\" in {statistics.mean(u['thermal'] == 2 for u in updates):.0%} of the updates. The median update took {min(warmer):.0%} to {max(warmer):.0%} longer",
            f"was reached in {sum(u['cleaned'] > 0 for u in updates)} of {len(updates):,} updates", f"rare in the training, {sum(u['cleaned'] > 0 for u in updates)} of {len(updates):,} updates", f"In the training it was {speed[both]['ratio']:.2f}.",
        ],
    }


def translation_in_the_text(data) -> dict[str, list[str]]:
    """The same for the test part."""
    models, against, copied = data["test"]["models"], data["test"]["against_random_95"], data["test"]["copied_source"]["test"]
    right, wrong = ([m["test"][f"{which}_source"] for m in models.values()] for which in ("right", "wrong"))
    gained = {k: min(m["test"]["right_minus_wrong_95"][k][0] for m in models.values()) for k in ("bleu", "chrf")}
    span = lambda values, form: f"{form.format(min(values))} to {form.format(max(values))}"  # noqa: E731
    difference = {k: {n: models[n]["test"]["right_source"][k] - models[f"random-{models[n]['seed']}"]["test"]["right_source"][k] for n in against} for k in ("loss", "bleu", "chrf")}
    strategies = {k: [d for n, d in values.items() if models[n]["arm"] != "random-again"] for k, values in difference.items()}
    twin = difference["chrf"]["random-again-0"]
    facts = data["statistics"]

    # What the sentences say without a number
    assert min(gained.values()) > 0 and copied["bleu"] < min(r["bleu"] for r in right)  # "the models translate"
    assert all({models[n]["arm"] for n, d in difference["loss"].items() if sign * d > 0} >= {"length", "budget"} for sign in (1, -1))  # "In loss, they go both ways with either strategy"
    assert sum(d < 0 for d in strategies["loss"]) == 3 and all(low < 0 < high for low, high in (v["bleu"] for v in against.values()))
    assert len(strategies["chrf"]) == 6 and max(strategies["chrf"]) < 0 and twin < 0 and against["random-again-0"]["chrf"][1] < 0
    assert sum(v["chrf"][1] < 0 for n, v in against.items() if n != "random-again-0") == 5
    books = {book: v["bleu"] for m in models.values() for part in ("validation", "test") for book, v in m[part]["books"].items()}
    assert len(books) == 3 and all(m["validation"]["books"]["Carroll_Lewis-Alice_in_wonderland"]["bleu"] > 1.5 * m["test"]["right_source"]["bleu"] for m in models.values())

    return {
        "README.md": [
            f"weakly (BLEU below {np.ceil(max(r['bleu'] for r in right)):.0f})", f"seen only {facts['train']['pairs']:,} sentence pairs", f"with {facts['test']['pairs']:,} pairs. It was opened once",
            f"All ten reach a BLEU of {span([r['bleu'] for r in right], '{:.2f}')} and a chrF of {span([r['chrf'] for r in right], '{:.1f}')}", f"reach at most {max(w['bleu'] for w in wrong):.2f} and {max(w['chrf'] for w in wrong):.1f}",
            f"at most {max(map(abs, strategies['loss'])):.2f} in loss and {max(map(abs, strategies['bleu'])):.2f} in BLEU",
            f"by {min(-d for d in strategies['chrf']):.1f} to {max(-d for d in strategies['chrf']):.1f} in all six comparisons. The second run with random batches is also {-twin:.1f} lower",
        ],
        "docs/results/README.md": [
            f"{facts['test']['pairs']:,} pairs. It was opened once", f"at least {gained['bleu']:.2f} in BLEU and {gained['chrf']:.2f} in chrF",
            f"a chrF of {statistics.median(r['chrf'] for r in right):.0f} would look better than it is, because German text without any relation to the source already gets {statistics.median(w['chrf'] for w in wrong):.0f}",
            f"Two runs with random batches differ by {-twin:.2f}",
        ],
    }


@pytest.mark.parametrize("page", PAGES)
def test_numbers_in_the_text_follow_from_the_raw_results(data, page):
    text = (ROOT / page).read_text(encoding="utf-8")
    assert "TBD" not in text and not [s for sentences in (time_and_memory_in_the_text, training_in_the_text, translation_in_the_text) for s in sentences(data)[page] if s not in text]


def tracked():
    listed = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    if listed.returncode or not listed.stdout:
        pytest.skip("not a Git repository")
    return [ROOT / name for name in listed.stdout.splitlines() if (ROOT / name).exists()]


def test_no_page_has_a_broken_link():
    for page in (p for p in tracked() if p.suffix == ".md"):
        text = page.read_text(encoding="utf-8")
        for link in re.findall(r"\]\((?!https?://|mailto:)([^)\s]+)\)", text):
            path, _, anchor = link.partition("#")
            target = (page.parent / path).resolve() if path else page
            assert target.exists(), f"{page.name}: {link}"
            if anchor:
                titles = [re.sub(r"[^\w\- ]", "", t.lower()).strip().replace(" ", "-") for t in re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)]
                assert anchor in titles, f"{page.name}: {link}"


def test_nothing_private_is_published():
    for path in tracked():
        if path.suffix not in (".png", ".npz") and path != Path(__file__):
            found = {m[0] for m in PRIVATE.finditer(path.read_text(encoding="utf-8"))}
            assert not found, f"{path.name}: {found}"
