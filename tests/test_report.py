import csv
import itertools
import json
import re
import shutil

import numpy as np
import pytest

from benchmarks import plan, report, training
from seq2seq_batching.batching import update_groups
from seq2seq_batching.work import work

RATE_ARMS = ("rate-0.0005", "rate-0.001", "rate-0.002")
PLACES = {"random": {"padded_source": 200_000, "padded_target": 220_000, "attention": 900}, "length": {"padded_source": 100_000, "padded_target": 110_000, "attention": 225}, "budget": {"padded_source": 125_000, "padded_target": 155_000, "attention": 250}}


def made_up_run(seed, arms, losses):
    settings = {"seed": seed, "arms": [{"name": a, "strategy": {"pairs": None if a == "budget" else 16}} for a in arms]}
    epochs = [{"epoch": i + 1, "seconds": 9, "validation": {a: {"loss": losses[a][i], "accuracy": 0.3 + i / 10} for a in arms}} for i in range(2)]
    return {"settings": settings, "epochs": epochs, "best_epoch": {a: 1 + losses[a].index(min(losses[a])) for a in arms}, "starts": []}


@pytest.fixture
def results(tmp_path):
    """A folder with made-up results: random batches need 8 s, sorted ones 2 s, and the budget 1 s for each update."""
    folder = tmp_path / "results"
    folder.mkdir()
    for name in ("statistics.json", "padding.json"):  # these are calculated and always there
        shutil.copy(plan.RESULTS / name, folder)
    speed, rows, runs = {"random": 8000.0, "length": 2000.0, "budget": 1000.0}, [], []
    for d, number, (n, k) in itertools.product(plan.DEVICES, range(plan.ROUNDS), itertools.product(plan.CLASSES, plan.KINDS)):
        t = speed[k] * n / 16 * (1 + number / 100)
        whole = [{"ms": t, "forward": t / 2, "backward": t / 4, "cleaning": t / 16, "step": t / 8, "cleaned": 2}] * 4
        rows.append({"device": d, "round": number, "pairs": n, "kind": k, "accepted": True, "problems": [], "update": whole, "whole": [{"ms": 1.1 * t, "cleaned": int(i == 0)} for i in range(4)],
                     **({"parts": whole, "first": [{"ms": 1.5 * t, "cleaned": 0}] * 4} if d == "mps" else {}), "work": {"real_source": 60000, "real_target": 68000, "batches": 512 * 4 // n, "shapes": 512 // n, **PLACES[k]}, "new_shapes": 256 // n})
    for d, n, k, w in itertools.product(plan.DEVICES, plan.CLASSES, plan.KINDS, range(3)):
        runs.append({"device": d, "workload": w, "pairs": n, "kind": k, "what": "in-use", "before_bytes": report.MB, "peak_bytes": (1 + n * {"random": 30, "length": 29, "budget": 28}[k] + w) * report.MB})
        if d == "mps":
            runs.append({"device": d, "workload": w, "pairs": n, "kind": k, "what": "reserved", "before_bytes": 0, "reserved_bytes": 100 * n * report.MB, "stopped": n == 64 and k == "random" and w > 0})
    (folder / "latency.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "latency_environment.json").write_text(json.dumps({"rounds": plan.ROUNDS, "environment": {"processor": "Made-up chip"}}))
    (folder / "memory.json").write_text(json.dumps({"runs": runs}))
    rates = made_up_run(100, RATE_ARMS, {a: [5.0, 4.0 + i / 10] for i, a in enumerate(RATE_ARMS)})
    (folder / "pilot.json").write_text(json.dumps({"speed": {"seconds": {"random-16": [2.0], "random-32": [3.0], "random-64": [4.0]}}, "rates": rates}))
    arms = [("random", "length", "budget", "random-again"), ("random", "length", "budget"), ("random", "length", "budget")]
    records = [made_up_run(s, a, {name: [5.0, 4.0 + s / 10 + {"random": 0, "length": 0.001, "budget": -0.002, "random-again": 0.004}[name]] for name in a}) for s, a in enumerate(arms)]
    (folder / "training.json").write_text(json.dumps(records))
    seconds = {"random": 60.0, "random-again": 60.0, "length": 30.0, "budget": 20.0}
    training.write_updates({s: [{"arm": a, "epoch": e, "turn": 0, "position": p, "group": g, "update": 2 * e + g - 1, "seconds": seconds[a], "dividing_seconds": 0.001, "batches": 9, "tokens": 30000, "loss": 4.0, "gradient": 1.0,
                                  "rate": 1e-3, "thermal": 0, "reserved_mb": 2000, "cleaned": 1} for e in (1, 2) for p, a in enumerate(names) for g in (0, 1)] for s, names in enumerate(arms)}, folder / "updates.csv")
    part = {"right_source": {"loss": 4.5, "perplexity": 90.0, "accuracy": 0.31, "bleu": 5.25, "chrf": 21.5}, "wrong_source": {"loss": 5.5, "perplexity": 244.0, "accuracy": 0.2, "bleu": 1.25, "chrf": 15.5},
            "right_minus_wrong_95": {"bleu": [3.5, 4.5], "chrf": [5, 7]}, "books": {"Twain_Mark-Tom_Sawyer": {"bleu": 5.25, "chrf": 21.5}}}
    better = {**part, "right_source": {"loss": 4.25, "perplexity": 70.0, "accuracy": 0.35, "bleu": 6.5, "chrf": 21.0}, "books": {"Twain_Mark-Tom_Sawyer": {"bleu": 6.5, "chrf": 21.0}}}
    models = {f"{a}-{s}": {"arm": a, "seed": s, "best_epoch": 2, **dict.fromkeys(("test", "validation"), better if a == "budget" else part)} for s, names in enumerate(arms) for a in names}
    against = {name: {"bleu": [1.0, 1.5], "chrf": [-0.75, -0.25]} for name, m in models.items() if m["arm"] != "random"}
    (folder / "test.json").write_text(json.dumps({"models": models, "against_random_95": against, "copied_source": {"test": {"bleu": 0.28, "chrf": 9.5}}, "examples": [{"source": "a | b", "reference": "c", "translation": "d"}]}))
    return folder


def cells(text, *start):
    """The cells of the row that begins with these words."""
    found = [[c.strip() for c in line.strip("|").split("|")] for line in text.splitlines()]
    return next(row[len(start) :] for row in found if row[: len(start)] == list(start))


def test_tables_show_the_right_value_in_the_right_place(results):
    data = report.load(results)
    t = {name: make(data) for name, make in report.TABLES.items()}
    assert cells(t["overview"], "CPU", "32 pairs / 8,192 tokens") == ["16,400 ms", "4,100 ms", "2,050 ms", "**4.0 times as fast**", "961 MB", "897 MB"]
    assert cells(t["ratios"], "Apple GPU", "16 pairs / 4,096 tokens") == ["4.00 (4.00 to 4.00), faster", "2.00 (2.00 to 2.00), faster", "8.00 (8.00 to 8.00), faster"]
    assert cells(t["throughput"], "CPU", "16 pairs / 4,096 tokens")[2] == "31,220 (30,476 to 32,000)"
    assert cells(t["parts"], "Apple GPU", "64 pairs / 16,384 tokens", "Token budget") == ["8.0", "2,050 ms", "1,025 ms", "256 ms", "512 ms", "4,510 ms"]
    assert cells(t["returned"], "16 pairs / 4,096 tokens", "Length-aware") == ["0 of 24", "24 of 24", "24 of 24", "6 of 24"]
    assert cells(t["first"], "16 pairs / 4,096 tokens", "Length-aware") == ["2,050 ms", "3,075 ms", "+50%", "12%"]
    assert cells(t["memory"], "Apple GPU", "64 pairs / 16,384 tokens", "Random") == ["1,921 MB (1,920 to 1,922)", "6,400 MB (6,400 to 6,400), stopped in 2 of 3"]
    assert cells(t["memory"], "CPU", "16 pairs / 4,096 tokens", "Token budget")[1] == "not available"
    assert cells(t["pilot"], "0.001") == ["4.1000", "2"]
    assert cells(t["training"], "1", "Random, other dropout") == ["4.0040", "+0.0040", "40.0%", "2", "4 min"] and cells(t["training"], "3", "Token budget") == ["4.1980", "-0.0020", "40.0%", "2", "1 min"]
    assert cells(t["quality"], "Token budget") == ["-0.0020, -0.0020, -0.0020", "0.0040", "0.0040", "no clear difference"]
    assert cells(t["trained"], "Length-aware") == ["2, 2, 2 min", "4.001, 4.101, 4.201", "5.25, 5.25, 5.25"] and "other dropout" not in t["trained"]
    assert cells(t["speed"], "Random to length-aware") == ["2.00 (2.00 to 2.00), faster", "6", "2.00 to 2.00"]
    assert cells(t["test"], "2", "Length-aware") == ["4.500", "90.0", "31.0%", "5.25", "21.50"]
    assert cells(t["control"], "2", "Length-aware") == ["5.500", "1.25", "15.50", "3.50 to 4.50", "5.00 to 7.00"]
    assert cells(t["against"], "3", "Token budget") == ["-0.250", "+1.25 (+1.00 to +1.50)", "-0.50 (-0.75 to -0.25)"] and cells(t["against"], "1", "Random, other dropout")[0] == "+0.000"
    assert cells(t["authors"], "Test", "Twain Mark-Tom Sawyer") == ["5.25, 5.25, 5.25", "5.25, 5.25, 5.25", "6.50, 6.50, 6.50"]
    assert cells(t["test"], "", "Untranslated source")[3:5] == ["0.28", "9.50"] and "a \\| b" in t["examples"]


def test_batch_sizes_of_the_budget_by_hand(results, monkeypatch):
    lengths = plan.Lengths(np.array([128] * 16 + [2] * 200), np.array([128] * 16 + [2] * 200))
    monkeypatch.setattr(plan, "lengths", lambda: lengths)
    text = report.sizes_table(report.load(results))
    assert cells(text, "16 pairs / 4,096 tokens") == ["16", "16", "72", "128", "128", "33%"]  # five times 16 long pairs, then 128 and 72 short ones


def test_calculated_work_stands_next_to_the_measured_time(results):
    text = report.follows_table(report.load(results))
    assert cells(text, "32 pairs / 8,192 tokens", "Random to length-aware") == ["2.00", "4.00", "4.00", "4.00"]
    assert cells(text, "32 pairs / 8,192 tokens", "Length-aware to token budget") == ["0.75", "0.90", "2.00", "2.00"]


def test_end_to_end_is_judged_by_its_own_times(results):
    path = results / "latency.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for r in rows:
        if r["kind"] == "budget":
            r["whole"] = [{"ms": 8 * u["ms"]} for u in r["whole"]]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    data = report.load(results)
    assert cells(report.ratios_table(data), "CPU", "16 pairs / 4,096 tokens")[1] == "2.00 (2.00 to 2.00), faster"
    assert cells(report.whole_table(data), "CPU", "16 pairs / 4,096 tokens") == ["4.00 (4.00 to 4.00), faster", "0.25 (0.25 to 0.25), slower", "1.00 (1.00 to 1.00), no clear difference"]


def test_tables_about_the_data_agree_with_the_statistics(results):
    data = report.load(results)
    assert cells(report.TABLES["data"](data), "Test")[:2] == ["Twain", "4,516"] and cells(report.TABLES["data"](data), "Validation")[0] == "Carroll, Poe"
    books = report.TABLES["books"](data)
    assert cells(books, "Twain Mark-Tom Sawyer") == ["4,516", "Test", "4,516"] and len(books.splitlines()) == 2 + 11
    row = cells(report.TABLES["padding"](data), "32 pairs / 8,192 tokens", "Token budget")
    kinds = data["padding"]["classes"]["32"]
    assert row[0] == f"{kinds['budget']['padding']:.1%}" and row[3] == "8,192" and row[5] == f"{kinds['budget']['attention'] / kinds['random']['attention']:.0%}"


def test_every_line_and_bar_shows_the_strategy_of_its_label(results, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib", reason='needs the "report" extra')
    data, figures = report.load(results), {}
    monkeypatch.setattr(report, "_save", lambda fig, title, note, path: figures.update({path.name: (fig, note)}))
    assert sorted(report.draw(data, tmp_path)) == sorted(figures)
    kind_of = {label: k for k, label in report.ARMS.items()}

    def heights(ax):
        return {kind_of[c.get_label()]: [b.get_height() for b in c] for c in ax.containers}

    fig, note = figures["benchmark.png"]
    assert "Made-up chip" in note
    for row, d in zip(range(2), plan.DEVICES):
        time, memory = heights(fig.axes[2 * row]), heights(fig.axes[2 * row + 1])
        assert time == {k: [data["cells"][d, n, k]["update_ms"] / 1000 for n in plan.CLASSES] for k in plan.KINDS}
        assert memory == {k: [data["bytes"][d, n, k]["in-use"]["median"] / report.MB for n in plan.CLASSES] for k in plan.KINDS}
    padding = heights(figures["padding.png"][0].axes[0])
    assert padding == {k: [100 * data["padding"]["classes"][str(n)][k]["padding"] for n in plan.CLASSES] for k in plan.KINDS}
    lengths = plan.lengths()
    for ax, k in zip(figures["batches.png"][0].axes, plan.KINDS):
        padded, real = (p.get_data().values for p in ax.patches)
        assert len(real) == 512 and (real <= padded).all() and kind_of[ax.patches[1].get_label()] == k
        found = work(plan.strategy(16, k).divide(update_groups(len(lengths.source), 0, 1)[0], *lengths), *lengths)
        assert real.sum() == found.real_source + found.real_target and padded.sum() == found.padded_source + found.padded_target
    updates, minutes = figures["training.png"][0].axes[:2]
    shown = {line.get_label(): line for line in minutes.lines if not line.get_label().startswith("_")}
    assert {kind_of[label]: list(line.get_xdata()) for label, line in shown.items()} == {"random": [2, 4], "length": [1, 2], "budget": pytest.approx([2 / 3, 4 / 3]), "random-again": [2, 4]}
    assert all(list(line.get_xdata()) == [2, 4] for line in updates.lines) and len(updates.lines) == 10
    assert list(shown["Token budget"].get_ydata()) == [5.0, 3.998]


def test_only_marked_places_of_a_page_are_replaced(results):
    data = report.load(results)
    page = "before 1\n<!-- pilot -->\nold\n<!-- end -->\nafter 2\n"
    found = report.fill_tables(page, data)
    assert found.startswith("before 1\n<!-- pilot -->\n| Learning rate") and found.endswith("|\n<!-- end -->\nafter 2\n") and "old" not in found
    assert report.fill_tables(found, data) == found
    with pytest.raises(ValueError, match="unknown table"):
        report.fill_tables("<!-- nothing -->\n<!-- end -->", data)


def test_an_own_folder_gets_its_own_tables_and_figures(results):
    pytest.importorskip("matplotlib", reason='needs the "report" extra')
    report.main(["--results", str(results)])
    assert "4.0 times as fast" in (results / "tables.md").read_text() and not (results / "figures.json").exists()
    assert all((results / name).stat().st_size > 10_000 for name in ("batches.png", "padding.png", "benchmark.png", "training.png"))
    with (results / "benchmark.csv").open(newline="") as f:
        rows = {(r["device"], r["pairs"], r["strategy"]): r for r in csv.DictReader(f)}
    assert len(rows) == 18 and rows["mps", "64", "budget"]["update_ms"] == "4100.0" and rows["mps", "64", "budget"]["reserved_mb"] == "6400.0" and rows["cpu", "16", "length"]["reserved_mb"] == ""


def test_the_overview_says_faster_only_if_the_rule_does(results):
    lines = [json.loads(line) for line in (results / "latency.jsonl").read_text().splitlines()]
    for r in lines:
        if (r["device"], r["pairs"], r["kind"], r["round"]) == ("cpu", 16, "random", 5):
            r["update"] = [{**u, "ms": 100.0} for u in r["update"]]  # one round against five
    (results / "latency.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    assert cells(report.TABLES["overview"](report.load(results)), "CPU", "16 pairs / 4,096 tokens")[3] == "no clear difference"


def test_an_own_benchmark_of_one_device_works(results):
    pytest.importorskip("matplotlib", reason='needs the "report" extra')
    lines = [line for line in (results / "latency.jsonl").read_text().splitlines() if json.loads(line)["device"] == "cpu"]
    (results / "latency.jsonl").write_text("\n".join(lines) + "\n")
    report.main(["--results", str(results)])
    assert "| CPU | 16 pairs" in (results / "tables.md").read_text()


def test_all_tables_have_equal_columns(results):
    data = report.load(results)
    for name, make in report.TABLES.items():
        widths = {len(re.findall(r"(?<!\\)\|", line)) for line in make(data).splitlines()}
        assert len(widths) == 1, name
