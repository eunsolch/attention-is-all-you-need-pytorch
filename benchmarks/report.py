"""Tables and figures from the raw results. Nothing here contains a measured number.

    python -m benchmarks.report              # rewrites the figures and the tables in the documentation
    python -m benchmarks.report --check      # fails if a table does not match the raw results
    python -m benchmarks.report --results artifacts/my-mac    # own benchmark: writes tables.md and figures there
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from seq2seq_batching.batching import update_groups

from . import plan, stats, training
from .plan import CLASSES, KINDS, LABELS, RESULTS, ROOT

PAGES = ("README.md", "docs/results/README.md")
FILES = {"statistics": "statistics.json", "padding": "padding.json", "latency": "latency.jsonl", "latency_environment": "latency_environment.json", "memory": "memory.json", "pilot": "pilot.json",
         "training": "training.json", "updates": "updates.csv", "test": "test.json"}
MEASURED = ("latency", "memory", "training", "updates", "test")  # the figures show these
DEVICES, STEPS = plan.DEVICE_LABELS, (("random", "length"), ("length", "budget"), ("random", "budget"))
# Checked for colour-blind readers in all pairs. Markers and labels carry the same information.
COLOURS = {"random": "#257de0", "length": "#f47230", "budget": "#8e2f8f", "random-again": "#9a9a9a"}
MARKERS = {"random": "o", "length": "s", "budget": "D"}
ARMS = {**LABELS, "random-again": "Random, other dropout"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
MB = 2**20


# --- Raw results ----------------------------------------------------------------------------


def load(results: Path = RESULTS) -> dict:
    """All raw results. What an own folder does not contain is taken from the published ones and named under "published"."""
    data: dict = {"published": [name for name in FILES.values() if not (results / name).exists()]}
    for key, name in FILES.items():
        path = (RESULTS if name in data["published"] else results) / name
        if key == "updates":
            data[key] = training.read_updates(path)
        else:
            text = path.read_text(encoding="utf-8")
            data[key] = [json.loads(line) for line in text.splitlines()] if name.endswith(".jsonl") else json.loads(text)
    rows, rounds = data["latency"], data["latency_environment"]["rounds"]
    data["cells"] = stats.cells(rows)
    data["ratios"] = {(pair, name): stats.compare(rows, *pair, rounds, name) for pair in STEPS for name in ("update", "first", "whole")}
    data["calculated"] = {pair: stats.calculated(rows, *pair) for pair in STEPS}
    data["bytes"] = stats.memory(data["memory"]["runs"])
    data["class"] = next(a["strategy"]["pairs"] for a in data["training"][0]["settings"]["arms"] if a["name"] == "random")
    return data


# --- Tables ---------------------------------------------------------------------------------


def table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(r) + " |" for r in (header, ["---"] * len(header), *rows)])


def ms(value: float) -> str:
    return f"{value:,.0f} ms"


def mb(value: float) -> str:
    return f"{value / MB:,.0f} MB"


def memory_range(v: dict | None) -> str:
    if not v:
        return "not available"
    text = f"{mb(v['median'])} ({v['lowest'] / MB:,.0f} to {v['highest'] / MB:,.0f})"
    return text + (f", stopped in {v['stopped']} of 3" if v["stopped"] else "")


def class_name(pairs: int) -> str:
    return f"{pairs} pairs / {256 * pairs:,} tokens"


def measured(data: dict) -> list[str]:
    """The devices of this benchmark. An own one may have only some of them."""
    return [d for d in DEVICES if any(key[0] == d for key in data["cells"])]


def judged(entry: dict) -> str:
    """How many times faster the second strategy of a pair is, with the lowest and highest round."""
    return f"{entry['ratio']:.2f} ({entry['lowest']:.2f} to {entry['highest']:.2f}), {entry['verdict']}"


def data_table(data: dict) -> str:
    facts, rows = data["statistics"], []
    for name, title in (("train", "Training"), ("validation", "Validation"), ("test", "Test")):
        part = facts[name]
        authors = sorted({b.split("_")[0] for b in part["books"]})
        s, t = part["source_length"], part["target_length"]
        rows.append([title, ", ".join(authors), f"{part['pairs']:,}", f"{part['source_tokens']:,} / {part['target_tokens']:,}", f"{s['p50']} / {t['p50']}", f"{s['p95']} / {t['p95']}", f"{s['p100']} / {t['p100']}",
                     f"{part['unknown_tokens'] / (part['source_tokens'] + part['target_tokens']):.2%}"])
    return table(["Part", "Authors", "Pairs", "Tokens, English / German", "Median length", "95th percentile", "Longest", "Unknown tokens"], rows)


def books_table(data: dict) -> str:
    facts = data["statistics"]
    where = {book: name for name in ("test", "validation", "train") for book in facts[name]["books"]}
    return table(["Book", "Pairs in the corpus", "Part", "Pairs used"],
                 [[book.replace("_", " "), f"{count:,}", {"train": "Training"}.get(where[book], where[book].capitalize()), f"{facts[where[book]]['books'][book]:,}"] for book, count in facts["corpus"]["books"].items()])


def padding_table(data: dict) -> str:
    rows = []
    for n in CLASSES:
        kinds = data["padding"]["classes"][str(n)]
        rows += [[class_name(n), LABELS[k], f"{kinds[k]['padding']:.1%}", f"{kinds[k]['batches'] / data['padding']['epochs']:,.0f}", f"{kinds[k]['pairs_per_batch']:.0f}", f"{kinds[k]['largest_batch']:,}",
                  f"{kinds[k]['attention_per_pair'] / 1000:,.1f}", f"{kinds[k]['attention'] / kinds['random']['attention']:.0%}"] for k in KINDS]
    return table(["Class", "Strategy", "Padding", "Batches per epoch", "Pairs per batch", "Largest batch, places", "Attention work per pair, thousands", "Against random"], rows)


def sizes_table(data: dict) -> str:
    """Pairs in the batches of the token budget. The other strategies always have the same number."""
    lengths, rows = plan.lengths(), []
    for n in CLASSES:
        strategy = plan.strategy(n, "budget")
        sizes = [len(b) for epoch in range(1, data["padding"]["epochs"] + 1) for g in update_groups(len(lengths.source), 0, epoch) for b in strategy.divide(g, *lengths)]
        rows.append([class_name(n), *(f"{np.percentile(sizes, q):.0f}" for q in (0, 25, 50, 75, 100)), f"{np.mean(np.array(sizes) == strategy.most_pairs):.0%}"])
    return table(["Class", "Smallest batch", "25%", "Median", "75%", "Largest batch", "Batches with 128 pairs"], rows)


def groups_table(data: dict) -> str:
    return table(["Pairs in an update", *(LABELS[k] for k in KINDS)], [[size, *(f"{kinds[k]['padding']:.1%}" for k in KINDS)] for size, kinds in data["padding"]["group_sizes"].items()])


def keys_table(data: dict) -> str:
    return table(["Sorted by", "Length-aware: padding", "Token budget: padding", "Length-aware: attention work", "Token budget: attention work"],
                 [[name, *(f"{kinds[k]['padding']:.1%}" for k in ("length", "budget")), *(f"{kinds[k]['attention_per_pair'] / 1000:.1f}" for k in ("length", "budget"))] for name, kinds in data["padding"]["sort_keys"].items()])


def limit_table(data: dict) -> str:
    found = data["padding"]["attention_limit"]
    return table(["Budget of 8,192 tokens", "Batches per epoch", "Padding", "Attention work per pair, thousands", "Largest attention work of one batch, millions"],
                 [[title, f"{found[k]['batches']:,}", f"{found[k]['padding']:.1%}", f"{found[k]['attention_per_pair'] / 1000:.1f}", f"{found[k]['largest_attention'] / 1e6:.2f}"] for k, title in (("without", "without a limit for attention"), ("with", "with a limit for attention"))])


def overview_table(data: dict) -> str:
    rows = []
    for d in measured(data):
        for n in CLASSES:
            cells, total = [data["cells"][d, n, k] for k in KINDS], data["ratios"][("random", "length"), "update"][d, n]
            gain = f"**{total['ratio']:.1f} times as fast**" if total["verdict"] == "faster" else total["verdict"]
            memory = (mb(data["bytes"][d, n, k]["in-use"]["median"]) if (d, n, k) in data["bytes"] else "not measured" for k in ("random", "budget"))
            rows.append([DEVICES[d], class_name(n), *(ms(c["update_ms"]) for c in cells), gain, *memory])
    return table(["Device", "Class", "Random", "Length-aware", "Token budget", "Length-aware against random", "Memory, random", "Memory, budget"], rows)


def ratios_table(data: dict, name: str = "update") -> str:
    return table(["Device", "Class", "Random to length-aware", "Length-aware to token budget", "Random to token budget"],
                 [[DEVICES[d], class_name(n), *(judged(data["ratios"][pair, name][d, n]) for pair in STEPS)] for d in measured(data) for n in CLASSES])


def whole_table(data: dict) -> str:
    """The same ratios from lists of numbers to new weights."""
    return ratios_table(data, "whole")


def follows_table(data: dict) -> str:
    """Does the time follow the number of places or the attention work?"""
    devices, rows = measured(data), []
    for n in CLASSES:
        for pair in STEPS[:2]:
            work = data["calculated"][pair][n]
            rows.append([class_name(n), f"{LABELS[pair[0]]} to {LABELS[pair[1]].lower()}", f"{work['places']:.2f}", f"{work['attention']:.2f}", *(f"{data['ratios'][pair, 'update'][d, n]['ratio']:.2f}" for d in devices)])
    return table(["Class", "Step", "Ratio of places, calculated", "Ratio of attention work, calculated", *(f"Ratio of times on the {DEVICES[d]}, measured" for d in devices)], rows)


def throughput_table(data: dict) -> str:
    return table(["Device", "Class", *(LABELS[k] for k in KINDS)],
                 [[DEVICES[d], class_name(n), *("{:,.0f} ({:,.0f} to {:,.0f})".format(c["tokens_per_second"], *c["tokens_per_second_range"]) for c in (data["cells"][d, n, k] for k in KINDS))] for d in measured(data) for n in CLASSES])


def parts_table(data: dict) -> str:
    return table(["Device", "Class", "Strategy", "Batches per update", "Forward", "Backward", "Returning memory", "Optimizer step", "Whole update, end to end"],
                 [[DEVICES[d], class_name(n), LABELS[k], f"{c['batches_per_update']:.1f}", ms(c["forward_ms"]), ms(c["backward_ms"]), ms(c["cleaning_ms"]), ms(c["step_ms"]), ms(c["whole_ms"])] for d in measured(data) for n in CLASSES for k in KINDS for c in [data["cells"][d, n, k]]])


def returned_table(data: dict) -> str:
    """How many updates on the GPU returned free memory, in each pass of the time benchmark."""
    rows = []
    for n in CLASSES if "mps" in measured(data) else ():
        for k in KINDS:
            runs = [r for r in data["latency"] if r["accepted"] and (r["device"], r["pairs"], r["kind"]) == ("mps", n, k)]
            passes = [[u["cleaned"] > 0 for r in runs for u in r[name]] for name in ("first", "update", "parts", "whole")]
            rows.append([class_name(n), LABELS[k], *(f"{sum(p)} of {len(p)}" for p in passes)])
    return table(["Class", "Strategy", "First pass", "Update alone (main value)", "Parts of an update", "End to end"], rows)


def first_table(data: dict) -> str:
    found = []
    for n in CLASSES if "mps" in measured(data) else ():
        for k in KINDS:
            c = data["cells"]["mps", n, k]
            found.append([class_name(n), LABELS[k], ms(c["update_ms"]), ms(c["first_ms"]), f"{c['first_ms'] / c['update_ms'] - 1:+.0%}".replace("-0%", "+0%"), f"{c['new_shapes']:.0%}"])
    return table(["Class", "Strategy", "Shapes already seen", "First pass", "Difference", "Batches with a new shape"], found)


def memory_table(data: dict) -> str:
    rows = []
    for d in dict.fromkeys(key[0] for key in data["bytes"]):
        for n in CLASSES:
            for k in KINDS:
                found = data["bytes"][d, n, k]
                rows.append([DEVICES[d], class_name(n), LABELS[k], *(memory_range(v) for v in (found["in-use"], found.get("reserved")))])
    return table(["Device", "Class", "Strategy", "Highest in use, above weights and optimizer", "Reserved by PyTorch after 4 updates, if nothing is returned"], rows)


def pilot_table(data: dict) -> str:
    found = data["pilot"]["rates"]
    return table(["Learning rate", "Lowest validation loss", "In epoch"], [[a["name"].removeprefix("rate-"), f"{min(e['validation'][a['name']]['loss'] for e in found['epochs']):.4f}", str(found["best_epoch"][a["name"]])] for a in found["settings"]["arms"]])


def training_table(data: dict) -> str:
    rows, losses = [], training.best_losses(data["training"])
    for record in data["training"]:
        seed = record["settings"]["seed"]
        for a in record["settings"]["arms"]:
            arm, scores = a["name"], [e["validation"][a["name"]] for e in record["epochs"]]
            best = record["best_epoch"][arm]
            rows.append([str(seed + 1), ARMS[arm], f"{losses[seed][arm]:.4f}", f"{losses[seed][arm] - losses[seed]['random']:+.4f}" if arm != "random" else "", f"{scores[best - 1]['accuracy']:.1%}", str(best),
                         f"{60 * training.update_hours(data['updates'][seed], arm):.0f} min"])
    return table(["Repeat", "Batches", "Lowest validation loss", "Against random", "Token accuracy", "Epoch", "Time of all updates"], rows)


def quality_table(data: dict) -> str:
    records, rows = data["training"], []
    for arm in ("length", "budget"):
        found = training.quality(records, arm)
        rows.append([LABELS[arm], ", ".join(f"{d:+.4f}" for d in found["differences"]), f"{found['chance']:.4f}", f"{training.twins_apart(records):.4f}", found["verdict"]])
    return table(["Batches", "Lowest validation loss against random, three repeats", "Same strategy with other dropout: at the lowest loss", "The same, largest difference in the last ten epochs", "By the rule"], rows)


def trained_table(data: dict) -> str:
    """The three repeats of each strategy in one row."""
    losses, seeds = training.best_losses(data["training"]), [r["settings"]["seed"] for r in data["training"]]
    return table(["Batches", "Time of all updates", "Lowest validation loss", "BLEU on the test part"],
                 [[LABELS[k], ", ".join(f"{60 * training.update_hours(data['updates'][s], k):.0f}" for s in seeds) + " min", ", ".join(f"{losses[s][k]:.3f}" for s in seeds),
                   ", ".join(f"{data['test']['models'][f'{k}-{s}']['test']['right_source']['bleu']:.2f}" for s in seeds)] for k in KINDS])


def speed_table(data: dict) -> str:
    rows = []
    for slow, fast in STEPS:
        r = training.time_ratios(data["updates"], slow, fast)
        rows.append([f"{LABELS[slow]} to {LABELS[fast].lower()}", f"{r['ratio']:.2f} ({r['lowest']:.2f} to {r['highest']:.2f}), {r['verdict']}", str(r["turns"]), f"{r['lowest_turn']:.2f} to {r['highest_turn']:.2f}"])
    return table(["Step", "Ratio of update times, median of three repeats (lowest to highest)", "Turns", "Range of single turns"], rows)


def test_table(data: dict) -> str:
    rows = []
    for m in data["test"]["models"].values():
        right = m["test"]["right_source"]
        rows.append([str(m["seed"] + 1), ARMS[m["arm"]], f"{right['loss']:.3f}", f"{right['perplexity']:.1f}", f"{right['accuracy']:.1%}", f"{right['bleu']:.2f}", f"{right['chrf']:.2f}"])
    copied = data["test"]["copied_source"]["test"]
    rows.append(["", "Untranslated source", "", "", "", f"{copied['bleu']:.2f}", f"{copied['chrf']:.2f}"])
    return table(["Repeat", "Batches", "Loss", "Perplexity", "Token accuracy", "BLEU", "chrF"], rows)


def control_table(data: dict) -> str:
    """The same models with the source of another sentence."""
    rows = []
    for m in data["test"]["models"].values():
        wrong, gained = m["test"]["wrong_source"], m["test"]["right_minus_wrong_95"]
        rows.append([str(m["seed"] + 1), ARMS[m["arm"]], f"{wrong['loss']:.3f}", f"{wrong['bleu']:.2f}", f"{wrong['chrf']:.2f}", *("{:.2f} to {:.2f}".format(*gained[k]) for k in ("bleu", "chrf"))])
    return table(["Repeat", "Batches", "Loss, wrong source", "BLEU, wrong source", "chrF, wrong source", "BLEU gained by the right source, 95%", "chrF gained by the right source, 95%"], rows)


def against_table(data: dict) -> str:
    """Differences on the test part from the random batches of the same repeat."""
    rows, models = [], data["test"]["models"]
    for name, interval in data["test"]["against_random_95"].items():
        m = models[name]
        own, random = m["test"]["right_source"], models[f"random-{m['seed']}"]["test"]["right_source"]
        rows.append([str(m["seed"] + 1), ARMS[m["arm"]], f"{own['loss'] - random['loss']:+.3f}", *("{:+.2f} ({:+.2f} to {:+.2f})".format(own[k] - random[k], *interval[k]) for k in ("bleu", "chrf"))])
    return table(["Repeat", "Batches", "Loss", "BLEU (95%)", "chrF (95%)"], rows)


def authors_table(data: dict) -> str:
    """BLEU of each book, three repeats of every strategy."""
    models, seeds, rows = data["test"]["models"], [r["settings"]["seed"] for r in data["training"]], []
    for part in ("validation", "test"):
        for book in models["random-0"][part]["books"]:
            rows.append([part.capitalize(), book.replace("_", " "), *(", ".join(f"{models[f'{k}-{s}'][part]['books'][book]['bleu']:.2f}" for s in seeds) for k in KINDS)])
    return table(["Part", "Book", *(LABELS[k] for k in KINDS)], rows)


def examples_table(data: dict) -> str:
    return table(["English", "German reference", "Translation of the model"], [[e[k].replace("|", "\\|") for k in ("source", "reference", "translation")] for e in data["test"]["examples"]])


TABLES = {n.removesuffix("_table"): f for n, f in list(globals().items()) if n.endswith("_table")}


def fill_tables(text: str, data: dict) -> str:
    """Replace what stands between ``<!-- name -->`` and ``<!-- end -->``."""
    def replace(match):
        if match[1] not in TABLES:
            raise ValueError(f"unknown table {match[1]!r}")
        return f"<!-- {match[1]} -->\n{TABLES[match[1]](data)}\n<!-- end -->"

    return re.sub(r"<!-- (?!end -->)(\w+) -->\n.*?<!-- end -->", replace, text, flags=re.S)


# --- Figures --------------------------------------------------------------------------------


def _style(ax, *, grid="y"):
    ax.grid(True, axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0, which="both")
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(GRID)


def _save(fig, title, note, path):
    fig.suptitle(title, fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.supxlabel(note, fontsize=7.5, color=MUTED, x=0.01, ha="left")
    fig.savefig(path, dpi=160)


def _bars(ax, values: dict[str, list[float]], show, *, title: str, ylabel: str | None = None):
    _style(ax)
    for i, k in enumerate(KINDS):
        bars = ax.bar([x + (i - 1) * 0.27 for x in range(len(CLASSES))], values[k], 0.25, color=COLOURS[k], label=LABELS[k])
        ax.bar_label(bars, [show(v) for v in values[k]], fontsize=7.5, color=INK, padding=2)
    ax.set_xticks(range(len(CLASSES)), [f"{n} pairs\n{256 * n:,} tokens" for n in CLASSES])
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8.5, color=MUTED)


def rectangles(kind: str, pairs: int, lengths: plan.Lengths) -> tuple[np.ndarray, np.ndarray]:
    """Real and padded places of each pair of one update, batch by batch: what the figure of the batches shows."""
    group = update_groups(len(lengths.source), 0, 1)[0]
    batches = plan.strategy(pairs, kind).divide(group, *lengths)
    real = np.concatenate([lengths.source[b] + lengths.target[b] for b in batches])
    return real, np.concatenate([np.full(len(b), lengths.source[b].max() + lengths.target[b].max()) for b in batches])


def draw(data: dict, out: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layout = dict(layout="constrained", facecolor="white")

    def legend(fig, ax, count=3):
        fig.legend(*ax.get_legend_handles_labels(), loc="outside upper right", ncols=count, frameon=False, fontsize=9, labelcolor=INK)

    # The 512 pairs of one update as rows, real tokens and padding
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 4.2), sharey=True, sharex=True, **layout)
    for ax, k in zip(axes, KINDS):
        real, padded = rectangles(k, 16, plan.lengths())
        edges = np.arange(len(real) + 1)
        ax.stairs(padded, edges, orientation="horizontal", fill=True, color="#d9d9d9", label="Padding")
        ax.stairs(real, edges, orientation="horizontal", fill=True, color=COLOURS[k], label=LABELS[k])
        _style(ax, grid="x")
        ax.set_title(f"{LABELS[k]}: {1 - real.sum() / padded.sum():.0%} padding", fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("Tokens, English and German together", fontsize=8.5, color=MUTED)
        ax.set_ylim(len(real), 0)
    axes[0].set_ylabel("512 sentence pairs, batch after batch", fontsize=8.5, color=MUTED)
    _save(fig, "The same update, divided in three ways", "Coloured: real tokens. Grey: padding, which the model calculates with. 16 pairs in a batch, or a budget of 4,096 tokens.", out / "batches.png")

    # Calculated: padding and attention work
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), **layout)
    classes = data["padding"]["classes"]
    _bars(axes[0], {k: [100 * classes[str(n)][k]["padding"] for n in CLASSES] for k in KINDS}, lambda v: f"{v:.0f}%", title="Padding", ylabel="% of all places")
    _bars(axes[1], {k: [100 * classes[str(n)][k]["attention"] / classes[str(n)]["random"]["attention"] for n in CLASSES] for k in KINDS}, lambda v: f"{v:.0f}%", title="Attention work", ylabel="% of random batches")
    legend(fig, axes[0])
    _save(fig, "What each strategy calculates", "Calculated from the lengths of all training pairs, not measured.", out / "padding.png")

    # Measured: time and memory
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.6), **layout)
    for row, (d, name) in zip(axes, DEVICES.items()):
        if d not in measured(data) or (d, CLASSES[0], "random") not in data["bytes"]:
            continue
        _bars(row[0], {k: [data["cells"][d, n, k]["update_ms"] / 1000 for n in CLASSES] for k in KINDS}, lambda v: f"{v:.2f}", title=f"{name}: time of one update", ylabel="Seconds")
        _bars(row[1], {k: [data["bytes"][d, n, k]["in-use"]["median"] / MB for n in CLASSES] for k in KINDS}, lambda v: f"{v:,.0f}", title=f"{name}: highest memory in use", ylabel="MB above weights and optimizer")
        row[1].yaxis.set_major_formatter("{x:,.0f}")
    legend(fig, axes[0, 0])
    _save(fig, "Time and memory of the same 512 pairs", f"Time: median of 24 updates in six rounds. Memory: median of three workloads. {data['latency_environment']['environment']['processor']}, float32. The scales differ.", out / "benchmark.png")

    # Training: the same loss after the same number of updates, but sooner
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True, **layout)
    for record in data["training"]:
        seed = record["settings"]["seed"]
        rows = data["updates"][seed]
        for a in record["settings"]["arms"]:
            arm = a["name"]
            losses, spent, done = [e["validation"][arm]["loss"] for e in record["epochs"]], [], []
            for e in record["epochs"]:
                until = [r for r in rows if r["arm"] == arm and r["epoch"] <= e["epoch"]]
                spent.append(sum(r["seconds"] for r in until) / 60)
                done.append(len(until))
            for ax, x in zip(axes, (done, spent)):
                ax.plot(x, losses, "--" if arm == "random-again" else "-", color=COLOURS[arm], linewidth=1.5, alpha=0.9, label=ARMS[arm] if seed == 0 else None)
    for ax, title, label in zip(axes, ("After the same number of updates", "After the same time"), ("Updates of 512 pairs", "Minutes of updates")):
        _style(ax)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel(label, fontsize=8.5, color=MUTED)
        ax.set_xlim(left=0)
    axes[0].set_ylabel("Validation loss per token", fontsize=8.5, color=MUTED)
    legend(fig, axes[0], 4)
    _save(fig, "Training", "Three repeats of each strategy. Only the time of the updates is counted, on the Apple GPU.", out / "training.png")
    plt.close("all")
    return ["batches.png", "padding.png", "benchmark.png", "training.png"]


def hashes(folder: Path, names) -> dict[str, str]:
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in names}


SOURCES = tuple(FILES[k] for k in ("padding", "latency", "memory", "training", "updates"))


def write_csv(data: dict, path: Path) -> None:
    """The values of every cell, for a spreadsheet."""
    keys = ("update_ms", "lowest_ms", "highest_ms", "tokens_per_second", "forward_ms", "backward_ms", "cleaning_ms", "step_ms", "first_ms", "whole_ms", "batches_per_update", "cleaned_per_update")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["device", "pairs", "strategy", "rounds", *keys, "highest_in_use_mb", "reserved_mb"])
        for (d, n, k), v in sorted(data["cells"].items()):
            memory = data["bytes"].get((d, n, k), {})
            writer.writerow([d, n, k, v["rounds"], *(round(v[x], 3) if x in v else "" for x in keys), *(round(memory[x]["median"] / MB, 1) if x in memory else "" for x in ("in-use", "reserved"))])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    own, data = args.results.resolve() != RESULTS, load(args.results)
    if own:
        note = f"Not measured here, but taken from the published results: {', '.join(data['published'])}.\n\n" if data["published"] else ""
        (args.results / "tables.md").write_text(note + "\n".join(f"## {n}\n\n{make(data)}\n" for n, make in TABLES.items()), encoding="utf-8")
    else:
        for name in PAGES:
            page = ROOT / name
            text = page.read_text(encoding="utf-8")
            expected = fill_tables(text, data)
            if args.check and text != expected:
                raise SystemExit(f"{name} does not match the raw results; run: python -m benchmarks.report")
            page.write_text(expected, encoding="utf-8")
    if args.check:
        return
    write_csv(data, args.results / "benchmark.csv")
    drawn = draw(data, args.results)
    if not own:
        (args.results / "figures.json").write_text(json.dumps({"figures": hashes(args.results, drawn), "drawn_from": hashes(args.results, SOURCES)}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
