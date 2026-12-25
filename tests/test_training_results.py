import pytest

from benchmarks import training


def rows(times, epoch=1, turn=0, start=0):
    return [{"arm": arm, "epoch": epoch, "turn": turn, "position": p, "group": g, "update": start + g + 1, "seconds": s, "dividing_seconds": 0.001, "batches": 16, "tokens": 30000, "loss": 5.0, "gradient": 0.5,
             "rate": 1e-3, "thermal": 0, "reserved_mb": 1000, "cleaned": 0} for p, (arm, values) in enumerate(times.items()) for g, s in enumerate(values)]


def record(seed, losses):
    epochs = [{"epoch": i + 1, "validation": {arm: {"loss": v[i]} for arm, v in losses.items()}} for i in range(len(next(iter(losses.values()))))]
    return {"settings": {"seed": seed}, "epochs": epochs, "best_epoch": {arm: v.index(min(v)) + 1 for arm, v in losses.items()}}


def test_updates_survive_the_file(tmp_path):
    runs = {0: rows({"random": [2.5, 2.25], "length": [1.0, 1.125]}), 2: rows({"random": [3.0]})}
    training.write_updates(runs, tmp_path / "u.csv")
    assert training.read_updates(tmp_path / "u.csv") == runs


def test_heat_that_meets_neighbours_alike_does_not_change_the_ratio():
    cool, warm = rows({"random": [2.0, 2.0, 9.0], "length": [1.0, 1.0, 1.0]}), rows({"random": [4.0, 4.0, 4.0], "length": [2.0, 2.0, 2.0]}, turn=1)
    found = training.time_ratios({0: cool + warm, 1: cool}, "random", "length")
    assert (found["ratio"], found["lowest"], found["highest"], found["turns"], found["verdict"]) == (2, 2, 2, 3, "faster")
    mixed = training.time_ratios({0: cool, 1: rows({"random": [1.0], "length": [1.0]})}, "random", "length")
    assert mixed["verdict"] == "no clear difference"
    assert training.time_ratios({0: cool, 1: rows({"budget": [1.0]})}, "random", "length")["turns"] == 1


def test_better_needs_all_repeats_and_more_than_chance():
    def verdict(*others, chance=0.01):
        first = record(0, {"random": [5, 4.0], "random-again": [5, 4.0 + chance], "budget": [5, others[0]]})
        return training.quality([first, *(record(i + 1, {"random": [4.0, 4.5], "budget": [x, 4.5]}) for i, x in enumerate(others[1:]))], "budget")["verdict"]

    assert verdict(3.9, 3.9, 3.95) == "better" and verdict(4.1, 4.2, 4.05) == "worse"
    assert verdict(3.9, 3.9, 4.1) == verdict(3.9, 3.9, 3.995) == verdict(3.9, 3.9, 3.95, chance=0.06) == "no clear difference"


def test_time_to_a_loss_ends_with_the_epoch_that_reaches_it():
    updates = [r for e in (1, 2, 3) for r in rows({"random": [1800, 1800], "length": [900, 900]}, epoch=e)]
    found = record(0, {"random": [5, 4, 3], "length": [5, 4.1, 3.1]})
    assert training.hours_to_loss(found, updates, "random", 4) == 2 and training.hours_to_loss(found, updates, "length", 4) == 1.5
    assert training.hours_to_loss(found, updates, "length", 3) is None and training.update_hours(updates, "random") == pytest.approx(3)


def test_twins_are_compared_in_every_late_epoch_and_not_only_in_the_best_one():
    found = record(0, {"random": [9.0, 5.0, 4.5, 4.0], "random-again": [7.0, 5.1, 4.2, 4.0], "budget": [9, 5, 4, 4]})
    assert training.twins_apart([found], last=3) == pytest.approx(0.3) and training.twins_apart([found], last=1) == 0
