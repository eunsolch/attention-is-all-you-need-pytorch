import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from seq2seq_batching import train
from seq2seq_batching.batching import pad, size_class
from seq2seq_batching.config import PAD, TransformerConfig
from seq2seq_batching.loss import teacher_forcing
from seq2seq_batching.numerics import relative_error, together

from .conftest import made_up_part

SMALL = TransformerConfig(vocab_size=61, width=16, heads=2, encoder_layers=1, decoder_layers=1, mlp_width=32, dropout=0.1, max_length=64)
ARMS = tuple(train.Arm(kind, s, 1e-3) for kind, s in size_class(8, longest=40).items())
SETTINGS = train.Settings(seed=3, epochs=2, arms=ARMS, warmup=4, turns=2, model=SMALL, device="cpu")


@pytest.fixture(autouse=True)
def small_groups(monkeypatch):
    monkeypatch.setattr(train, "update_groups", lambda count, seed, epoch: [np.array(g) for g in np.array_split(np.random.default_rng((seed, epoch)).permutation(count), 6)])
    monkeypatch.setattr(train, "_wait_for_power", lambda: None)


def weights(folder, arm="random"):
    return together(torch.load(folder / f"best-{arm}.pt", weights_only=True).values())


def without_time(rows):
    return [{k: v for k, v in r.items() if "seconds" not in k and k != "thermal"} for r in rows]


def test_an_interrupted_run_gives_the_same_result(tmp_path):
    part, validation = made_up_part(120), made_up_part(30, seed=9)
    whole = train.run(SETTINGS, part, validation, tmp_path / "whole")

    def stop(epoch):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train.run(SETTINGS, part, validation, tmp_path / "broken", after_epoch=stop)
    assert not (tmp_path / "broken" / "run.json").exists()
    (tmp_path / "broken" / "updates-02.jsonl").write_text("half an epo")  # as if the power had failed while writing
    again = train.run(SETTINGS, part, validation, tmp_path / "broken")
    assert [s["after_epoch"] for s in again["starts"]] == [0, 1] and [s["after_epoch"] for s in whole["starts"]] == [0]
    assert [e["validation"] for e in again["epochs"]] == [e["validation"] for e in whole["epochs"]]
    assert without_time(train.updates(tmp_path / "broken")) == without_time(train.updates(tmp_path / "whole"))
    for arm in ARMS:
        assert torch.equal(weights(tmp_path / "broken", arm.name), weights(tmp_path / "whole", arm.name))
    assert not (tmp_path / "broken" / "last.pt").exists()


@pytest.mark.parametrize("damage", ["last.pt", "both", "missing"])
def test_a_damaged_checkpoint_costs_one_more_epoch_and_not_the_run(tmp_path, damage):
    part, validation, settings = made_up_part(120), made_up_part(30, seed=9), replace(SETTINGS, epochs=3)
    whole = train.run(settings, part, validation, tmp_path / "whole")

    def stop(epoch):
        if epoch == 2:
            raise KeyboardInterrupt

    folder = tmp_path / "broken"
    with pytest.raises(KeyboardInterrupt):
        train.run(settings, part, validation, folder, after_epoch=stop)
    last, older = folder / "last.pt", folder / "last-1.pt"
    if damage == "missing":  # as if the computer had stopped between the two renames
        last.unlink()
    else:
        last.write_bytes(last.read_bytes()[:5000])
    if damage == "both":
        older.write_bytes(b"")
        with pytest.raises(RuntimeError, match="no checkpoint"):
            train.run(settings, part, validation, folder)
        return
    again = train.run(settings, part, validation, folder)
    assert [s["after_epoch"] for s in again["starts"]] == [0, 1]
    assert [e["validation"] for e in again["epochs"]] == [e["validation"] for e in whole["epochs"]] and without_time(train.updates(folder)) == without_time(train.updates(tmp_path / "whole"))
    assert all(torch.equal(weights(folder, a.name), weights(tmp_path / "whole", a.name)) for a in ARMS) and not last.exists() and not older.exists()


def test_a_finished_run_is_not_repeated_and_other_settings_are_refused(tmp_path):
    part, validation = made_up_part(60), made_up_part(20, seed=9)
    first = train.run(replace(SETTINGS, epochs=1), part, validation, tmp_path)
    assert train.run(replace(SETTINGS, epochs=1), None, None, tmp_path) == first
    with pytest.raises(ValueError, match="other settings"):
        train.run(replace(SETTINGS, epochs=1, warmup=5), part, validation, tmp_path)


def test_all_arms_see_the_same_groups_in_the_same_order(tmp_path):
    train.run(SETTINGS, made_up_part(120), made_up_part(20, seed=9), tmp_path)
    rows = train.updates(tmp_path)
    seen = {arm.name: [(r["epoch"], r["group"], r["update"], r["tokens"], r["rate"]) for r in rows if r["arm"] == arm.name] for arm in ARMS}
    assert seen["random"] == seen["length"] == seen["budget"] and len(seen["random"]) == 12
    first = {(r["epoch"], r["turn"]): r["arm"] for r in rows if r["position"] == 0}
    assert len(first) == 4 and len(set(first.values())) > 1


def test_without_dropout_all_strategies_learn_the_same(tmp_path):
    """The heart of the comparison: only rounding remains between the strategies."""
    settings = replace(SETTINGS, model=replace(SMALL, dropout=0.0))
    result = train.run(settings, made_up_part(120), made_up_part(20, seed=9), tmp_path)
    for epoch in result["epochs"]:
        losses = [v["loss"] for v in epoch["validation"].values()]
        assert max(losses) - min(losses) < 1e-4
    assert relative_error(weights(tmp_path, "budget"), weights(tmp_path, "random")) < 1e-3


def test_the_dropout_seed_is_the_only_difference_of_the_control(tmp_path):
    arms = (ARMS[0], replace(ARMS[0], name="same"), replace(ARMS[0], name="again", dropout_seed=1))
    train.run(replace(SETTINGS, arms=arms, epochs=1), made_up_part(120), made_up_part(20, seed=9), tmp_path)
    rows = {arm.name: [r["loss"] for r in train.updates(tmp_path) if r["arm"] == arm.name] for arm in arms}
    assert rows["random"] == rows["same"] and rows["random"] != rows["again"]


def test_an_update_reports_the_smoothed_loss():
    """0.9 for the right token and 0.1 for all together, as the protocol says."""
    training, part = train.Training(ARMS[2], replace(SETTINGS, model=replace(SMALL, dropout=0.0))), made_up_part(20)
    given, expected = teacher_forcing(pad(part.target))
    with torch.no_grad():
        log = training.model(pad(part.source), given).log_softmax(-1)[expected != PAD]
    by_hand = -(0.9 * log[torch.arange(len(log)), expected[expected != PAD]] + 0.1 * log.mean(-1)).mean().item()
    assert training.update(part, np.arange(20))["loss"] == pytest.approx(by_hand, rel=1e-5)


def test_the_clock_of_the_training_includes_everything(recorded):
    """Dividing the group, making the tensors, every batch, and the step; and it starts and stops after waiting for the device."""
    training = train.Training(train.Arm("a", train.Strategy("random", pairs=10), 1e-3), SETTINGS)
    order = recorded(train, "pad", training.model, training.optimizer)
    found = training.update(made_up_part(20), np.arange(20))
    assert "".join(order) == "wt" + "t" + 2 * "xxfbr" + "s" + "wt" and (found["seconds"], found["dividing_seconds"]) == (2.0, 1.0)


def test_the_optimizer_is_the_one_of_the_protocol():
    training = train.Training(ARMS[0], replace(SETTINGS, largest_gradient=0.01))
    found = training.update(made_up_part(20), np.arange(20))
    assert isinstance(training.optimizer, torch.optim.Adam) and (training.optimizer.defaults["betas"], training.optimizer.defaults["eps"]) == ((0.9, 0.98), 1e-9)
    assert found["gradient"] > 0.02 and together(p.grad for p in training.model.parameters()).norm() == pytest.approx(0.01, rel=1e-3)


def test_the_best_weights_stay_when_the_loss_rises_again(tmp_path, monkeypatch):
    losses, seen = [3.0, 2.0, 4.0], []

    def scores(model, validation):
        seen.append(together(model.state_dict().values()).clone())
        return losses[len(seen) - 1]

    monkeypatch.setattr(train.evaluate, "pair_scores", scores)
    monkeypatch.setattr(train.evaluate, "summary", lambda loss: {"loss": loss})
    result = train.run(replace(SETTINGS, epochs=3, arms=ARMS[:1]), made_up_part(60), made_up_part(10), tmp_path)
    assert result["best_epoch"] == {"random": 2} and torch.equal(weights(tmp_path), seen[1]) and not torch.equal(seen[1], seen[2])


def test_the_learning_rate_rises_and_then_falls():
    rates = [train.learning_rate(u, 1e-3, 400) for u in (1, 200, 400, 1600)]
    assert rates == pytest.approx([2.5e-6, 5e-4, 1e-3, 5e-4])


@pytest.mark.parametrize("arms", [3, 4])
def test_every_arm_has_every_position_equally_often(arms):
    orders = [train.order_of_turns(arms, t) for t in range(24)]
    assert len(set(orders)) == {3: 6, 4: 24}[arms]
    assert all(sum(o[p] == a for o in orders) == 24 // arms for a in range(arms) for p in range(arms))


def test_the_rules_for_the_pilot():
    rows = [{"arm": f"random-{n}", "seconds": s} for n, times in ((16, (3, 1, 2)), (32, (1, 9, 1.5)), (64, (2, 2, 2))) for s in times]
    assert train.fastest_class(rows) == 32
    with pytest.raises(ValueError, match="has not ended"):
        train.fastest_class(rows[:6])
    losses = {"rate-0.0005": (5, 4, 3.5), "rate-0.001": (4, 3, 3.2), "rate-0.002": (4, 3.1, 3.3)}
    result = {"epochs": [{"validation": {k: {"loss": v[i]} for k, v in losses.items()}} for i in range(3)], "best_epoch": {"rate-0.0005": 3, "rate-0.001": 2, "rate-0.002": 2}}
    assert train.chosen_rate(result) == (1e-3, 6)
    result["best_epoch"]["rate-0.001"] = 3  # the last one: the loss was still falling
    assert train.chosen_rate(result) == (1e-3, 20)
    many = {"epochs": [result["epochs"][1]] * 19, "best_epoch": {k: 18 for k in losses}}
    assert train.chosen_rate(many) == (1e-3, 20)


def test_the_final_runs_are_three_repeats_and_one_control():
    found = train.final_settings(32, 1e-3, 15)
    assert [s.seed for s in found] == [0, 1, 2] and train.PILOT_SEED not in train.SEEDS
    assert [[a.name for a in s.arms] for s in found] == [["random", "length", "budget", "random-again"]] + [["random", "length", "budget"]] * 2
    assert {a.strategy.name for s in found for a in s.arms} == {"random-32", "length-32", "budget-8192"}
    assert json.loads(json.dumps(train._facts(found[0])))["arms"][3]["dropout_seed"] == 1


def test_a_loss_that_is_not_a_number_stops_the_run():
    training = train.Training(ARMS[0], SETTINGS)
    with torch.no_grad():
        training.model.embedding.weight.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        training.update(made_up_part(20), np.arange(20))
