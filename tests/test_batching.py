import numpy as np
import pytest

from seq2seq_batching.batching import Strategy, by_length, pad, size_class, update_groups
from seq2seq_batching.config import PAD
from seq2seq_batching.work import attention_work, work

from .conftest import made_up_part

PART = made_up_part(1100, longest=128)
SOURCE, TARGET = PART.source_lengths, PART.target_lengths
STRATEGIES = [s for pairs in (4, 16, 32) for s in size_class(pairs).values()] + [Strategy("budget", budget=2048, attention=300_000), Strategy("budget", budget=1024, most_pairs=7)]
names = [f"{s.name}-{s.attention}-{s.most_pairs}" for s in STRATEGIES]


@pytest.mark.parametrize("strategy", STRATEGIES, ids=names)
def test_every_pair_is_in_exactly_one_batch(strategy):
    for group in update_groups(len(PART), seed=5, epoch=2):
        batches = strategy.divide(group, SOURCE, TARGET)
        assert sorted(np.concatenate(batches).tolist()) == sorted(group.tolist())
        assert all(len(b) for b in batches)


def test_groups_hold_every_pair_once_and_depend_only_on_seed_and_epoch():
    groups = update_groups(1100, seed=1, epoch=3)
    assert [len(g) for g in groups] == [512, 512, 76] and sorted(np.concatenate(groups).tolist()) == list(range(1100))
    again, other_epoch, other_seed = update_groups(1100, 1, 3), update_groups(1100, 1, 4), update_groups(1100, 2, 3)
    assert all(np.array_equal(a, b) for a, b in zip(groups, again))
    assert not np.array_equal(groups[0], other_epoch[0]) and not np.array_equal(groups[0], other_seed[0])


@pytest.mark.parametrize("strategy", STRATEGIES, ids=names)
def test_the_same_group_is_always_divided_in_the_same_way(strategy):
    group = update_groups(len(PART), 0, 0)[0]
    first, second = (strategy.divide(group, SOURCE, TARGET) for _ in range(2))
    assert len(first) == len(second) and all(np.array_equal(a, b) for a, b in zip(first, second))


def test_random_batches_keep_the_order_of_the_group():
    group = np.array([5, 1, 9, 0, 7])
    assert [b.tolist() for b in Strategy("random", pairs=2).divide(group, SOURCE, TARGET)] == [[5, 1], [9, 0], [7]]


def test_length_batches_are_sorted_by_the_longer_side():
    source, target = np.array([3, 9, 2, 9, 4]), np.array([8, 1, 2, 3, 4])
    assert by_length(np.array([4, 3, 2, 1, 0]), source, target).tolist() == [3, 1, 0, 4, 2]  # 3 before 1: equal length keeps the order of the group
    assert [b.tolist() for b in Strategy("length", pairs=2).divide(np.arange(5), source, target)] == [[1, 3], [0, 4], [2]]


@pytest.mark.parametrize("strategy", [s for s in STRATEGIES if s.kind == "budget"], ids=[n for n in names if n.startswith("budget")])
def test_budget_batches_respect_every_limit_and_are_as_large_as_possible(strategy):
    for group in update_groups(len(PART), 0, 0):
        batches = strategy.divide(group, SOURCE, TARGET)
        for batch, following in zip(batches, [*batches[1:], None]):
            n, s, t = len(batch), SOURCE[batch].max(), TARGET[batch].max()
            assert n <= strategy.most_pairs and n * (s + t) <= strategy.budget and 2 * n * t <= strategy.budget
            assert strategy.attention is None or attention_work(n, s, t) <= strategy.attention
            if following is not None:
                n, s, t = n + 1, max(s, SOURCE[following[0]]), max(t, TARGET[following[0]])
                assert (n > strategy.most_pairs or n * (s + t) > strategy.budget or 2 * n * t > strategy.budget
                        or (strategy.attention is not None and attention_work(n, s, t) > strategy.attention))


def test_a_pair_longer_than_the_budget_gets_its_own_batch():
    source, target = np.array([4, 90, 5, 70]), np.array([4, 80, 5, 60])
    batches = Strategy("budget", budget=40).divide(np.arange(4), source, target)
    assert [b.tolist() for b in batches] == [[1], [3], [2, 0]]


def test_all_strategies_of_a_class_have_the_same_largest_possible_batch():
    source = target = np.full(64, 128)
    for strategy in size_class(32).values():
        found = work(strategy.divide(np.arange(64), source, target), source, target)
        assert (found.largest_batch, found.largest_target, found.batches) == (8192, 4096, 2), strategy.name


@pytest.mark.parametrize("wrong", [dict(kind="random"), dict(kind="length", pairs=0), dict(kind="random", pairs=4, budget=9), dict(kind="budget", pairs=3), dict(kind="budget", budget=1),
                                   dict(kind="budget", budget=99, most_pairs=0), dict(kind="budget", budget=99, attention=0), dict(kind="other", pairs=3), dict(kind="length", pairs=3, attention=5)])
def test_impossible_strategies_are_refused(wrong):
    with pytest.raises(ValueError):
        Strategy(**wrong)


def test_an_empty_group_has_no_batches():
    assert all(s.divide(np.array([], dtype=int), SOURCE, TARGET) == [] for s in STRATEGIES)


def test_padding_is_on_the_right_and_empty_rows_are_refused():
    assert pad([np.array([5, 6, 7]), np.array([8])]).tolist() == [[5, 6, 7], [8, PAD, PAD]]
    for wrong in ([], [np.array([5]), np.array([], dtype=int)], [np.array([5, PAD])]):
        with pytest.raises(ValueError):
            pad(wrong)
