import numpy as np
import pytest

from seq2seq_batching.batching import Strategy, size_class, update_groups
from seq2seq_batching.work import attention_work, work

from .conftest import made_up_part


def test_attention_work_counts_each_comparison_of_every_layer():
    pairs, source, target, layers = 3, 5, 7, (2, 4)
    counted = sum(1 for _ in range(pairs) for _ in range(layers[0]) for _ in range(source) for _ in range(source))
    counted += sum(1 for _ in range(pairs) for _ in range(layers[1]) for _ in range(target) for _ in range(target + source))
    assert attention_work(pairs, source, target, layers) == counted


def test_work_of_two_batches_by_hand():
    source, target = np.array([2, 4, 1]), np.array([3, 1, 5])
    found = work([np.array([0, 1]), np.array([2])], source, target, layers=(1, 1))
    assert (found.pairs, found.batches, found.real_source, found.real_target) == (3, 2, 7, 9)
    assert (found.padded_source, found.padded_target) == (2 * 4 + 1, 2 * 3 + 5)
    assert found.attention == 2 * (16 + 9 + 12) + (1 + 25 + 5) and found.largest_attention == 74
    assert (found.largest_batch, found.largest_target, found.shapes) == (14, 6, 2)
    assert found.padding == pytest.approx(1 - 16 / 20)


def test_equal_tokens_are_not_equal_attention_work():
    """4,096 places as 16 long or as 128 short rows: the same budget, but eight times the attention."""
    assert 16 * (128 + 128) == 128 * (16 + 16) and attention_work(16, 128, 128) == 8 * attention_work(128, 16, 16)


def test_a_length_limit_bounds_the_attention_of_a_budget():
    """With at most L tokens on each side, 3S² + 3T² + 3ST is at most 3L (S + T), so a batch stays below 3L x budget."""
    part = made_up_part(3000, longest=128)
    for group in update_groups(len(part), 0, 0):
        found = work(Strategy("budget", budget=4096).divide(group, part.source_lengths, part.target_lengths), part.source_lengths, part.target_lengths)
        assert found.largest_attention <= 3 * 128 * 4096


def test_all_strategies_process_the_same_real_tokens_and_sorting_saves_padding():
    part = made_up_part(1024, longest=128)
    for pairs in (16, 32, 64):
        found = {kind: work([b for g in update_groups(1024, 0, 0) for b in s.divide(g, part.source_lengths, part.target_lengths)], part.source_lengths, part.target_lengths)
                 for kind, s in size_class(pairs).items()}
        assert len({(w.pairs, w.real_source, w.real_target) for w in found.values()}) == 1
        assert max(found["length"].padding, found["budget"].padding) < 0.8 * found["random"].padding
