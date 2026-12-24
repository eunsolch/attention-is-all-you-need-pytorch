import copy
import math

import pytest
import torch
import torch.nn.functional as F

from seq2seq_batching.batching import Strategy, pad, size_class
from seq2seq_batching.config import PAD
from seq2seq_batching.loss import accumulate, loss_sum, teacher_forcing
from seq2seq_batching.numerics import GRADIENT, relative_error, together

from .conftest import made_up_part

PART = made_up_part(96, longest=30)
TOKENS = int(PART.target_lengths.sum())
WAYS = [Strategy("random", pairs=96), *size_class(8).values(), Strategy("random", pairs=5), Strategy("length", pairs=5), Strategy("budget", budget=300), Strategy("budget", budget=300, attention=9000)]


def tensors(strategy, device="cpu"):
    return [(pad([PART.source[i] for i in b]).to(device), pad([PART.target[i] for i in b]).to(device)) for b in strategy.divide(torch.randperm(96, generator=torch.Generator().manual_seed(4)).numpy(), PART.source_lengths, PART.target_lengths)]


def gradient(model, strategy, smoothing=0.0):
    model.zero_grad()
    loss = accumulate(model, tensors(strategy, model.embedding.weight.device), TOKENS, smoothing)
    return loss.item(), together(p.grad for p in model.parameters())


def test_teacher_forcing_shifts_by_one():
    given, expected = teacher_forcing(torch.tensor([[1, 8, 9, 2], [1, 7, 2, PAD]]))
    assert given.tolist() == [[1, 8, 9], [1, 7, 2]] and expected.tolist() == [[8, 9, 2], [7, 2, PAD]]


def test_the_loss_counts_every_real_token_once_and_no_padding():
    logits, expected = torch.randn(2, 3, 11, dtype=torch.float64), torch.tensor([[8, 9, 2], [7, 2, PAD]])
    by_hand = -sum(logits[r, c].log_softmax(-1)[expected[r, c]] for r, c in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1)))
    assert loss_sum(logits, expected).item() == pytest.approx(by_hand.item(), rel=1e-14)
    changed = logits.clone()
    changed[1, 2] = 1000.0
    assert loss_sum(changed, expected) == loss_sum(logits, expected) and loss_sum(changed, expected, 0.1) == loss_sum(logits, expected, 0.1)


@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_every_division_gives_the_loss_and_gradient_of_one_big_batch(tiny, smoothing):
    loss, reference = gradient(tiny, WAYS[0], smoothing)
    for strategy in WAYS[1:]:
        found, slopes = gradient(tiny, strategy, smoothing)
        assert found == pytest.approx(loss, rel=1e-13), strategy.name
        assert relative_error(slopes, reference) < GRADIENT[torch.float64], strategy.name


def test_in_float32_too(tiny):
    _, reference = gradient(tiny.float(), WAYS[0])
    for strategy in WAYS[1:]:
        assert relative_error(gradient(tiny, strategy)[1], reference) < GRADIENT[torch.float32], strategy.name


def test_every_division_gives_the_same_weights_after_a_step(tiny):
    """In float64. Adam divides by the size of the gradient, so in float32 it would enlarge the rounding of tiny gradients."""
    after = []
    for strategy in WAYS:
        model = copy.deepcopy(tiny)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-9)
        accumulate(model, tensors(strategy), TOKENS)
        optimizer.step()
        after.append(together(a - b for a, b in zip(model.parameters(), tiny.parameters())))
    assert after[0].norm() > 0.01
    for strategy, change in zip(WAYS[1:], after[1:]):
        assert relative_error(change, after[0]) < 1e-9, strategy.name


def test_the_mean_of_batch_means_is_a_different_gradient(tiny):
    """The original averaged the losses of its batches in this way. With sorted batches the mistake is much larger."""
    _, reference = gradient(tiny, WAYS[0])
    error = {}
    for strategy in (Strategy("random", pairs=8), Strategy("length", pairs=8)):
        tiny.zero_grad()
        batches = tensors(strategy)
        for source, target in batches:
            given, expected = teacher_forcing(target)
            (F.cross_entropy(tiny(source, given).flatten(0, 1), expected.flatten(), ignore_index=PAD) / len(batches)).backward()
        error[strategy.kind] = relative_error(together(p.grad for p in tiny.parameters()), reference)
    assert error["random"] > 0.02 and error["length"] > 3 * error["random"]


def test_label_smoothing_has_the_value_of_its_formula():
    logits = torch.randn(2, 3, 11, dtype=torch.float64, requires_grad=True)
    target = torch.tensor([[1, 8, 9, 2], [1, 7, 2, PAD]])
    log = logits.detach().log_softmax(-1)
    real = [(r, c) for r in range(2) for c in range(3) if target[r, c + 1] != PAD]
    by_hand = -sum(0.9 * log[r, c, target[r, c + 1]] + 0.1 * log[r, c].mean() for r, c in real) / len(real)
    found = accumulate(lambda source, given: logits, [(target, target)], len(real), smoothing=0.1)
    assert found.item() == pytest.approx(by_hand.item(), rel=1e-12)


def test_dropout_makes_the_divisions_equal_only_on_average(tiny):
    for module in tiny.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.1
    tiny.train()
    torch.manual_seed(0)
    first, second = gradient(tiny, WAYS[1])[1], gradient(tiny, WAYS[2])[1]
    assert relative_error(second, first) > 0.05


def test_an_empty_group_is_refused(tiny):
    with pytest.raises(ValueError):
        accumulate(tiny, [], 1)


def test_a_uniform_guess_has_the_loss_of_the_vocabulary():
    assert loss_sum(torch.zeros(1, 4, 61), torch.full((1, 4), 9)).item() / 4 == pytest.approx(math.log(61), rel=1e-6)
