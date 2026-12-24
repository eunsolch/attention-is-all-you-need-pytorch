import math

import torch

from seq2seq_batching.numerics import relative_error, together


def test_the_largest_error_counts_and_nan_is_never_hidden():
    reference = torch.tensor([[3.0, 4.0], [0.0, 1.0]])
    assert relative_error(torch.tensor([[3.0, 4.0], [0.0, 2.0]]), reference) == 1.0
    assert relative_error(reference, reference) == 0
    assert relative_error(torch.tensor([[3.0, math.nan], [0.0, 1.0]]), reference) == math.inf


def test_together_keeps_every_number():
    assert together([torch.tensor([[1.0, 2.0]]), torch.tensor([3.0])]).tolist() == [1, 2, 3]
