import numpy as np
import pytest
import torch
import torch.nn.functional as F

from seq2seq_batching.batching import pad
from seq2seq_batching.config import BOS, EOS, PAD
from seq2seq_batching.decode import greedy
from seq2seq_batching.loss import loss_sum, teacher_forcing

from .conftest import made_up_part


def test_each_step_is_the_best_token_of_the_whole_sequence(tiny):
    source = pad(made_up_part(5, longest=15).source)
    for row, tokens in zip(source, greedy(tiny, source, most_tokens=12)):
        given = torch.tensor([[BOS, *tokens]])
        logits = tiny(row[row != PAD][None], given)
        logits[..., [PAD, BOS]] = float("-inf")
        best = logits[0].argmax(-1).tolist()
        assert best[: len(tokens)] == tokens and (len(tokens) == 12 or best[len(tokens)] == EOS)


def test_padding_and_the_start_token_are_never_chosen(tiny, monkeypatch):
    source, output = pad(made_up_part(5, longest=15).source), tiny.output
    expected = greedy(tiny, source, 12)

    def tempting(x):
        logits = output(x).clone()
        logits[..., [PAD, BOS]] = 1e6
        return logits

    monkeypatch.setattr(tiny, "output", tempting)
    assert greedy(tiny, source, 12) == expected


def test_a_batch_translates_like_single_sentences(tiny):
    source = pad(made_up_part(6, longest=20, seed=2).source)
    assert greedy(tiny, source, 10) == [greedy(tiny, row[row != PAD][None], 10)[0] for row in source]


def test_a_translation_ends_after_twice_the_source_and_ten_more(tiny, monkeypatch):
    source, output = pad([np.array([7, EOS]), np.array([7, 8, 9, 10, EOS]), np.full(40, 7)]), tiny.output

    def never_ending(x):
        logits = output(x).clone()
        logits[..., EOS] = float("-inf")
        return logits

    monkeypatch.setattr(tiny, "output", never_ending)
    assert [len(t) for t in greedy(tiny, source)] == [14, 20, tiny.config.max_length]


def test_a_trained_model_reverses_a_sequence_and_stops():
    """The whole path: train on a small task until it is solved, then decode. A wrong mask, shift or <eos> makes this impossible."""
    from seq2seq_batching.config import TransformerConfig
    from seq2seq_batching.model import Transformer

    torch.manual_seed(0)
    model = Transformer(TransformerConfig(vocab_size=12, width=32, heads=2, encoder_layers=1, decoder_layers=1, mlp_width=64, dropout=0.0, max_length=16))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

    def rows(count):
        words = [torch.randint(4, 12, (int(n),)) for n in torch.randint(2, 6, (count,))]
        return pad([F.pad(w, (0, 1), value=EOS).numpy() for w in words]), pad([torch.tensor([BOS, *w.flip(0), EOS]).numpy() for w in words])

    for _ in range(400):
        source, target = rows(64)
        given, expected = teacher_forcing(target)
        optimizer.zero_grad()
        (loss_sum(model(source, given), expected) / (expected != PAD).sum()).backward()
        optimizer.step()
    source, target = rows(50)
    found = greedy(model.eval(), source)
    right = sum(tokens == [t for t in row if t > EOS] for tokens, row in zip(found, target.tolist()))
    assert right >= 45


def test_wrong_use_is_refused(tiny):
    source = pad(made_up_part(2, longest=8).source)
    with pytest.raises(ValueError, match="eval"):
        greedy(tiny.train(), source)
    for limit in (0, 65):
        with pytest.raises(ValueError):
            greedy(tiny.eval(), source, limit)
