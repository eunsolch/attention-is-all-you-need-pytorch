import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from seq2seq_batching.batching import pad
from seq2seq_batching.config import BOS, PAD, TransformerConfig
from seq2seq_batching.loss import loss_sum, teacher_forcing
from seq2seq_batching.model import FeedForward, MultiHeadAttention, Transformer, positions, source_mask, target_mask
from seq2seq_batching.numerics import GRADIENT, OUTPUT, relative_error

from . import reference
from .conftest import TINY, made_up_part


def batch(count=6, seed=3):
    part = made_up_part(count, longest=20, seed=seed)
    return pad(part.source), pad(part.target)


def compare(model):
    """Every stage of the model against nn.Transformer: the largest relative error at real tokens, and of every gradient."""
    source, target = batch()
    device, kind = model.embedding.weight.device, model.embedding.weight.dtype
    source, target = source.to(device), target.to(device)
    given, expected = teacher_forcing(target)
    theirs = reference.build(model)
    real_source, real_target = source != PAD, given != PAD
    said = expected != PAD  # a shorter row still shows <eos> to the decoder, where nothing is left to say
    causal = torch.ones(given.size(1), given.size(1), dtype=torch.bool, device=device).triu(1)
    x, y = model.embed(source).detach(), model.embed(given).detach()
    memory = theirs.encoder(x, src_key_padding_mask=~real_source)
    hidden = theirs.decoder(y, memory, tgt_mask=causal, tgt_key_padding_mask=~real_target, memory_key_padding_mask=~real_source)
    logits = F.linear(hidden, model.embedding.weight.detach())
    F.cross_entropy(logits[said], expected[said], reduction="sum").backward()
    our_memory = model.encode(source)
    our_hidden = model.decode(given, our_memory, source)
    our_logits = model.output(our_hidden)
    loss_sum(our_logits, expected).backward()
    token_loss = [F.cross_entropy(z[said], expected[said], reduction="none")[:, None] for z in (our_logits, logits)]
    errors = {"encoder": relative_error(our_memory[real_source], memory[real_source]), "decoder": relative_error(our_hidden[real_target], hidden[real_target]),
              "logits": relative_error(our_logits[real_target], logits[real_target]), "loss of each token": relative_error(*token_loss)}
    whole = theirs(x, y, tgt_mask=causal, src_key_padding_mask=~real_source, tgt_key_padding_mask=~real_target, memory_key_padding_mask=~real_source)
    assert torch.equal(whole, hidden)  # the two stacks are really what nn.Transformer calculates
    slopes = {name: relative_error(b.flatten(), a.flatten()) for name, a, b in reference.gradients(theirs, model)}
    return errors, slopes, kind


@pytest.mark.parametrize("kind", [torch.float64, torch.float32])
def test_every_stage_and_every_gradient_agrees_with_nn_transformer(tiny, kind):
    errors, slopes, kind = compare(tiny.to(kind))
    assert max(errors.values()) < OUTPUT[kind], errors
    assert max(slopes.values()) < GRADIENT[kind], max(slopes.items(), key=lambda s: s[1])


def test_the_comparison_covers_every_weight_of_the_layers(tiny):
    _, slopes, _ = compare(tiny)
    ours = sum(p.numel() for name, p in tiny.named_parameters() if name != "embedding.weight")
    theirs = reference.build(tiny)
    assert ours == sum(p.numel() for p in theirs.parameters())
    assert len(slopes) == sum(1 for _ in theirs.parameters())


def test_attention_agrees_with_multihead_attention(tiny):
    layer, source = tiny.decoder[1], batch()[0]
    ours, theirs = layer.enc_dec_attention, reference.build(tiny).decoder.layers[1].multihead_attn
    query, memory = torch.randn(6, 7, TINY.width, dtype=torch.float64), torch.randn(6, source.size(1), TINY.width, dtype=torch.float64)
    found, weights = theirs(query, memory, memory, key_padding_mask=source == PAD, average_attn_weights=False)
    assert relative_error(ours(query, memory, source_mask(source)), found) < OUTPUT[torch.float64]
    assert relative_error(ours.weights(query, memory, source_mask(source)), weights) < OUTPUT[torch.float64]
    assert torch.all(ours.weights(query, memory, source_mask(source)).masked_select((source == PAD)[:, None, None]) == 0)


def test_positions_follow_the_formula_of_the_paper():
    found = positions(50, 12)
    for place in (0, 1, 7, 49):
        for i in range(6):
            angle = place / 10_000 ** (2 * i / 12)
            assert found[place, 2 * i].item() == pytest.approx(math.sin(angle), abs=1e-15) and found[place, 2 * i + 1].item() == pytest.approx(math.cos(angle), abs=1e-15)


def test_embedding_is_scaled_and_shared_with_the_output(tiny):
    tokens = batch()[0]
    expected = tiny.embedding.weight[tokens] * math.sqrt(TINY.width) + positions(TINY.max_length, TINY.width)[: tokens.size(1)]
    assert relative_error(tiny.embed(tokens), expected) < 1e-6  # the buffer was made in float32
    hidden = torch.randn(2, 3, TINY.width, dtype=torch.float64)
    assert torch.equal(tiny.output(hidden), hidden @ tiny.embedding.weight.T)
    assert not any(p.shape == tiny.embedding.weight.shape and p is not tiny.embedding.weight for p in tiny.parameters())


def test_a_new_model_starts_without_a_preference():
    """The original started with embeddings 32 times larger than the positions: its first attention looked at one word only."""
    torch.manual_seed(0)
    config = TransformerConfig(vocab_size=1000, dropout=0.0)
    model, tokens = Transformer(config).eval(), torch.randint(4, 1000, (8, 24))
    words, places = model.embedding(tokens) * math.sqrt(config.width), model.positions[:24]
    assert 0.5 < (words.pow(2).mean().sqrt() / places.pow(2).mean().sqrt()).item() < 2
    x = model.embed(tokens)
    weights = model.encoder[0].self_attention.weights(x, x, source_mask(tokens))
    assert weights.max(-1).values.mean() < 0.3  # evenly spread would be 0.04
    given = torch.cat((torch.full((8, 1), BOS), tokens[:, :-1]), 1)
    loss = loss_sum(model(tokens, given), tokens) / tokens.numel()
    assert abs(loss.item() - math.log(1000)) < 1.5


def test_no_later_token_and_no_padding_changes_a_result(tiny):
    source, target = batch()
    given = target[:, :-1]
    before = tiny(source, given)
    changed = given.clone()
    changed[:, 4:] = torch.where(changed[:, 4:] == PAD, PAD, 7)
    assert torch.equal(tiny(source, changed)[:, :4], before[:, :4])
    longer = tiny(F.pad(source, (0, 9)), F.pad(given, (0, 5)))[:, : given.size(1)]
    assert relative_error(longer[given != PAD], before[given != PAD]) < OUTPUT[torch.float64]
    alone = tiny(source[2:3, : (source[2] != PAD).sum()], given[2:3, : (given[2] != PAD).sum()])
    assert relative_error(alone[0], before[2, : alone.size(1)]) < OUTPUT[torch.float64]


def test_masks_show_real_and_earlier_places():
    tokens = torch.tensor([[5, 6, PAD], [7, PAD, PAD]])
    assert source_mask(tokens).tolist() == [[[[True, True, False]]], [[[True, False, False]]]]
    assert target_mask(tokens)[0, 0].tolist() == [[True, False, False], [True, True, False], [True, True, False]]


def test_the_dropout_setting_reaches_every_place():
    """In the original, the positions kept 10% dropout whatever was asked for."""
    model = Transformer(TransformerConfig(vocab_size=50, width=16, heads=2, mlp_width=8, dropout=0.25))
    rates = [m.p for m in model.modules() if isinstance(m, nn.Dropout)]
    assert len(rates) == 1 + 3 * 2 + 3 * 3 and set(rates) == {0.25}
    source, target = batch()
    torch.manual_seed(0)
    without = Transformer(TINY).train()
    assert torch.equal(without(source, target), without(source, target))
    with_dropout = Transformer(TransformerConfig(**{**TINY.__dict__, "dropout": 0.1})).train()
    assert not torch.equal(with_dropout(source, target), with_dropout(source, target))
    assert torch.equal(with_dropout.eval()(source, target), with_dropout(source, target))


def test_dropout_acts_at_every_place_and_never_on_the_residual_path():
    """With a rate of 1, everything that passes through this place is gone."""
    torch.manual_seed(0)
    model = Transformer(TINY).train()
    tokens, x, memory = torch.randint(4, 61, (2, 5)), torch.randn(2, 5, TINY.width), torch.randn(2, 5, TINY.width)
    all_places = torch.ones(1, 1, 5, 5, dtype=torch.bool)
    encoder, decoder = model.encoder[0], model.decoder[0]
    model.dropout.p = encoder.dropout.p = decoder.dropout.p = 1.0
    assert not model.embed(tokens).any()
    assert torch.equal(encoder(x, all_places), encoder.layer_norm2(encoder.layer_norm1(x)))
    assert torch.equal(decoder(x, memory, all_places, all_places), decoder.layer_norm3(decoder.layer_norm2(decoder.layer_norm1(x))))
    for attention in (encoder.self_attention, decoder.self_attention, decoder.enc_dec_attention):
        attention.dropout.p = 1.0
        assert torch.equal(attention(x, memory, all_places), attention.w_o.bias.expand(2, 5, -1))


def test_the_width_of_the_feed_forward_part_can_be_set():
    """In the original it was always 2,048."""
    assert FeedForward(TINY).linear1.out_features == TINY.mlp_width == 40
    assert MultiHeadAttention(TINY).head_width == 8


def test_too_long_sequences_are_refused(tiny):
    tokens = torch.full((1, TINY.max_length + 1), 5)
    with pytest.raises(ValueError, match="max_length"):
        tiny(tokens, tokens[:, :3])
    with pytest.raises(ValueError, match="max_length"):
        tiny(tokens[:, :3], tokens)
    assert tiny(tokens[:, :-1], tokens[:, :-1]).shape == (1, TINY.max_length, TINY.vocab_size)
