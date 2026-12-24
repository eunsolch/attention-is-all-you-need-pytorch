"""The same results on every device that PyTorch finds here."""
import pytest
import torch

from seq2seq_batching import devices
from seq2seq_batching.batching import Strategy, pad, size_class
from seq2seq_batching.config import PAD
from seq2seq_batching.decode import greedy
from seq2seq_batching.loss import accumulate
from seq2seq_batching.numerics import GRADIENT, OUTPUT, relative_error, together

from .conftest import made_up_part


@pytest.fixture(params=["mps", "cuda"])
def device(request):
    """Skips a device that is missing, or on which PyTorch itself calculates wrongly, as on the virtual GPU of CI."""
    name = request.param
    if not {"mps": torch.backends.mps.is_available, "cuda": torch.cuda.is_available}[name]():
        pytest.skip(f"no {name} device here")
    random = torch.Generator().manual_seed(0)
    x, weight = torch.randn(8, 65, 96, generator=random), torch.randn(288, 96, generator=random)
    operations = (lambda x, w: torch.nn.functional.linear(x, w), lambda x, w: x @ x.transpose(1, 2), lambda x, w: x.softmax(-1))
    wrong = max((f(x.to(name), weight.to(name)).cpu() - f(x, weight)).abs().max().item() for f in operations)
    if not wrong < 0.01:
        pytest.skip(f"PyTorch itself calculates wrongly on this {name} device, by up to {wrong}")
    return name


def test_results_and_gradients_agree_with_the_cpu(tiny, device):
    model, part = tiny.float(), made_up_part(24, longest=30)
    source, target = pad(part.source), pad(part.target)
    tokens = int(part.target_lengths.sum())
    reference = model(source, target[:, :-1])
    accumulate(model, [(source, target)], tokens)
    slopes = together(p.grad for p in model.parameters())
    model.to(device).zero_grad()
    found = model(source.to(device), target[:, :-1].to(device)).cpu()
    real = target[:, :-1] != PAD
    assert relative_error(found[real], reference[real]) < OUTPUT[torch.float32]
    for strategy in (Strategy("random", pairs=24), *size_class(4, longest=30).values()):
        model.zero_grad()
        batches = strategy.divide(torch.arange(24).numpy(), part.source_lengths, part.target_lengths)
        accumulate(model, [(pad([part.source[i] for i in b]).to(device), pad([part.target[i] for i in b]).to(device)) for b in batches], tokens)
        assert relative_error(together(p.grad for p in model.parameters()), slopes) < GRADIENT[torch.float32], strategy.name


def test_the_same_translations_as_on_the_cpu(tiny, device):
    model, source = tiny.float(), pad(made_up_part(12, longest=20).source)
    expected = greedy(model, source, 15)
    assert greedy(model.to(device), source.to(device), 15) == expected


def test_free_memory_is_returned_only_above_the_limit():
    if not torch.backends.mps.is_available():
        assert not devices.return_free_memory("cpu", most=0) and devices.reserved("cpu") is None
        pytest.skip("no mps device here")
    kept = torch.ones(1000, 1000, device="mps")
    gone = [torch.ones(n, 4_000_000, device="mps") for n in (1, 3, 5)]
    before = devices.reserved("mps")
    del gone
    assert not devices.return_free_memory("mps", most=before) and devices.reserved("mps") >= before  # PyTorch keeps freed memory
    assert devices.return_free_memory("mps", most=0) and devices.reserved("mps") < before and kept.sum().item() == 1e6


def test_a_training_step_returns_memory_after_every_batch(monkeypatch):
    from seq2seq_batching import train
    from seq2seq_batching.config import TransformerConfig

    asked = []
    monkeypatch.setattr(train, "return_free_memory", lambda device: asked.append(device) or True)
    settings = train.Settings(0, 1, (), model=TransformerConfig(vocab_size=61, width=8, heads=2, encoder_layers=1, decoder_layers=1, mlp_width=8, max_length=64), device="cpu")
    found = train.Training(train.Arm("a", Strategy("random", pairs=5), 1e-3), settings).update(made_up_part(20), torch.arange(20).numpy())
    assert len(asked) == found["batches"] == found["cleaned"] == 4
