import numpy as np
import pytest
import torch

from seq2seq_batching.config import BOS, EOS, TransformerConfig
from seq2seq_batching.corpus import Pair
from seq2seq_batching.model import Transformer
from seq2seq_batching.prepare import Part

# Unusual values, so that a place that ignores one of them is noticed
TINY = TransformerConfig(vocab_size=61, width=24, heads=3, encoder_layers=2, decoder_layers=3, mlp_width=40, dropout=0.0, max_length=64)


@pytest.fixture
def tiny():
    """A small model in float64, so that rounding is far below every effect that a test looks for.

    LayerNorm starts with scale 1 and shift 0 and would hide mistakes in its place or number, so its weights are changed.
    """
    torch.manual_seed(0)
    model = Transformer(TINY).double().eval()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.LayerNorm):
                module.weight.add_(0.3 * torch.randn_like(module.weight))
                module.bias.add_(0.3 * torch.randn_like(module.bias))
    return model


def made_up_part(count: int = 200, longest: int = 40, seed: int = 0, vocabulary: int = TINY.vocab_size) -> Part:
    """Random tokens with lengths like those of real sentences: many short ones and a few long ones."""
    rng = np.random.default_rng(seed)
    base = rng.lognormal(2.2, 0.7, count)
    lengths = [np.clip(base * rng.lognormal(0, 0.2, count), 1, longest - 1).astype(int) for _ in range(2)]
    words = [[rng.integers(4, vocabulary, n) for n in side] for side in lengths]
    return Part([np.array([*w, EOS]) for w in words[0]], [np.array([BOS, *w, EOS]) for w in words[1]], ["Nobody-Nothing"] * count)


@pytest.fixture
def part():
    return made_up_part()


@pytest.fixture
def sentences():
    """A made-up corpus with the authors of the real split. No text of the real corpus is in this repository."""
    english = ["the small house stands near the river", "a dog runs through the garden", "she reads a long letter in the evening", "we wait for the next train", "the old man opens the window",
               "children play behind the school", "it rains all day", "he writes his name on the wall", "the ship leaves the harbour at night", "nobody answers the question"]
    german = ["das kleine Haus steht am Fluss", "ein Hund läuft durch den Garten", "sie liest am Abend einen langen Brief", "wir warten auf den nächsten Zug", "der alte Mann öffnet das Fenster",
              "Kinder spielen hinter der Schule", "es regnet den ganzen Tag", "er schreibt seinen Namen an die Wand", "das Schiff verlässt nachts den Hafen", "niemand beantwortet die Frage"]
    books = ("Bronte_X-One", "Tolstoy_X-Two_vol1", "Tolstoy_X-Two_vol2", "Carroll_X-Three", "Poe_X-Four", "Twain_X-Five")
    found = [Pair(f"{e} {i} {k}.", f"{g} {i} {k}.", book) for k, book in enumerate(books) for i in range(4) for e, g in zip(english, german)]
    return [*found, Pair("Yes.", "Ja.", "Bronte_X-One"), Pair("'Yes!'", "Gewiss.", "Twain_X-Five"), Pair("Well, well.", "Nun ja!", "Carroll_X-Three"), Pair("Hm.", "nun ja", "Twain_X-Five"),
            found[0], Pair("THE SMALL HOUSE stands near the river, 0 0", "Das kleine Haus steht am Fluss 0 0", "Tolstoy_X-Two_vol1")]
