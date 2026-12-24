"""How good a trained model is: loss, perplexity and accuracy with the right previous tokens, BLEU and chrF of real translations.

The first three say how well the model guesses the next token when it is shown the correct beginning. Only BLEU and chrF judge
sentences that the model wrote by itself.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .batching import Strategy, pad
from .config import PAD
from .decode import greedy
from .loss import teacher_forcing
from .model import Transformer
from .prepare import Part

BATCHES = Strategy("budget", budget=16384)  # sorted batches save time here too; every pair counts the same in the result


@torch.inference_mode()
def pair_scores(model: Transformer, part: Part, source_of: np.ndarray | None = None) -> np.ndarray:
    """For each pair: the sum of its token losses, its right tokens, its tokens. ``source_of`` gives every pair another source."""
    model.eval()
    device, chosen = model.embedding.weight.device, np.arange(len(part)) if source_of is None else source_of
    found, lengths = np.zeros((len(part), 3)), part.source_lengths[chosen]
    for batch in BATCHES.divide(np.arange(len(part)), lengths, part.target_lengths):
        source, target = pad([part.source[chosen[i]] for i in batch]).to(device), pad([part.target[i] for i in batch]).to(device)
        given, expected = teacher_forcing(target)
        logits = model(source, given)
        real = expected != PAD
        right = ((logits.argmax(-1) == expected) & real).sum(1)
        losses = F.cross_entropy(logits.flatten(0, 1), expected.flatten(), ignore_index=PAD, reduction="none").view_as(expected).sum(1)
        found[batch] = torch.stack((losses, right, real.sum(1)), dim=1).cpu().numpy()
    return found


def summary(scores: np.ndarray) -> dict[str, float]:
    """Every token counts the same, whatever pair or batch it was in."""
    loss, right, tokens = scores.sum(0).tolist()
    return {"loss": loss / tokens, "perplexity": math.exp(loss / tokens), "accuracy": right / tokens, "tokens": int(tokens)}


def translate(model: Transformer, tokenizer, part: Part, source_of: np.ndarray | None = None) -> list[str]:
    model.eval()
    device, chosen = model.embedding.weight.device, np.arange(len(part)) if source_of is None else source_of
    lengths, texts = part.source_lengths[chosen], [""] * len(part)
    for batch in BATCHES.divide(np.arange(len(part)), lengths, lengths):
        for place, tokens in zip(batch, greedy(model, pad([part.source[chosen[i]] for i in batch]).to(device))):
            texts[place] = tokenizer.decode(tokens)
    return texts


def wrong_sources(part: Part, seed: int = 0) -> np.ndarray:
    """For every pair the source of another pair of almost the same length. A model that ignores the source would not notice."""
    order = np.lexsort((np.random.default_rng(seed).random(len(part)), part.source_lengths))
    found = np.empty(len(part), dtype=np.int64)
    found[order] = np.roll(order, 1)
    return found


def text_metrics():
    """BLEU with international tokenization, because German books use » and «, and chrF. The settings are part of the signature."""
    from sacrebleu.metrics import BLEU, CHRF

    return {"bleu": BLEU(tokenize="intl"), "chrf": CHRF()}


def text_scores(texts: Sequence[str], references: Sequence[str]) -> dict[str, float | str]:
    found = {}
    for name, metric in text_metrics().items():
        found[name] = round(metric.corpus_score(list(texts), [list(references)]).score, 4)
        found[f"{name}_signature"] = str(metric.get_signature())
    return found


def bootstrap(texts: Sequence[str], other: Sequence[str], references: Sequence[str], samples: int = 1000, seed: int = 0) -> dict[str, list[float]]:
    """95% interval for the difference in BLEU and chrF between two sets of translations, from sentences drawn again at random."""
    found, rng = {}, np.random.default_rng(seed)
    draws = rng.integers(0, len(references), (samples, len(references)))
    for name, metric in text_metrics().items():
        a, b = (np.array(metric._extract_corpus_statistics(list(x), [list(references)]), dtype=np.float64) for x in (texts, other))
        difference = [metric._compute_score_from_stats(a[d].sum(0).tolist()).score - metric._compute_score_from_stats(b[d].sum(0).tolist()).score for d in draws]
        found[name] = [round(float(x), 4) for x in np.percentile(difference, (2.5, 97.5))]
    return found
