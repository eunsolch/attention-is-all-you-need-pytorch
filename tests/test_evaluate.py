import math

import numpy as np
import pytest
import torch

from seq2seq_batching import evaluate
from seq2seq_batching.batching import pad
from seq2seq_batching.config import BOS, EOS, PAD
from seq2seq_batching.decode import greedy

from .conftest import made_up_part


def test_every_token_counts_the_same(tiny):
    part = made_up_part(70, longest=30)
    scores = evaluate.pair_scores(tiny, part)
    loss = right = 0
    for source, target in zip(part.source, part.target):
        logits = tiny(torch.tensor(source)[None], torch.tensor(target[:-1])[None])[0].log_softmax(-1)
        loss -= logits[torch.arange(len(target) - 1), torch.tensor(target[1:])].sum().item()
        right += (logits.argmax(-1) == torch.tensor(target[1:])).sum().item()
    tokens = int(part.target_lengths.sum())
    found = evaluate.summary(scores)
    assert found["tokens"] == tokens and found["loss"] == pytest.approx(loss / tokens, rel=1e-12) and found["accuracy"] == pytest.approx(right / tokens)
    assert found["perplexity"] == pytest.approx(math.exp(loss / tokens))


def test_the_summary_is_not_the_mean_of_pairs():
    assert evaluate.summary(np.array([[10.0, 1, 1], [9.0, 0, 9]]))["loss"] == pytest.approx(1.9)


def test_the_wrong_source_is_another_one_of_similar_length(tiny):
    part = made_up_part(200)
    other = evaluate.wrong_sources(part)
    assert sorted(other.tolist()) == list(range(200)) and (other != np.arange(200)).all()
    difference = np.abs(part.source_lengths[other] - part.source_lengths)
    assert np.median(difference) == 0 and np.sort(difference)[-2] <= 8
    assert np.array_equal(other, evaluate.wrong_sources(part))
    scores = evaluate.pair_scores(tiny, part, other)
    pair = 17
    swapped = made_up_part(200)
    swapped.source[pair] = part.source[other[pair]]
    alone = evaluate.pair_scores(tiny, swapped.take([pair]))
    assert scores[pair] == pytest.approx(alone[0])


class Words:
    def decode(self, tokens):
        return " ".join(map(str, tokens))


def test_translations_come_back_in_the_order_of_the_pairs(tiny):
    part = made_up_part(40, longest=12)
    texts = evaluate.translate(tiny, Words(), part)
    for i in (0, 7, 39):
        source = pad([part.source[i]])
        assert texts[i] == " ".join(map(str, greedy(tiny, source)[0]))
        assert len(texts[i].split()) <= 2 * len(part.source[i]) + 10
    assert not any(str(t) in x.split() for x in texts for t in (PAD, BOS, EOS))


def test_the_control_really_translates_the_other_source(tiny):
    part = made_up_part(40, longest=12)
    other = evaluate.wrong_sources(part)
    texts = evaluate.translate(tiny, Words(), part, other)
    assert texts == [Words().decode(greedy(tiny, pad([part.source[i]]))[0]) for i in other]
    assert texts != evaluate.translate(tiny, Words(), part)


def test_bleu_and_chrf_of_known_translations():
    pytest.importorskip("sacrebleu", reason='needs the "evaluation" extra')
    references = ["»Nein«, sagte er.", "Das Haus steht am Fluss.", "Wir warten auf den Zug."]
    perfect = evaluate.text_scores(references, references)
    assert perfect["bleu"] == pytest.approx(100) and perfect["chrf"] == pytest.approx(100) and "tok:intl" in perfect["bleu_signature"]
    worse = evaluate.text_scores(["»Nein«, sagte sie.", "Das Haus steht dort.", "Wir gehen."], references)
    assert 0 < worse["bleu"] < 100 and 0 < worse["chrf"] < 100
    short = evaluate.text_scores(["a b c d"], ["a b c d e f g h"])  # every word is right, but half of the sentence is missing
    assert short["bleu"] == pytest.approx(100 * math.exp(-1), abs=1e-3)
    low, high = evaluate.bootstrap(references * 10, ["ganz anders", "Das Haus steht dort.", "Wir gehen."] * 10, references * 10, samples=100)["bleu"]
    assert 0 < low <= high <= 100
    same = evaluate.bootstrap(references, references, references, samples=20)
    assert same == {"bleu": [0, 0], "chrf": [0, 0]}


def test_the_interval_is_that_of_whole_new_samples():
    pytest.importorskip("sacrebleu", reason='needs the "evaluation" extra')
    rng = np.random.default_rng(1)
    references = [" ".join(rng.choice(list("abcdefgh"), 9)) for _ in range(30)]
    texts, other = ([" ".join(w if rng.random() < keep else "x" for w in r.split()) for r in references] for keep in (0.9, 0.7))
    metric, differences = evaluate.text_metrics()["bleu"], []
    for draw in np.random.default_rng(5).integers(0, 30, (50, 30)):
        a, b = (metric.corpus_score([x[i] for i in draw], [[references[i] for i in draw]]).score for x in (texts, other))
        differences.append(a - b)
    assert evaluate.bootstrap(texts, other, references, samples=50, seed=5)["bleu"] == pytest.approx(np.percentile(differences, (2.5, 97.5)), abs=1e-3)
