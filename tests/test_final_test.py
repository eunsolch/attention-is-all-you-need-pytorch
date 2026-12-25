import itertools
import json

import pytest

from seq2seq_batching import evaluate, final_test, prepare, train
from seq2seq_batching.config import TransformerConfig

from .conftest import made_up_part

SMALL = TransformerConfig(vocab_size=300, width=16, heads=2, encoder_layers=1, decoder_layers=1, mlp_width=32, dropout=0.1, max_length=96)


def test_the_whole_path_from_sentences_to_the_test_result(tmp_path, sentences, monkeypatch):
    pytest.importorskip("tokenizers", reason='needs the "data" extra')
    pytest.importorskip("sacrebleu", reason='needs the "evaluation" extra')
    monkeypatch.setattr(train, "_wait_for_power", lambda: None)
    prepared, runs = tmp_path / "prepared", tmp_path / "runs"
    prepare.prepare(sentences, prepared, vocabulary=300, longest=60)
    part, validation = prepare.Part.load(prepared / "train.npz"), prepare.Part.load(prepared / "validation.npz")
    settings = [train.Settings(s.seed, 1, s.arms, warmup=1, turns=1, model=SMALL, device="cpu") for s in train.final_settings(16, 0.05, 1)]  # so fast that every arm ends with other weights
    monkeypatch.setattr(evaluate, "bootstrap", lambda texts, other, references: [list(texts), list(other), list(references)])
    for s in settings[:2]:
        train.run(s, part, validation, runs / f"final-{s.seed}")
    with pytest.raises(FileNotFoundError, match="final-2"):
        final_test.run(runs, prepared, "cpu")
    assert not (runs / "test.json").exists()
    train.run(settings[2], part, validation, runs / "final-2")
    result = final_test.run(runs, prepared, "cpu")
    assert result["models"].keys() == {f"{a}-{s}" for s in range(3) for a in ("random", "length", "budget")} | {"random-again-0"}
    recorded = {f"{arm}-{s}": v["loss"] for s in range(3) for arm, v in json.loads((runs / f"final-{s}" / "run.json").read_text())["epochs"][0]["validation"].items()}
    assert min(abs(a - b) for a, b in itertools.combinations(recorded.values(), 2)) > 1e-4
    assert {name: m["validation"]["right_source"]["loss"] for name, m in result["models"].items()} == pytest.approx(recorded, rel=1e-6)  # really the saved weights of each arm
    written, references = json.loads((runs / "translations.json").read_text()), [german for _, german in json.loads((prepared / "test.json").read_text())]
    for name, m in result["models"].items():  # the interval is that of the right source minus the wrong one, and of the strategy minus random batches
        assert m["test"]["right_minus_wrong_95"] == [written[name]["test"]["right"], written[name]["test"]["wrong"], references]
    for name, found in result["against_random_95"].items():
        assert found == [written[name]["test"]["right"], written[f"random-{name[-1]}"]["test"]["right"], references]
    assert result["models"]["budget-1"]["test"]["right_source"]["tokens"] == prepare.Part.load(prepared / "test.npz").target_lengths.sum()
    assert len(result["examples"]) == final_test.EXAMPLES and result["against_random_95"].keys() == {"length-0", "budget-0", "random-again-0", "length-1", "budget-1", "length-2", "budget-2"}
    with pytest.raises(FileExistsError, match="already opened"):
        final_test.run(runs, prepared, "cpu")


class Words:
    def decode(self, tokens):
        return " ".join(map(str, tokens))


def test_the_control_uses_the_wrong_sources(tiny):
    pytest.importorskip("sacrebleu", reason='needs the "evaluation" extra')
    part = made_up_part(40, longest=12)
    other = evaluate.wrong_sources(part)
    result, texts = final_test.judge(tiny, Words(), part, [" ".join(map(str, t[1:-1])) for t in part.target])
    assert texts["wrong"] == [texts["right"][i] for i in other] != texts["right"]
    assert result["wrong_source"]["loss"] == pytest.approx(evaluate.summary(evaluate.pair_scores(tiny, part, other))["loss"]) != result["right_source"]["loss"]


def test_examples_are_chosen_by_chance_and_length_only():
    sources = [" ".join(["word"] * n) for n in range(1, 40)] * 3
    chosen = final_test.examples(sources)
    assert chosen == final_test.examples(sources) and len(set(chosen)) == 6 and all(6 <= len(sources[i].split()) <= 14 for i in chosen)
