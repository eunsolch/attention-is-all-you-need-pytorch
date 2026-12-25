import io
import json
import os
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from seq2seq_batching import corpus, prepare
from seq2seq_batching.config import BOS, EOS, PAD, SPECIAL_TOKENS, UNK
from seq2seq_batching.corpus import Pair


def sides(pairs):
    return {prepare.plain(p.source) for p in pairs} | {prepare.plain(p.target) for p in pairs}


def test_no_author_and_no_sentence_is_in_two_parts(sentences):
    parts, removed = prepare.split(sentences)
    authors = [{prepare.author(p.book) for p in parts[name]} for name in prepare.PARTS]
    assert authors == [{"Bronte", "Tolstoy"}, {"Carroll", "Poe"}, {"Twain"}]
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert not sides(parts[a]) & sides(parts[b])
    assert removed == {"train_shares_a_side": 1, "train_duplicates": 2, "validation_shares_a_side_with_test": 1}
    assert len(parts["test"]) == sum(prepare.author(p.book) == "Twain" for p in sentences)  # the test part stays complete
    assert sum(map(len, parts.values())) + sum(removed.values()) == len(sentences)


def test_validation_sentences_leave_the_training_part_too():
    twain, carroll = Pair("one", "eins", "Twain_X-Five"), Pair("Well, well.", "Nun ja!", "Carroll_X-Three")
    stays = Pair("two", "zwei", "Bronte_X-One")
    parts, removed = prepare.split([Pair("Well, well!", "Na gut.", "Bronte_X-One"), Pair("Fine.", "Nun ja.", "Bronte_X-One"), stays, twain, carroll])
    assert parts == {"train": [stays], "validation": [carroll], "test": [twain]} and removed["train_shares_a_side"] == 2


def test_of_equal_pairs_the_first_one_stays():
    pairs = [Pair("A b.", "C d.", "Hugo_X-One"), Pair("x", "y", "Hugo_X-One"), Pair("a B", "c, d", "Kafka_X-Two"), Pair("a b", "other", "Kafka_X-Two")]
    assert prepare.split(pairs)[0]["train"] == [pairs[0], pairs[1], pairs[3]]


def test_a_changed_corpus_is_refused():
    with pytest.raises(ValueError, match="has changed"):
        corpus.check(b"something else")
    assert corpus.check(b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == b"abc"


def archive(english, german, ids):
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as z:
        for end, lines in (("en", english), ("de", german), ("ids", ids)):
            z.writestr(f"{corpus.NAME}.{end}", "".join(line + "\n" for line in lines))
    return content.getvalue()


def test_the_archive_gives_pairs_with_their_book():
    ids = ["de/Twain_Mark-Tom_Sawyer.xml.gz\ten/Twain_Mark-Tom_Sawyer.xml.gz\ts1\ts1"] * 2
    assert corpus.read(archive(["One.", "Two."], ["Eins.", "Zwei."], ids)) == [Pair("One.", "Eins.", "Twain_Mark-Tom_Sawyer"), Pair("Two.", "Zwei.", "Twain_Mark-Tom_Sawyer")]
    with pytest.raises(ValueError, match="lines"):
        corpus.read(archive(["One."], ["Eins.", "Zwei."], ids))


def test_a_part_survives_saving(tmp_path):
    part = prepare.Part([np.array([5, EOS]), np.array([7, 8, EOS])], [np.array([BOS, 9, 9, EOS]), np.array([BOS, 4, EOS])], ["B-b", "A-a"])
    part.save(tmp_path / "x.npz")
    again = prepare.Part.load(tmp_path / "x.npz")
    assert [s.tolist() for s in again.source] == [[5, EOS], [7, 8, EOS]] and [t.tolist() for t in again.target] == [[BOS, 9, 9, EOS], [BOS, 4, EOS]] and again.books == ["B-b", "A-a"]
    assert again.source_lengths.tolist() == [2, 3] and again.target_lengths.tolist() == [3, 2]
    assert again.take([1]).books == ["A-a"]


@pytest.fixture
def tokenizers():
    return pytest.importorskip("tokenizers", reason='needs the "data" extra')


def test_the_vocabulary_knows_only_the_training_part(tokenizers, sentences, tmp_path):
    odd = [Pair("quixotic zebras", "Ölförderung Ärger ß", "Twain_X-Five"), Pair("žluťoučký kůň", "ďábelské ódy", "Poe_X-Four")]
    facts = prepare.prepare([*sentences, *odd], tmp_path, vocabulary=300)
    alone = prepare.train_tokenizer([t for p in prepare.split(sentences)[0]["train"] for t in (p.source, p.target)], 300)
    tokenizer = tokenizers.Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    assert tokenizer.to_str() == alone.to_str()  # other sentences in the other parts change nothing, and training is repeatable
    assert [tokenizer.id_to_token(i) for i in range(4)] == list(SPECIAL_TOKENS)
    assert facts["validation"]["unknown_tokens"] > 0 and facts["train"]["unknown_tokens"] == 0


def test_prepared_parts_have_the_right_form(tokenizers, sentences, tmp_path):
    facts = prepare.prepare(sentences, tmp_path, vocabulary=300, longest=12)
    tokenizer = tokenizers.Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    for name in prepare.PARTS:
        part = prepare.Part.load(tmp_path / f"{name}.npz")
        assert facts[name]["pairs"] == len(part) and facts[name]["target_tokens"] == part.target_lengths.sum()
        assert all(s[-1] == EOS and PAD not in s and BOS not in s for s in part.source)
        assert all(t[0] == BOS and t[-1] == EOS and PAD not in t for t in part.target)
        if name == "validation":
            texts = json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8"))
            assert tokenizer.decode(part.target[3][1:-1].tolist()) == texts[3][1]
    train = prepare.Part.load(tmp_path / "train.npz")
    assert max(train.source_lengths.max(), train.target_lengths.max()) <= 12 < facts["test"]["target_length"]["p100"]
    assert 0 < len(train) < facts["train_before_length_limit"]["pairs"]
    with np.load(tmp_path / "lengths.npz") as f:
        assert f["source"].tolist() == train.source_lengths.tolist() and f["target"].tolist() == train.target_lengths.tolist()


def test_a_pair_of_exactly_the_longest_length_stays(tokenizers, sentences, tmp_path):
    prepare.prepare(sentences, tmp_path / "all", vocabulary=300, longest=10_000)
    everything = prepare.Part.load(tmp_path / "all" / "train.npz")
    longer = np.maximum(everything.source_lengths, everything.target_lengths)
    limit = int(np.median(longer))
    prepare.prepare(sentences, tmp_path / "some", vocabulary=300, longest=limit)
    some = prepare.Part.load(tmp_path / "some" / "train.npz")
    assert (longer == limit).any() and np.array_equal(some.source_lengths, everything.source_lengths[longer <= limit])


def test_german_letters_survive_the_tokenizer(tokenizers):
    tokenizer = prepare.train_tokenizer(["schöne grüße aus köln", "die straße ist naß", "ein kleines haus"] * 3, 80)
    ids = tokenizer.encode("schöne straße").ids
    assert UNK not in ids and tokenizer.decode(ids) == "schöne straße"


@pytest.mark.parametrize("module", ["corpus", "prepare"])
def test_help_downloads_nothing(module, tmp_path):
    env = {**os.environ, "SEQ2SEQ_DATA": str(tmp_path), "https_proxy": "http://127.0.0.1:9"}  # nobody listens there
    found = subprocess.run([sys.executable, "-m", f"seq2seq_batching.{module}", "--help"], env=env, capture_output=True, text=True)
    assert found.returncode == 0 and "usage" in found.stdout and not list(tmp_path.iterdir())


def test_a_missing_package_is_noticed_before_the_download(monkeypatch):
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    monkeypatch.setattr(prepare.corpus, "fetch", lambda: pytest.fail("downloaded first"))
    with pytest.raises(ImportError):
        prepare.main([])
