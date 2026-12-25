"""From sentence pairs to numbers: split by author, vocabulary from the training part, and statistics.

    python -m seq2seq_batching.prepare      # writes everything to the local data folder, less than a minute

Of what this command writes, only counts and lengths are published (docs/results), never text.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from . import corpus
from .config import BOS, EOS, SPECIAL_TOKENS, UNK
from .corpus import Pair

# Whole authors, so that no book is in two parts. All three were English authors, which fits the direction English to German.
VALIDATION_AUTHORS, TEST_AUTHORS = ("Carroll", "Poe"), ("Twain",)
PARTS = ("train", "validation", "test")
VOCABULARY = 8000
LONGEST = 128  # tokens on each side, for training pairs only


def author(book: str) -> str:
    return book.split("_")[0]


def plain(text: str) -> str:
    """For comparing sentences: without case, punctuation and repeated spaces."""
    return " ".join(re.sub(r"[^\w ]", " ", text.lower()).split())


def split(pairs: Sequence[Pair]) -> tuple[dict[str, list[Pair]], dict[str, int]]:
    """The three parts, and how many pairs were left out for which reason.

    Many short sentences, such as "Yes.", stand in several books. A training pair leaves if either of its sides also stands in
    the validation or test part, and a validation pair if either side stands in the test part. The test part stays complete.
    """
    parts: dict[str, list[Pair]] = {name: [] for name in PARTS}
    for pair in pairs:
        who = author(pair.book)
        parts["test" if who in TEST_AUTHORS else "validation" if who in VALIDATION_AUTHORS else "train"].append(pair)
    sides = {name: ({plain(p.source) for p in found}, {plain(p.target) for p in found}) for name, found in parts.items()}

    def stands_in(pair: Pair, *names: str) -> bool:
        return any(plain(pair.source) in sides[n][0] or plain(pair.target) in sides[n][1] for n in names)

    validation = [p for p in parts["validation"] if not stands_in(p, "test")]
    separate = [p for p in parts["train"] if not stands_in(p, "validation", "test")]
    first: dict[tuple[str, str], Pair] = {}
    for pair in separate:
        first.setdefault((plain(pair.source), plain(pair.target)), pair)
    unique = list(first.values())
    counts = {"train_shares_a_side": len(parts["train"]) - len(separate), "train_duplicates": len(separate) - len(unique),
              "validation_shares_a_side_with_test": len(parts["validation"]) - len(validation)}
    return {"train": unique, "validation": validation, "test": parts["test"]}, counts


def train_tokenizer(texts: Iterable[str], size: int = VOCABULARY):
    """Byte pair encoding for both languages together. The same texts always give the same vocabulary."""
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    tokenizer = Tokenizer(models.BPE(unk_token=SPECIAL_TOKENS[UNK]))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer, tokenizer.decoder = pre_tokenizers.Metaspace(), decoders.Metaspace()
    tokenizer.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=size, special_tokens=list(SPECIAL_TOKENS), show_progress=False))
    if [tokenizer.token_to_id(t) for t in SPECIAL_TOKENS] != list(range(len(SPECIAL_TOKENS))):
        raise ValueError("the special tokens must have the first numbers")
    return tokenizer


class Part:
    """Sentence pairs as numbers. A source ends with <eos>; a target starts with <bos> and ends with <eos>."""

    def __init__(self, source: list[np.ndarray], target: list[np.ndarray], books: list[str]):
        if not len(source) == len(target) == len(books):
            raise ValueError("every pair needs a source, a target and a book")
        self.source, self.target, self.books = source, target, books
        self.source_lengths = np.array([len(s) for s in source], dtype=np.int64)
        self.target_lengths = np.array([len(t) - 1 for t in target], dtype=np.int64)  # as the decoder reads it, and as many tokens to predict

    def __len__(self) -> int:
        return len(self.books)

    def take(self, chosen: Iterable[int]) -> Part:
        chosen = list(chosen)
        return Part([self.source[i] for i in chosen], [self.target[i] for i in chosen], [self.books[i] for i in chosen])

    def save(self, path: Path) -> None:
        names = sorted(set(self.books))
        np.savez(path, source=np.concatenate(self.source).astype(np.uint16), target=np.concatenate(self.target).astype(np.uint16), source_lengths=self.source_lengths,
                 target_lengths=self.target_lengths, books=np.array([names.index(b) for b in self.books], dtype=np.uint8), names=np.array(names))

    @classmethod
    def load(cls, path: Path) -> Part:
        with np.load(path, allow_pickle=False) as f:
            source = np.split(f["source"].astype(np.int64), np.cumsum(f["source_lengths"])[:-1])
            target = np.split(f["target"].astype(np.int64), np.cumsum(f["target_lengths"] + 1)[:-1])
            names = f["names"].tolist()
            return cls(source, target, [names[i] for i in f["books"]])


def encode(tokenizer, pairs: Sequence[Pair]) -> Part:
    source, target = (tokenizer.encode_batch([getattr(p, side) for p in pairs]) for side in ("source", "target"))
    return Part([np.array([*e.ids, EOS]) for e in source], [np.array([BOS, *e.ids, EOS]) for e in target], [p.book for p in pairs])


def _lengths(lengths: np.ndarray) -> dict:
    marks = (5, 25, 50, 75, 95, 99, 100)
    return {"mean": round(float(lengths.mean()), 2), **{f"p{m}": int(np.percentile(lengths, m, method="higher")) for m in marks}}


def describe(part: Part) -> dict:
    tokens = np.concatenate([*(s[:-1] for s in part.source), *(t[1:-1] for t in part.target)])
    return {"pairs": len(part), "source_tokens": int(part.source_lengths.sum()), "target_tokens": int(part.target_lengths.sum()), "source_length": _lengths(part.source_lengths),
            "target_length": _lengths(part.target_lengths), "unknown_tokens": int((tokens == UNK).sum()), "books": dict(sorted(collections.Counter(part.books).items()))}


def prepare(pairs: Sequence[Pair], folder: Path, vocabulary: int = VOCABULARY, longest: int = LONGEST) -> dict:
    """Writes the vocabulary, the three parts and their statistics to ``folder``, and returns the statistics."""
    texts, removed = split(pairs)
    tokenizer = train_tokenizer((text for p in texts["train"] for text in (p.source, p.target)), vocabulary)
    encoded = {name: encode(tokenizer, found) for name, found in texts.items()}
    everything = encoded["train"]
    kept = np.flatnonzero(np.maximum(everything.source_lengths, everything.target_lengths) <= longest)
    encoded["train"] = everything.take(kept)
    facts = {
        "corpus": {"url": corpus.URL, "sha256": corpus.SHA256, "pairs": len(pairs), "books": dict(sorted(collections.Counter(p.book for p in pairs).items()))},
        "split": {"validation_authors": VALIDATION_AUTHORS, "test_authors": TEST_AUTHORS, "removed": removed},
        "vocabulary": {"size": tokenizer.get_vocab_size(), "special_tokens": SPECIAL_TOKENS,
                       **{f"used_in_training_{side}": len(np.unique(np.concatenate(getattr(encoded["train"], side)))) for side in ("source", "target")}},
        "longest": longest, "train_before_length_limit": describe(everything), **{name: describe(part) for name, part in encoded.items()},
        "over_the_limit_but_kept": {name: int((np.maximum(encoded[name].source_lengths, encoded[name].target_lengths) > longest).sum()) for name in ("validation", "test")},
    }
    folder.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(folder / "tokenizer.json"))
    for name, part in encoded.items():
        part.save(folder / f"{name}.npz")
        if name != "train":  # the original sentences, for BLEU and chrF
            (folder / f"{name}.json").write_text(json.dumps([[p.source, p.target] for p in texts[name]], ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(folder / "lengths.npz", source=encoded["train"].source_lengths.astype(np.uint8), target=encoded["train"].target_lengths.astype(np.uint8))
    facts = json.loads(json.dumps(facts))
    (folder / "statistics.json").write_text(json.dumps(facts, indent=1) + "\n", encoding="utf-8")
    return facts


def prepared_folder() -> Path:
    return corpus.data_folder() / "prepared"


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    import tokenizers  # noqa: F401  a missing package is noticed before the download

    result = prepare(corpus.read(corpus.fetch().read_bytes()), prepared_folder())
    print(json.dumps({name: {k: v for k, v in result[name].items() if k != "books"} for name in PARTS}, indent=1))


if __name__ == "__main__":
    main()
