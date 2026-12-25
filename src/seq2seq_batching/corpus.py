"""The German-English part of OPUS Books, fixed by its SHA-256. Nothing is downloaded on import.

    python -m seq2seq_batching.corpus      # downloads 5 MB once, checks the file, and prints its place

Terms of use: free for personal, educational and research use; no commercial use and no mass redistribution without explicit
permission; the source has to be named (THIRD_PARTY.md). So the texts, and everything from which they could be rebuilt, stay in
the local data folder (~/.cache/seq2seq-batching, or SEQ2SEQ_DATA). Only six short test sentences are published, as examples.

The archive of OPUS is used and not the copy on Hugging Face, because only the archive names the book of every sentence.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import urllib.request
import zipfile
from pathlib import Path
from typing import NamedTuple

URL = "https://object.pouta.csc.fi/OPUS-Books/v1/moses/de-en.txt.zip"
SHA256 = "556f5f2d9a954ee84bfd617e7648ed526312233d55b7bfd4d99cb3adbb5c75a3"
NAME = "Books.de-en"


class Pair(NamedTuple):
    source: str  # English
    target: str  # German
    book: str  # for example Twain_Mark-Tom_Sawyer


def data_folder() -> Path:
    return Path(os.environ.get("SEQ2SEQ_DATA", Path.home() / ".cache" / "seq2seq-batching"))


def check(content: bytes, expected: str = SHA256) -> bytes:
    found = hashlib.sha256(content).hexdigest()
    if found != expected:
        raise ValueError(f"the corpus has changed: SHA-256 is {found}, expected {expected}")
    return content


def fetch(folder: Path | None = None) -> Path:
    """Download the archive if it is not there yet, and check it."""
    target = (folder or data_folder()) / "de-en.txt.zip"
    if not target.exists():
        with urllib.request.urlopen(URL, timeout=60) as answer:
            content = check(answer.read())
        target.parent.mkdir(parents=True, exist_ok=True)
        target.with_suffix(".tmp").write_bytes(content)
        target.with_suffix(".tmp").replace(target)
    check(target.read_bytes())
    return target


def read(archive: bytes) -> list[Pair]:
    """All pairs in the order of the archive. Its three files have one line for each pair."""
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        english, german, origin = (z.read(f"{NAME}.{end}").decode("utf-8").removesuffix("\n").split("\n") for end in ("en", "de", "ids"))
    if not len(english) == len(german) == len(origin):
        raise ValueError(f"the files have {len(english)}, {len(german)} and {len(origin)} lines")
    books = [line.split("\t")[1].removeprefix("en/").removesuffix(".xml.gz") for line in origin]
    return [Pair(*fields) for fields in zip(english, german, books)]


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    print(fetch())


if __name__ == "__main__":
    main()
