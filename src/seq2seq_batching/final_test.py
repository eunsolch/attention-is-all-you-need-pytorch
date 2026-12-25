"""Open the test part once, after all final trainings have ended. docs/protocol.md has the rules.

    python -m seq2seq_batching.final_test      # about an hour on an Apple M2

Every model is used with the weights of its best epoch on the validation part. After it has finished, a second start is refused.
An interruption loses everything, and the next start begins again: the results are written at the end.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import corpus, evaluate, machine
from .config import TransformerConfig
from .model import Transformer
from .prepare import Part, prepared_folder
from .train import SEEDS

EXAMPLES, EXAMPLE_SEED = 6, 0
HEADLINE = ("budget", 0)  # whose translations are shown, fixed before the training


def load(folder: Path, arm: str, settings: dict, device: str) -> Transformer:
    model = Transformer(TransformerConfig(**settings["model"]))
    model.load_state_dict(torch.load(folder / f"best-{arm}.pt", weights_only=True, map_location="cpu"))
    return model.to(device).eval()


def judge(model: Transformer, tokenizer, part: Part, references: list[str]) -> tuple[dict, dict[str, list[str]]]:
    """All scores of one model on one part, with the right and with a wrong source for each sentence."""
    wrong = evaluate.wrong_sources(part)
    texts = {"right": evaluate.translate(model, tokenizer, part), "wrong": evaluate.translate(model, tokenizer, part, wrong)}
    scores = {"right": evaluate.pair_scores(model, part), "wrong": evaluate.pair_scores(model, part, wrong)}
    books = np.array(part.books)
    return {
        "right_source": {**evaluate.summary(scores["right"]), **evaluate.text_scores(texts["right"], references)},
        "wrong_source": {**evaluate.summary(scores["wrong"]), **evaluate.text_scores(texts["wrong"], references)},
        "right_minus_wrong_95": evaluate.bootstrap(texts["right"], texts["wrong"], references),
        "books": {book: {**evaluate.summary(scores["right"][books == book]),
                         **{k: v for k, v in evaluate.text_scores([t for t, b in zip(texts["right"], books) if b == book], [r for r, b in zip(references, books) if b == book]).items() if "signature" not in k}}
                  for book in sorted(set(part.books))},
        "empty_translations": sum(not t.strip() for t in texts["right"])}, texts


def examples(sources: list[str], count: int = EXAMPLES, seed: int = EXAMPLE_SEED) -> list[int]:
    """Sentences to show, chosen by chance and not by quality: from 6 to 14 words."""
    fitting = [i for i, s in enumerate(sources) if 6 <= len(s.split()) <= 14]
    return sorted(np.random.default_rng(seed).choice(fitting, min(count, len(fitting)), replace=False).tolist())


def run(runs: Path, prepared: Path, device: str) -> dict:
    from tokenizers import Tokenizer

    target = runs / "test.json"
    if target.exists():
        raise FileExistsError("the test part was already opened: runs/test.json exists")
    folders = {seed: runs / f"final-{seed}" for seed in SEEDS}
    if missing := [f.name for f in folders.values() if not (f / "run.json").exists()]:
        raise FileNotFoundError(f"these trainings have not ended: {', '.join(missing)}")
    records = {seed: json.loads((folder / "run.json").read_text(encoding="utf-8")) for seed, folder in folders.items()}
    tokenizer = Tokenizer.from_file(str(prepared / "tokenizer.json"))
    parts = {name: (Part.load(prepared / f"{name}.npz"), json.loads((prepared / f"{name}.json").read_text(encoding="utf-8"))) for name in ("validation", "test")}
    result = {"opened": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": machine.commit(), "environment": machine.environment(),
              "copied_source": {name: evaluate.text_scores([s for s, _ in texts], [t for _, t in texts]) for name, (_, texts) in parts.items()}, "models": {}}
    written: dict[str, dict] = {}
    for seed, folder in folders.items():
        for arm in (a["name"] for a in records[seed]["settings"]["arms"]):
            model, key = load(folder, arm, records[seed]["settings"], device), f"{arm}-{seed}"
            result["models"][key] = {"arm": arm, "seed": seed, "best_epoch": records[seed]["best_epoch"][arm]}
            written[key] = {}
            for name, (part, texts) in parts.items():
                result["models"][key][name], written[key][name] = judge(model, tokenizer, part, [t for _, t in texts])
            print(f"{key}: test loss {result['models'][key]['test']['right_source']['loss']:.4f}, BLEU {result['models'][key]['test']['right_source']['bleu']:.2f}", flush=True)
    references = [t for _, t in parts["test"][1]]
    result["against_random_95"] = {f"{arm}-{seed}": evaluate.bootstrap(written[f"{arm}-{seed}"]["test"]["right"], written[f"random-{seed}"]["test"]["right"], references)
                                   for seed in SEEDS for arm in ("length", "budget", *(("random-again",) if f"random-again-{seed}" in written else ()))}
    shown, headline = examples([s for s, _ in parts["test"][1]]), written["{}-{}".format(*HEADLINE)]["test"]["right"]
    result["examples"] = [{"source": parts["test"][1][i][0], "reference": parts["test"][1][i][1], "translation": headline[i]} for i in shown]
    (runs / "translations.json").write_text(json.dumps(written, ensure_ascii=False), encoding="utf-8")
    target.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    run(corpus.data_folder() / "runs", prepared_folder(), args.device)


if __name__ == "__main__":
    main()
