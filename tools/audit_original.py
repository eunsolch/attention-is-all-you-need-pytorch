"""Run the original code of this repository and print what docs/audit.md says about it.

    python tools/audit_original.py

It reads commit 2088ae1 from the Git history (a full clone is needed), executes the original files in memory on random
weights, and downloads nothing. With the corpus on this computer, it also recalculates the padding of the old batches.
"""
from __future__ import annotations

import ast
import builtins
import inspect
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

COMMIT = "2088ae1bb7c018241c098efe959a0cf9cf688b38"
ROOT = Path(__file__).resolve().parents[1]


def source(name: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), "show", f"{COMMIT}:{name}"], check=True, capture_output=True, text=True).stdout


def original() -> dict:
    """model.py, and the two functions of mask.py that stand before its first undefined name."""
    space: dict = {"__name__": "original"}
    exec(compile(source("model.py"), "model.py", "exec"), space)
    exec(compile(source("mask.py").split("# Transformer model")[0], "mask.py", "exec"), space)
    return space


def undefined(name: str) -> list[str]:
    """Names that a file uses but neither defines nor imports."""
    nodes = list(ast.walk(ast.parse(source(name))))
    known = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} | {n.name for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    known |= {(a.asname or a.name).split(".")[0] for n in nodes if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names} | {a.arg for n in nodes if isinstance(n, ast.arguments) for a in n.args}
    return sorted({n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - known - set(dir(builtins)))


def reference_layers(model) -> tuple[nn.Module, nn.Module]:
    """PyTorch's own layers with the weights of the original model, without its two extra final LayerNorms."""
    width, heads = model.encoder.layers[0].self_attention.d_model, model.encoder.layers[0].self_attention.num_heads
    settings = dict(d_model=width, nhead=heads, dim_feedforward=2048, dropout=0.0, batch_first=True, dtype=torch.float64)
    encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(**settings), len(model.encoder.layers), enable_nested_tensor=False)
    decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**settings), len(model.decoder.layers))

    def attention(theirs, ours):
        theirs.in_proj_weight.data = torch.cat([ours.w_q.weight, ours.w_k.weight, ours.w_v.weight]).detach()
        theirs.in_proj_bias.data = torch.cat([ours.w_q.bias, ours.w_k.bias, ours.w_v.bias]).detach()
        theirs.out_proj.load_state_dict(ours.w_o.state_dict())

    for stack, layers, norms in ((encoder, model.encoder.layers, 2), (decoder, model.decoder.layers, 3)):
        for a, b in zip(stack.layers, layers):
            attention(a.self_attn, b.self_attention)
            if norms == 3:
                attention(a.multihead_attn, b.enc_dec_attention)
            a.linear1.load_state_dict(b.ffn.linear1.state_dict())
            a.linear2.load_state_dict(b.ffn.linear2.state_dict())
            for n in range(1, norms + 1):
                getattr(a, f"norm{n}").load_state_dict(getattr(b, f"layer_norm{n}").state_dict())
    return encoder.train(), decoder.train()


def model_findings() -> dict[str, float]:
    code, found = original(), {}
    Transformer, make_source, make_target = code["Transformer"], code["make_src_mask"], code["make_tgt_mask"]
    torch.manual_seed(0)
    model = Transformer(50, 50, d_model=64, num_heads=4, num_layers=2, dropout=0.0).double()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.LayerNorm):  # otherwise a missing or additional LayerNorm would hardly change anything
                module.weight.add_(0.3 * torch.randn_like(module.weight))
                module.bias.add_(0.3 * torch.randn_like(module.bias))
    source_tokens, target_tokens = torch.randint(4, 50, (3, 9)), torch.randint(4, 50, (3, 7))
    source_tokens[0, 6:] = target_tokens[0, 4:] = 0

    def run(s, t):
        return model(s, t, make_source(s, 0), make_target(t, 0))

    found["dropout of the positions, with dropout=0"] = model.pos_encoding.dropout.p
    found["difference between two calls in training mode, with dropout=0"] = (run(source_tokens, target_tokens) - run(source_tokens, target_tokens)).abs().max().item()
    model.eval()
    before, real = run(source_tokens, target_tokens), target_tokens != 0
    encoder, decoder = reference_layers(model)
    causal = torch.ones(7, 7, dtype=torch.bool).triu(1)
    memory = encoder(model.pos_encoding(model.src_embedding(source_tokens)), src_key_padding_mask=source_tokens == 0)
    theirs = model.fc_out(decoder(model.pos_encoding(model.tgt_embedding(target_tokens)), memory, tgt_mask=causal, tgt_key_padding_mask=~real, memory_key_padding_mask=source_tokens == 0))
    found["largest difference to PyTorch's own layers"] = (before - theirs)[real].abs().max().item()
    later = target_tokens.clone()
    later[1, 5:] = 7
    found["effect of a later token on earlier ones"] = (run(source_tokens, later) - before)[1, :5].abs().max().item()
    longer = F.pad(source_tokens, (0, 5))
    found["effect of more padding"] = (run(longer, target_tokens) - before)[real].abs().max().item()
    empty = source_tokens.clone()
    empty[0] = 0
    found["results that are NaN if a row is only padding"] = float(run(empty, target_tokens)[0].isnan().float().mean())
    found["feed-forward width for d_model 256"] = code["Encoder"](256, 4).ffn.linear1.out_features
    found["dropout layers in the feed-forward part"] = sum(isinstance(m, nn.Dropout) for m in code["FeedForward"](64, dropout=0.5).modules())
    found["d_ff can be set"] = "d_ff" in inspect.signature(Transformer).parameters
    torch.manual_seed(0)
    layer, embedding, places = code["Encoder"](512, 8, 0.0), code["Embedding"](1000, 512), code["PositionalEncoding"](512, dropout=0.0)
    words = embedding(torch.randint(4, 1000, (8, 24)))
    x, attention = places(words), layer.self_attention
    q, k = (w(x).view(8, 24, 8, 64).transpose(1, 2) for w in (attention.w_q, attention.w_k))
    found["size of the scaled embeddings"], found["size of the positions"] = words.pow(2).mean().sqrt().item(), places.pe[:, :24].pow(2).mean().sqrt().item()
    found["highest attention weight in the first layer at the start"] = (q @ k.transpose(-2, -1) / 8).softmax(-1).max(-1).values.mean().item()
    return found


def loss_findings() -> dict[str, float]:
    """The original averaged the mean losses of its batches. What that would mean for a gradient from several batches (made-up lengths)."""
    code = original()
    torch.manual_seed(1)
    model = code["Transformer"](200, 200, 64, 4, 2, dropout=0.0).double()
    model.pos_encoding.dropout.p = 0.0
    lengths = torch.clamp(torch.exp(torch.randn(128) * 0.75 + 3.2).long(), 3, 60).tolist()
    pairs = [(torch.randint(4, 200, (n,)), torch.randint(4, 200, (n + 1,))) for n in lengths]
    tokens = sum(lengths)

    def gradient(order: list[int], size: int, weighted: bool) -> torch.Tensor:
        model.zero_grad()
        batches = [order[i : i + size] for i in range(0, len(order), size)]
        for batch in batches:
            s, t = (nn.utils.rnn.pad_sequence([pairs[i][side] for i in batch], batch_first=True) for side in (0, 1))
            logits = model(s, t[:, :-1], code["make_src_mask"](s, 0), code["make_tgt_mask"](t[:, :-1], 0)).flatten(0, 1)
            loss = F.cross_entropy(logits, t[:, 1:].flatten(), ignore_index=0, reduction="sum" if weighted else "mean")
            (loss / (tokens if weighted else len(batches))).backward()
        return torch.cat([p.grad.flatten() for p in model.parameters()])

    order = torch.randperm(128).tolist()
    by_length, whole = sorted(order, key=lambda i: lengths[i]), gradient(order, 128, True)

    def error(slopes: torch.Tensor) -> float:
        return ((slopes - whole).norm() / whole.norm()).item()

    return {"sum of losses / all tokens, random batches": error(gradient(order, 16, True)), "sum of losses / all tokens, sorted batches": error(gradient(by_length, 16, True)),
            "mean of batch means, random batches": error(gradient(order, 16, False)), "mean of batch means, sorted batches": error(gradient(by_length, 16, False))}


def notebook_findings() -> dict[str, str]:
    cells = json.loads(source("attention.ipynb"))["cells"]
    text = "".join(line for c in cells for o in c.get("outputs", []) for line in o.get("text", []))
    losses = re.findall(r"\[Epoch (\d+)\] Train Loss: ([\d.]+)", text)
    return {"epochs in the stored output": losses[-1][0], "first and last training loss": f"{losses[0][1]} and {losses[-1][1]}", "vocabularies": " and ".join(re.findall(r"Vocab Size: (\d+)", text)[:2]),
            "epochs in the README": re.search(r"for (\d+) epochs", source("README.md")).group(1), "epochs in train.py": re.search(r"NUM_EPOCHS = (\d+)", source("train.py")).group(1)}


def old_batches() -> dict[str, str] | None:
    """The padding of the original batches: at most 40 words, 32 random pairs. Words are counted with a simple rule instead of spaCy."""
    from seq2seq_batching import corpus

    archive = corpus.data_folder() / "de-en.txt.zip"
    if not archive.exists():
        return None
    pairs = corpus.read(corpus.check(archive.read_bytes()))
    words = np.array([[len(re.findall(r"\w+|[^\w\s]", side)) for side in (p.source, p.target)] for p in pairs])
    kept = words[(words <= 40).all(1)] + 2  # <sos> and <eos>
    rng = np.random.default_rng(0)
    order = rng.permutation(len(kept))
    places = sum(len(b) * b.max(0).sum() for b in (kept[order[i : i + 32]] for i in range(0, len(kept), 32)))
    return {"pairs dropped by the limit of 40 words": f"{1 - len(kept) / len(words):.1%}", "words dropped with them": f"{1 - (kept - 2).sum() / words.sum():.1%}", "padding of random batches of 32": f"{1 - kept.sum() / places:.1%}"}


def show(title: str, found: dict) -> None:
    print(f"\n{title}")
    for name, value in found.items():
        print(f"  {name:<66}{f'{value:.3g}' if isinstance(value, float) and not math.isnan(value) else value}")


def main() -> None:
    show("Names that are never defined", {name: ", ".join(undefined(name)) or "none" for name in ("model.py", "data.py", "mask.py", "train.py", "visualization.py")})
    show("Model", model_findings())
    show("Loss: error of the gradient against one big batch", loss_findings())
    show("Old results", notebook_findings())
    batches = old_batches()
    show("Old batches", batches or {"not calculated": "the corpus is not on this computer; python -m seq2seq_batching.corpus downloads it"})


if __name__ == "__main__":
    main()
