"""The encoder-decoder Transformer of "Attention Is All You Need", with LayerNorm after each part as in the paper.

The model makes its masks itself from the padding token, so they cannot be forgotten. Rows are padded on the right, and every
row needs at least one real token; ``batching.pad`` guarantees both. A row of only padding would have nothing to look at, and
its attention would be 0 / 0.

Dropout acts on the sum of embeddings and positions and on the output of each part, as in section 5.4 of the paper, and also on
the attention weights, which the text of the paper does not mention.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import PAD, TransformerConfig


def source_mask(source: torch.Tensor) -> torch.Tensor:
    """True where attention may look: at every real source token. Shape [batch, 1, 1, source]."""
    return (source != PAD)[:, None, None, :]


def target_mask(target: torch.Tensor) -> torch.Tensor:
    """True where attention may look: at real target tokens that are not later. Shape [batch, 1, target, target]."""
    length = target.size(1)
    earlier = torch.ones(length, length, dtype=torch.bool, device=target.device).tril()
    return (target != PAD)[:, None, None, :] & earlier


class MultiHeadAttention(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.heads, self.head_width = config.heads, config.head_width
        self.w_q, self.w_k, self.w_v, self.w_o = (nn.Linear(config.width, config.width) for _ in range(4))
        self.dropout = nn.Dropout(config.dropout)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), x.size(1), self.heads, self.head_width).transpose(1, 2)  # [batch, heads, length, head width]

    def weights(self, query: torch.Tensor, memory: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """How much each query looks at each place of the memory. Shape [batch, heads, queries, memory]."""
        scores = self._split(self.w_q(query)) @ self._split(self.w_k(memory)).transpose(-2, -1) / math.sqrt(self.head_width)
        return scores.masked_fill(~mask, float("-inf")).softmax(dim=-1)

    def forward(self, query: torch.Tensor, memory: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        found = self.dropout(self.weights(query, memory, mask)) @ self._split(self.w_v(memory))
        return self.w_o(found.transpose(1, 2).flatten(2))


class FeedForward(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.linear1 = nn.Linear(config.width, config.mlp_width)
        self.linear2 = nn.Linear(config.mlp_width, config.width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.relu(self.linear1(x)))


class EncoderLayer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.self_attention, self.ffn = MultiHeadAttention(config), FeedForward(config)
        self.layer_norm1, self.layer_norm2 = nn.LayerNorm(config.width), nn.LayerNorm(config.width)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm1(x + self.dropout(self.self_attention(x, x, mask)))
        return self.layer_norm2(x + self.dropout(self.ffn(x)))


class DecoderLayer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.self_attention, self.enc_dec_attention, self.ffn = MultiHeadAttention(config), MultiHeadAttention(config), FeedForward(config)
        self.layer_norm1, self.layer_norm2, self.layer_norm3 = (nn.LayerNorm(config.width) for _ in range(3))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, mask: torch.Tensor, memory_mask: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm1(x + self.dropout(self.self_attention(x, x, mask)))
        x = self.layer_norm2(x + self.dropout(self.enc_dec_attention(x, memory, memory_mask)))
        return self.layer_norm3(x + self.dropout(self.ffn(x)))


def positions(length: int, width: int) -> torch.Tensor:
    """Sine for even and cosine for odd columns, as in section 3.5 of the paper."""
    place = torch.arange(length, dtype=torch.float64)[:, None]
    angle = place / 10_000 ** (torch.arange(0, width, 2, dtype=torch.float64) / width)
    return torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(1)


class Transformer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.width)  # shared by source, target and output, as in the paper
        self.register_buffer("positions", positions(config.max_length, config.width).to(torch.get_default_dtype()), persistent=False)
        self.dropout = nn.Dropout(config.dropout)
        self.encoder = nn.ModuleList(EncoderLayer(config) for _ in range(config.encoder_layers))
        self.decoder = nn.ModuleList(DecoderLayer(config) for _ in range(config.decoder_layers))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.embedding.weight, std=config.width**-0.5)  # times sqrt(width) in ``embed``: as large as the positions

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        length = tokens.size(1)
        if length > self.config.max_length:
            raise ValueError(f"{length} tokens are more than max_length {self.config.max_length}")
        return self.dropout(self.embedding(tokens) * math.sqrt(self.config.width) + self.positions[:length])

    def encode(self, source: torch.Tensor) -> torch.Tensor:
        x, mask = self.embed(source), source_mask(source)
        for layer in self.encoder:
            x = layer(x, mask)
        return x

    def decode(self, target: torch.Tensor, memory: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        x, mask, memory_mask = self.embed(target), target_mask(target), source_mask(source)
        for layer in self.decoder:
            x = layer(x, memory, mask, memory_mask)
        return x

    def output(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.embedding.weight)

    def forward(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Logits for the token after each target token. ``target`` starts with <bos> and lacks the last token."""
        return self.output(self.decode(target, self.encode(source), source))
