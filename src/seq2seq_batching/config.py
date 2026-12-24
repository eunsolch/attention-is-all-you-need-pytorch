"""Settings of the model, checked when they are made, and the four special tokens."""
from __future__ import annotations

from dataclasses import dataclass

PAD, BOS, EOS, UNK = range(4)
SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")


@dataclass(frozen=True)
class TransformerConfig:
    vocab_size: int = 8000  # one vocabulary for both languages
    width: int = 256
    heads: int = 4
    encoder_layers: int = 3
    decoder_layers: int = 3
    mlp_width: int = 1024
    dropout: float = 0.1
    max_length: int = 512

    def __post_init__(self):
        for name in ("vocab_size", "width", "heads", "encoder_layers", "decoder_layers", "mlp_width", "max_length"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a whole number above 0, not {value!r}")
        if self.vocab_size <= len(SPECIAL_TOKENS):
            raise ValueError(f"vocab_size must be larger than the {len(SPECIAL_TOKENS)} special tokens")
        if self.width % self.heads:
            raise ValueError(f"width {self.width} cannot be divided among {self.heads} heads")
        if self.width % 2:
            raise ValueError("width must be even: the positions use pairs of sine and cosine")
        if not 0 <= self.dropout < 1:
            raise ValueError(f"dropout must be at least 0 and below 1, not {self.dropout}")

    @property
    def head_width(self) -> int:
        return self.width // self.heads
