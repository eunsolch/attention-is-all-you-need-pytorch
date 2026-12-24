"""PyTorch's own nn.Transformer with the weights of our model, as an independent reference.

It always adds a LayerNorm after the last layer of both stacks, which the paper does not have, so the stacks are built without it.
Embedding, positions and output layer are not part of nn.Transformer. They have tests of their own.
"""
import torch
from torch import nn


def _attention(theirs: nn.MultiheadAttention, ours) -> None:
    theirs.in_proj_weight.data = torch.cat([ours.w_q.weight, ours.w_k.weight, ours.w_v.weight]).detach().clone()
    theirs.in_proj_bias.data = torch.cat([ours.w_q.bias, ours.w_k.bias, ours.w_v.bias]).detach().clone()
    theirs.out_proj.load_state_dict(ours.w_o.state_dict())


def build(ours) -> nn.Transformer:
    c = ours.config
    settings = dict(d_model=c.width, nhead=c.heads, dim_feedforward=c.mlp_width, dropout=0.0, batch_first=True, norm_first=False, dtype=ours.embedding.weight.dtype, device=ours.embedding.weight.device)
    encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(**settings), c.encoder_layers, norm=None, enable_nested_tensor=False)
    decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**settings), c.decoder_layers, norm=None)
    # nn.Transformer gives new random values to every matrix when it is made, also in these stacks. So the weights are copied after it.
    whole = nn.Transformer(d_model=c.width, nhead=c.heads, custom_encoder=encoder, custom_decoder=decoder, batch_first=True)
    for a, b in zip(encoder.layers, ours.encoder):
        _attention(a.self_attn, b.self_attention)
        for x, y in ((a.linear1, b.ffn.linear1), (a.linear2, b.ffn.linear2), (a.norm1, b.layer_norm1), (a.norm2, b.layer_norm2)):
            x.load_state_dict(y.state_dict())
    for a, b in zip(decoder.layers, ours.decoder):
        _attention(a.self_attn, b.self_attention)
        _attention(a.multihead_attn, b.enc_dec_attention)
        for x, y in ((a.linear1, b.ffn.linear1), (a.linear2, b.ffn.linear2), (a.norm1, b.layer_norm1), (a.norm2, b.layer_norm2), (a.norm3, b.layer_norm3)):
            x.load_state_dict(y.state_dict())
    return whole.train()  # training mode: PyTorch's faster path for evaluation treats padding differently


def _joined(ours, name: str) -> torch.Tensor:
    return torch.cat([getattr(getattr(ours, w), name).grad for w in ("w_q", "w_k", "w_v")])


def gradients(theirs: nn.Transformer, ours):
    """Pairs of gradients (reference, ours) for every weight of the layers, with a name."""
    for stack, a_layers, b_layers in (("encoder", theirs.encoder.layers, ours.encoder), ("decoder", theirs.decoder.layers, ours.decoder)):
        for i, (a, b) in enumerate(zip(a_layers, b_layers)):
            attentions = [(a.self_attn, b.self_attention, "self")] + ([(a.multihead_attn, b.enc_dec_attention, "cross")] if stack == "decoder" else [])
            for x, y, kind in attentions:
                for w in ("weight", "bias"):
                    yield f"{stack} {i} {kind} in {w}", getattr(x, f"in_proj_{w}").grad, _joined(y, w)
                    yield f"{stack} {i} {kind} out {w}", getattr(x.out_proj, w).grad, getattr(y.w_o, w).grad
            parts = [("linear1", a.linear1, b.ffn.linear1), ("linear2", a.linear2, b.ffn.linear2), *((f"norm{n}", getattr(a, f"norm{n}"), getattr(b, f"layer_norm{n}")) for n in range(1, len(attentions) + 2))]
            for part, x, y in parts:
                for w in ("weight", "bias"):
                    yield f"{stack} {i} {part} {w}", getattr(x, w).grad, getattr(y, w).grad
