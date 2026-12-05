r"""The encoder stack (paper sec. 3.1, left half of Figure 1).

    "The encoder is composed of a stack of N = 6 identical layers. Each layer has two
     sub-layers. The first is a multi-head self-attention mechanism, and the second is
     a simple, position-wise fully connected feed-forward network. We employ a
     residual connection around each of the two sub-layers, followed by layer
     normalization."

So one encoder layer is:

    x -> SublayerConnection(self-attention)  -> SublayerConnection(feed-forward) -> y

and the stack is N of those in sequence, each with its OWN parameters. "Identical"
in the paper means identical in structure, not shared in weights -- a distinction
worth pinning with a test, since weight sharing across layers is a real architecture
(Universal Transformers / ALBERT) that would quietly cut the parameter count by 6x.

===============================================================================
1. Why self-attention is the only mixing step
===============================================================================

Within a layer, the feed-forward sublayer is position-wise (see
``modules/feedforward.py``) and layer normalisation is per position. Self-attention
is therefore the ONLY operation in the entire encoder that moves information between
positions. Every token's representation after N layers is a function of the whole
sequence, built up by N rounds of mixing, and the receptive field is the full
sequence after a single layer -- the property the paper contrasts against
convolution's O(log_k n) and recurrence's O(n) path lengths (sec. 4, Table 1).

===============================================================================
2. The final normalisation, and why it is conditional
===============================================================================

Post-norm (as published) ends each layer with a LayerNorm, so the stack's output is
already normalised and no extra layer is needed. Figure 1 shows none.

Pre-norm (deviation D6) does not: its last operation is a residual add, leaving the
output on whatever scale the residual stream has reached. Every pre-norm
implementation therefore adds a single LayerNorm after the stack, and omitting it is
a real bug -- the unnormalised stream feeds straight into the output projection.

This module follows that rule: a final norm exists when ``norm_position="pre"`` and
does not when ``norm_position="post"``. ``test_final_norm_exists_only_for_prenorm``
pins it, and the parameter-count tests account for the difference.
"""

import torch
from torch import nn

from transformer.modules.attention import MultiHeadAttention
from transformer.modules.feedforward import PositionwiseFeedForward
from transformer.modules.normalization import LayerNorm, SublayerConnection

__all__ = ["Encoder", "EncoderLayer"]


class EncoderLayer(nn.Module):
    r"""One encoder layer: self-attention then feed-forward, each in a residual.

    Args:
        d_model: Model width.
        n_heads: Attention heads.
        d_ff: Feed-forward inner width.
        dropout: Dropout on each sublayer output and inside the FFN.
        attention_dropout: Dropout on the attention weight matrix.
        norm_position: ``"post"`` (published) or ``"pre"`` (deviation D6).
        bias: Whether projections carry biases.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        norm_position: str = "post",
        bias: bool = True,
    ) -> None:
        super().__init__()

        self.self_attention = MultiHeadAttention(
            d_model, n_heads, dropout=attention_dropout, bias=bias
        )
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout=dropout, bias=bias)

        # One wrapper per sublayer: each owns its own LayerNorm, so the two are not
        # sharing gamma/beta. A single shared wrapper would still run and would
        # halve this layer's normalisation parameters.
        self.attention_residual = SublayerConnection(d_model, dropout, norm_position)
        self.feed_forward_residual = SublayerConnection(d_model, dropout, norm_position)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Run one encoder layer.

        Args:
            x: ``(B, L, d_model)``.
            mask: Optional key-padding mask broadcastable to ``(B, h, L, L)``, True
                where a position may be attended to.

        Returns:
            ``(B, L, d_model)``.
        """
        x = self.attention_residual(x, lambda t: self.self_attention(t, t, t, mask))
        return self.feed_forward_residual(x, self.feed_forward)


class Encoder(nn.Module):
    r"""A stack of ``n_layers`` independent encoder layers.

    Args:
        n_layers: Number of layers, ``N`` in the paper.
        d_model: Model width.
        n_heads: Attention heads.
        d_ff: Feed-forward inner width.
        dropout: Sublayer dropout.
        attention_dropout: Attention-weight dropout.
        norm_position: ``"post"`` or ``"pre"``.
        bias: Whether projections carry biases.
    """

    def __init__(
        self,
        n_layers: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        norm_position: str = "post",
        bias: bool = True,
    ) -> None:
        super().__init__()
        if n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {n_layers}")

        self.layers = nn.ModuleList(
            EncoderLayer(
                d_model,
                n_heads,
                d_ff,
                dropout=dropout,
                attention_dropout=attention_dropout,
                norm_position=norm_position,
                bias=bias,
            )
            for _ in range(n_layers)
        )
        # See module docstring section 2.
        self.final_norm = LayerNorm(d_model) if norm_position == "pre" else None

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Run the full stack.

        Args:
            x: ``(B, L, d_model)`` embedded and positionally encoded source.
            mask: Source key-padding mask, applied identically in every layer.

        Returns:
            ``(B, L, d_model)`` memory, consumed by the decoder's cross-attention.
        """
        for layer in self.layers:
            x = layer(x, mask)
        if self.final_norm is not None:
            x = self.final_norm(x)
        return x
