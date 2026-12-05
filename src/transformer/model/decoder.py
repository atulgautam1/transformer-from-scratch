r"""The decoder stack (paper sec. 3.1, right half of Figure 1).

    "The decoder is also composed of a stack of N = 6 identical layers. In addition to
     the two sub-layers in each encoder layer, the decoder inserts a third sub-layer,
     which performs multi-head attention over the output of the encoder stack. ... We
     also modify the self-attention sub-layer in the decoder stack to prevent
     positions from attending to subsequent positions."

So one decoder layer is three sublayers in sequence:

    y -> masked self-attention -> cross-attention over memory -> feed-forward

===============================================================================
1. The three sublayers are three different jobs
===============================================================================

    1. MASKED SELF-ATTENTION.  Query, key and value are all the target sequence.
       The mask is padding AND causality, so position i sees only 1..i. This is
       where the autoregressive constraint lives.

    2. CROSS-ATTENTION.  Query is the target sequence; key and value are the encoder
       memory. This is the only place source information enters the decoder. Its
       mask is the SOURCE padding mask, not the target one -- the keys being scored
       are source positions. Getting that wrong is the single most common wiring bug
       in a from-scratch implementation, and it is invisible in a shape check because
       both masks broadcast against ``(B, h, L_tgt, L_src)`` only if L_tgt == L_src
       ... which is exactly the case a test on square inputs would use.
       ``test_cross_attention_uses_the_source_mask`` therefore uses L_tgt != L_src.

    3. FEED-FORWARD.  Position-wise, identical in form to the encoder's.

Cross-attention is NOT causally masked, and should not be: the whole source sentence
is available at every decoding step. Only the target direction is constrained.

===============================================================================
2. Why causality is a mask and not a loop
===============================================================================

During training the entire target sequence is processed in one forward pass --
"teacher forcing" -- and the causal mask is what keeps that honest. Position i
computes its representation from positions 1..i only, so the model never sees the
token it is being asked to predict. This is what makes the Transformer trainable in
O(1) sequential steps where an RNN needs O(L), and it is the reason the mask has to
be exactly right: a single leaked position makes the training loss meaningless while
leaving every shape and every gradient perfectly healthy.

At inference there is no such shortcut; generation is sequential (M7), and the KV
cache exists to avoid recomputing the prefix at every step.
"""

import torch
from torch import nn

from transformer.modules.attention import MultiHeadAttention
from transformer.modules.feedforward import PositionwiseFeedForward
from transformer.modules.normalization import LayerNorm, SublayerConnection

__all__ = ["Decoder", "DecoderLayer"]


class DecoderLayer(nn.Module):
    r"""One decoder layer: masked self-attention, cross-attention, feed-forward.

    Args:
        d_model: Model width.
        n_heads: Attention heads.
        d_ff: Feed-forward inner width.
        dropout: Dropout on each sublayer output and inside the FFN.
        attention_dropout: Dropout on both attention weight matrices.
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
        self.cross_attention = MultiHeadAttention(
            d_model, n_heads, dropout=attention_dropout, bias=bias
        )
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout=dropout, bias=bias)

        self.self_attention_residual = SublayerConnection(d_model, dropout, norm_position)
        self.cross_attention_residual = SublayerConnection(d_model, dropout, norm_position)
        self.feed_forward_residual = SublayerConnection(d_model, dropout, norm_position)

    def forward(
        self,
        y: torch.Tensor,
        memory: torch.Tensor,
        self_mask: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one decoder layer.

        Args:
            y: ``(B, L_tgt, d_model)`` target-side stream.
            memory: ``(B, L_src, d_model)`` encoder output.
            self_mask: Target mask, padding AND causal, broadcastable to
                ``(B, h, L_tgt, L_tgt)``.
            memory_mask: SOURCE padding mask, broadcastable to
                ``(B, h, L_tgt, L_src)``. See module docstring section 1.

        Returns:
            ``(B, L_tgt, d_model)``.
        """
        y = self.self_attention_residual(y, lambda t: self.self_attention(t, t, t, self_mask))
        y = self.cross_attention_residual(
            y, lambda t: self.cross_attention(t, memory, memory, memory_mask)
        )
        return self.feed_forward_residual(y, self.feed_forward)


class Decoder(nn.Module):
    r"""A stack of ``n_layers`` independent decoder layers.

    Every layer attends over the SAME encoder memory -- the encoder runs once per
    batch, not once per decoder layer.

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
            DecoderLayer(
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
        # See encoder.py docstring section 2 for why this is conditional.
        self.final_norm = LayerNorm(d_model) if norm_position == "pre" else None

    def forward(
        self,
        y: torch.Tensor,
        memory: torch.Tensor,
        self_mask: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the full stack.

        Args:
            y: ``(B, L_tgt, d_model)`` embedded and positionally encoded target.
            memory: ``(B, L_src, d_model)`` encoder output.
            self_mask: Target padding-and-causal mask.
            memory_mask: Source padding mask.

        Returns:
            ``(B, L_tgt, d_model)``, ready for the output projection.
        """
        for layer in self.layers:
            y = layer(y, memory, self_mask, memory_mask)
        if self.final_norm is not None:
            y = self.final_norm(y)
        return y
