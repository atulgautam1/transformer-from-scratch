"""Paper section 3 components, one module per architectural piece.

Implemented so far (milestones M1-M2):
    attention      scaled dot-product attention, multi-head attention (sec. 3.2)
    masking        padding and causal masks (sec. 3.1)
    positional     sinusoidal / learned positional encoding (sec. 3.5)
    feedforward    position-wise FFN (sec. 3.3)
    embeddings     token embedding with sqrt(d_model) scaling, tying (sec. 3.4)
    normalization  hand-written LayerNorm + residual sublayer wrapper (sec. 3.1)

Pending later milestones:
    (see transformer.model for encoder/decoder assembly)                     [M3]
"""

from transformer.modules.attention import (
    MultiHeadAttention,
    masked_fill_value,
    scaled_dot_product_attention,
)
from transformer.modules.embeddings import TiedOutputProjection, TokenEmbedding
from transformer.modules.feedforward import PositionwiseFeedForward
from transformer.modules.masking import (
    causal_mask,
    combine_masks,
    decoder_self_attention_mask,
    padding_mask,
)
from transformer.modules.normalization import LayerNorm, SublayerConnection
from transformer.modules.positional import (
    LearnedPositionalEncoding,
    SinusoidalPositionalEncoding,
    sinusoidal_table,
)

__all__ = [
    "LayerNorm",
    "LearnedPositionalEncoding",
    "MultiHeadAttention",
    "PositionwiseFeedForward",
    "SinusoidalPositionalEncoding",
    "SublayerConnection",
    "TiedOutputProjection",
    "TokenEmbedding",
    "causal_mask",
    "combine_masks",
    "decoder_self_attention_mask",
    "masked_fill_value",
    "padding_mask",
    "scaled_dot_product_attention",
    "sinusoidal_table",
]
