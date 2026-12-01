"""Paper section 3 components, one module per architectural piece.

Implemented so far (milestone M1):
    attention   scaled dot-product attention, multi-head attention (sec. 3.2)
    masking     padding and causal masks (sec. 3.1)

Pending later milestones:
    positional  sinusoidal / learned positional encoding (sec. 3.5)      [M2]
    feedforward position-wise FFN (sec. 3.3)                             [M2]
    embeddings  token embedding with sqrt(d_model) scaling, tying (3.4)  [M2]
    normalization  hand-written LayerNorm + residual wrapper             [M2]
"""

from transformer.modules.attention import (
    MultiHeadAttention,
    masked_fill_value,
    scaled_dot_product_attention,
)
from transformer.modules.masking import (
    causal_mask,
    combine_masks,
    decoder_self_attention_mask,
    padding_mask,
)

__all__ = [
    "MultiHeadAttention",
    "causal_mask",
    "combine_masks",
    "decoder_self_attention_mask",
    "masked_fill_value",
    "padding_mask",
    "scaled_dot_product_attention",
]
