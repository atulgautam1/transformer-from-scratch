"""Attention masks.

Two distinct things are called "masking" in the paper, and conflating them is one of
the most common sources of silent bugs in Transformer reimplementations:

1. **Padding mask.** Sequences in a batch have different lengths, so short ones are
   padded. No query may attend *to* a pad position, because a pad token carries no
   information and its key/value vectors are arbitrary. This mask depends on the
   data and is the same for every query position: shape ``(B, 1, 1, L_k)``.

2. **Causal (subsequent) mask.** Paper sec. 3.1: "we modify the self-attention
   sub-layer in the decoder to prevent positions from attending to subsequent
   positions." This is what makes the decoder autoregressive, and it is what lets us
   train on every target position in parallel (teacher forcing) instead of stepping
   through the sequence. It depends only on length, not on data: shape
   ``(1, 1, L_q, L_k)``, lower-triangular.

The decoder's self-attention needs *both*, combined with a logical AND.

Convention used throughout this project
---------------------------------------
A mask is a **boolean tensor where True means "attend" (keep)** and False means
"forbid". This is the opposite of PyTorch's ``nn.Transformer`` convention (where True
means "ignore"), so it is stated loudly here and asserted in the tests. The chosen
polarity reads naturally at the call site: ``mask = pad_ok & causal_ok``.

Masks are applied to the attention *logits* before the softmax, not to the weights
after it -- see ``transformer.modules.attention`` for why that distinction matters.
"""

from __future__ import annotations

import torch


def padding_mask(tokens: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Build a key-padding mask from a batch of token ids.

    Args:
        tokens: Integer token ids, shape ``(B, L)``.
        pad_id: The id used for padding.

    Returns:
        Boolean tensor of shape ``(B, 1, 1, L)``; True where the position is a real
        token and may be attended to.

    The two singleton dimensions are head and query axes. They exist so the mask
    broadcasts against attention logits of shape ``(B, h, L_q, L_k)`` without any
    ``expand`` call: the same key is masked identically for every head and every
    query.
    """
    if tokens.dim() != 2:
        raise ValueError(f"expected tokens of shape (B, L), got {tuple(tokens.shape)}")
    return (tokens != pad_id)[:, None, None, :]


def causal_mask(
    size: int,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build a lower-triangular causal mask.

    Args:
        size: Sequence length ``L``.
        device: Device for the result.

    Returns:
        Boolean tensor of shape ``(1, 1, L, L)`` where entry ``[0, 0, i, j]`` is True
        iff ``j <= i``, i.e. query ``i`` may attend to key ``j`` only if ``j`` is at
        or before ``i``.

    The leading singleton dims are batch and head: causality is a property of
    position alone, identical for every example and every head.
    """
    if size < 0:
        raise ValueError(f"size must be non-negative, got {size}")
    full = torch.ones(size, size, dtype=torch.bool, device=device)
    return torch.tril(full)[None, None, :, :]


def combine_masks(*masks: torch.Tensor | None) -> torch.Tensor | None:
    """Logical-AND any number of broadcastable boolean masks.

    ``None`` entries are ignored, so callers can pass optional masks directly.
    Returns ``None`` if every argument is ``None`` (meaning "no masking").

    A position is attendable only if *every* mask permits it, which is why this is
    AND and not OR.
    """
    result: torch.Tensor | None = None
    for mask in masks:
        if mask is None:
            continue
        if mask.dtype != torch.bool:
            raise TypeError(
                f"masks must be boolean (True = attend), got dtype {mask.dtype}. "
                "Float masks are not accepted: the polarity would be ambiguous."
            )
        result = mask if result is None else (result & mask)
    return result


def decoder_self_attention_mask(tokens: torch.Tensor, pad_id: int) -> torch.Tensor:
    """The combined mask for decoder self-attention: padding AND causality.

    Args:
        tokens: Target token ids, shape ``(B, L)``.
        pad_id: Padding id.

    Returns:
        Boolean tensor of shape ``(B, 1, L, L)``.

    Note on fully-masked rows: a query at a pad position has no legal keys at all
    once padding is applied in both directions... except position 0 of the causal
    mask, which always permits itself. In general some rows can still end up
    entirely False, which would make a plain softmax produce NaN. The attention
    implementation handles this deliberately (uniform weights, finite output) and the
    loss excludes pad positions, so those outputs never affect training.
    """
    length = tokens.size(-1)
    return combine_masks(
        padding_mask(tokens, pad_id),
        causal_mask(length, device=tokens.device),
    )  # type: ignore[return-value]  # never None: both arguments are non-None
