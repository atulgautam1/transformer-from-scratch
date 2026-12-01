"""Milestone M1 property tests: attention masks.

Masking is where most Transformer reimplementations are quietly wrong, and the
failure is almost invisible: a decoder that can see one position into the future
still trains to a low loss and still emits fluent text, then degrades at inference
because the information it learned to rely on is not available when generating. So
these tests check the *mathematical* content of each mask -- polarity, shape,
triangularity, composition -- rather than merely that a tensor of the right size
comes back.

The leakage test proper (no gradient path from future inputs to earlier outputs)
lives in ``test_attention.py``, where the mask meets the softmax.
"""

from __future__ import annotations

import pytest
import torch

from transformer.modules import (
    causal_mask,
    combine_masks,
    decoder_self_attention_mask,
    padding_mask,
)

PAD = 0


def test_padding_mask_polarity_is_true_for_real_tokens() -> None:
    """True must mean "attend"; False must mean "forbid".

    Why it matters: this project uses the opposite polarity to PyTorch's
    ``nn.Transformer`` (where True means *ignore*). Getting it backwards produces a
    model that attends only to padding -- which still trains, badly. Pinning the
    convention in a test is what stops a later contributor from "fixing" it.
    """
    tokens = torch.tensor([[5, 6, PAD, PAD]])
    mask = padding_mask(tokens, PAD)
    assert mask[0, 0, 0].tolist() == [True, True, False, False]


def test_padding_mask_shape_broadcasts_over_heads_and_queries() -> None:
    """Shape must be ``(B, 1, 1, L_k)``.

    Why it matters: the two singleton axes let the mask broadcast against logits of
    shape ``(B, h, L_q, L_k)`` with no ``expand``. A pad key is forbidden to every
    head and every query, so those axes genuinely are size 1 -- encoding that in the
    shape makes the broadcast free and documents the intent.
    """
    tokens = torch.tensor([[5, 6, PAD], [7, PAD, PAD]])
    mask = padding_mask(tokens, PAD)
    assert mask.shape == (2, 1, 1, 3)
    assert mask.dtype == torch.bool

    logits = torch.zeros(2, 4, 3, 3)  # (B, h, L_q, L_k)
    assert torch.broadcast_shapes(mask.shape, logits.shape) == logits.shape


def test_padding_mask_rejects_wrong_rank() -> None:
    with pytest.raises(ValueError, match=r"\(B, L\)"):
        padding_mask(torch.zeros(2, 3, 4, dtype=torch.long), PAD)


def test_causal_mask_is_lower_triangular() -> None:
    """Entry ``[i, j]`` is True iff ``j <= i`` -- exactly paper sec. 3.1.

    Why it matters: this is the definition of autoregressive decoding. Off-by-one
    here is the classic bug: masking ``j < i`` instead of ``j <= i`` forbids a
    position from attending to *itself*, and masking ``j <= i+1`` leaks one token.
    Comparing against an explicit index comparison catches both.
    """
    size = 6
    mask = causal_mask(size)
    assert mask.shape == (1, 1, size, size)

    expected = torch.tensor([[j <= i for j in range(size)] for i in range(size)])
    assert torch.equal(mask[0, 0], expected)


def test_causal_mask_always_permits_self_attention() -> None:
    """The diagonal must be entirely True.

    Why it matters: a query that cannot attend to its own position has no access to
    the token it is meant to be representing, and the first position would have no
    legal key at all.
    """
    mask = causal_mask(8)[0, 0]
    assert torch.equal(mask.diagonal(), torch.ones(8, dtype=torch.bool))


def test_causal_mask_row_counts_increase_by_one() -> None:
    """Row ``i`` must permit exactly ``i + 1`` keys.

    Why it matters: a closed-form check on the whole mask at once. The count is
    ``i+1`` precisely because position ``i`` sees the prefix ``0..i`` inclusive.
    """
    size = 10
    counts = causal_mask(size)[0, 0].sum(dim=-1)
    assert torch.equal(counts, torch.arange(1, size + 1))


def test_causal_mask_of_size_one_is_a_single_true() -> None:
    assert causal_mask(1).shape == (1, 1, 1, 1)
    assert bool(causal_mask(1)[0, 0, 0, 0]) is True


def test_combine_masks_is_logical_and() -> None:
    """Composition must be AND, not OR.

    Why it matters: a position is legal only if *every* mask permits it. Using OR
    would make padding visible wherever causality allowed it.
    """
    a = torch.tensor([[True, True, False, False]])
    b = torch.tensor([[True, False, True, False]])
    assert torch.equal(combine_masks(a, b), a & b)
    assert combine_masks(a, b).tolist() == [[True, False, False, False]]


def test_combine_masks_ignores_none_and_returns_none_when_empty() -> None:
    """``None`` means "no constraint", so it must be a no-op in composition."""
    a = torch.tensor([True, False])
    assert torch.equal(combine_masks(None, a, None), a)
    assert combine_masks(None, None) is None


def test_combine_masks_rejects_float_masks() -> None:
    """Float masks must be refused.

    Why it matters: an additive float mask (0 / -inf) has the opposite "truthiness"
    to a boolean keep-mask. Accepting both silently would make the polarity of a
    call site unknowable. Better to fail at the boundary.
    """
    with pytest.raises(TypeError, match="boolean"):
        combine_masks(torch.zeros(2, 2))


def test_combine_masks_broadcasts_padding_with_causal() -> None:
    """A ``(B,1,1,L)`` pad mask and a ``(1,1,L,L)`` causal mask combine to ``(B,1,L,L)``."""
    tokens = torch.tensor([[5, 6, PAD], [7, 8, 9]])
    combined = combine_masks(padding_mask(tokens, PAD), causal_mask(3))
    assert combined.shape == (2, 1, 3, 3)


def test_decoder_mask_forbids_both_future_and_padding() -> None:
    """The decoder mask must be the intersection of causality and padding.

    Why it matters: decoder self-attention needs both constraints simultaneously.
    This asserts the exact expected matrix for a concrete batch, so any change in
    composition order or polarity shows up immediately.
    """
    tokens = torch.tensor([[5, 6, PAD, PAD]])
    mask = decoder_self_attention_mask(tokens, PAD)
    assert mask.shape == (1, 1, 4, 4)

    expected = torch.tensor(
        [
            [True, False, False, False],  # q0: sees only itself
            [True, True, False, False],   # q1: sees 0,1
            [True, True, False, False],   # q2: causality allows 0..2, padding kills 2
            [True, True, False, False],   # q3: causality allows 0..3, padding kills 2,3
        ]
    )
    assert torch.equal(mask[0, 0], expected)


def test_decoder_mask_never_permits_a_pad_key() -> None:
    """No query, at any position, may attend to a pad key."""
    tokens = torch.tensor([[5, 6, PAD, PAD], [1, 2, 3, PAD]])
    mask = decoder_self_attention_mask(tokens, PAD)
    is_pad = (tokens == PAD)[:, None, None, :]
    assert not bool((mask & is_pad).any()), "a pad position was attendable"


def test_masks_respect_device_argument() -> None:
    mask = causal_mask(4, device=torch.device("cpu"))
    assert mask.device.type == "cpu"


def test_negative_causal_mask_size_is_rejected() -> None:
    """A negative length is a caller error, not an empty mask."""
    with pytest.raises(ValueError, match="non-negative"):
        causal_mask(-1)
