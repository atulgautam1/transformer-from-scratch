r"""Scaled dot-product attention and multi-head attention.

Implements sections 3.2.1 and 3.2.2 of Vaswani et al. (2017), "Attention Is All You
Need". Built from primitive tensor ops only -- no ``nn.MultiheadAttention`` and no
``F.scaled_dot_product_attention``.

===============================================================================
1. Scaled dot-product attention (paper eq. 1)
===============================================================================

    Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) ) V

with Q in R^{L_q x d_k}, K in R^{L_k x d_k}, V in R^{L_k x d_v}.

Read it as a three-step pipeline:

    1. SCORE.     S = Q K^T              S[i, j] = <q_i, k_j>, an unnormalised
                                         affinity between query i and key j.
    2. NORMALISE. A = softmax(S / sqrt(d_k), dim=-1)
                                         Each row of A is a probability
                                         distribution over the L_k keys.
    3. MIX.       O = A V                o_i = sum_j A[i, j] v_j, a convex
                                         combination of the value vectors.

Step 3 is the important conceptual point: attention output is always a *weighted
average of values*. A single attention head can therefore only express one
"averaging pattern" per layer. That limitation is exactly what multi-head attention
(part 3 below) exists to lift.

-------------------------------------------------------------------------------
1.1 Why divide by sqrt(d_k)?  (paper sec. 3.2.1, footnote 4)
-------------------------------------------------------------------------------

This is the single most load-bearing constant in the paper. Suppose the components
of q and k are independent random variables with mean 0 and variance 1. Then for one
logit

    s = <q, k> = sum_{i=1}^{d_k} q_i k_i

    E[s]   = sum_i E[q_i] E[k_i]                      = 0
    Var(s) = sum_i Var(q_i k_i)
           = sum_i ( E[q_i^2] E[k_i^2] - (E[q_i]E[k_i])^2 )
           = sum_i (1 * 1 - 0)                        = d_k

So the logits have standard deviation sqrt(d_k). With the paper's d_k = 64 that is
+/- 8, which drives softmax into saturation: one weight goes to 1 and the rest to 0.
Saturation is fatal for *learning*, because the softmax Jacobian

    d A_i / d s_j = A_i (delta_ij - A_j)

vanishes as A becomes one-hot (A_i -> 1 makes A_i(1 - A_i) -> 0; A_i -> 0 kills the
whole row). The gradient signal into Q and K dies at initialisation.

Dividing by sqrt(d_k) rescales the logits back to unit variance:

    Var(s / sqrt(d_k)) = Var(s) / d_k = 1

which keeps the softmax in its responsive region. ``test_logit_variance_is_unit_after_scaling``
verifies this numerically; ``test_unscaled_logits_have_std_sqrt_dk`` verifies the
failure mode it prevents.

Note that this factor is a *fixed constant*, not a learned temperature. The paper
chose dot-product attention over additive (Bahdanau) attention
``v^T tanh(W_q q + W_k k)`` because, with the scaling fix in place, quality is
comparable while the computation is two dense matmuls -- which map directly onto GPU
matrix-multiply hardware.

-------------------------------------------------------------------------------
1.2 Why masks are applied to logits, not to weights
-------------------------------------------------------------------------------

A forbidden position must receive *exactly zero* weight, and the remaining weights
must still sum to 1. Zeroing entries of A after the softmax would break the second
requirement (the row would sum to less than 1, silently shrinking the output and
changing its scale). So the mask is applied *before* the softmax, by replacing
forbidden logits with a very negative number; the softmax then renormalises over the
surviving positions automatically.

We replace with ``torch.finfo(dtype).min`` rather than ``-inf`` for one specific
reason: a row with *every* position forbidden. With ``-inf`` every term of the
softmax is ``exp(-inf - (-inf)) = exp(nan) = nan``, and the NaN propagates into the
loss and then into every gradient in the model. With ``finfo.min`` all logits in such
a row are equal and finite, so softmax returns a uniform distribution and the output
stays finite. Those rows correspond to pad queries, which the loss excludes anyway.
``test_fully_masked_row_produces_no_nan`` pins this behaviour down.

===============================================================================
2. Tensor shapes
===============================================================================

Throughout, with B = batch, h = heads, L_q / L_k = query / key length:

    query                (B, h, L_q, d_k)
    key                  (B, h, L_k, d_k)
    value                (B, h, L_k, d_v)
    scores / weights     (B, h, L_q, L_k)
    output               (B, h, L_q, d_v)

The leading ``(B, h)`` dims are pure batch dimensions as far as ``torch.matmul`` is
concerned: all B*h attention problems are solved by a single batched matmul, with no
Python loop over heads. ``L_q`` and ``L_k`` differ for cross-attention, where queries
come from the decoder and keys/values from the encoder output.

===============================================================================
3. Multi-head attention (paper eq. 2, sec. 3.2.2)
===============================================================================

    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
    head_i             = Attention(Q W_i^Q, K W_i^K, V W_i^V)

with W_i^Q, W_i^K in R^{d_model x d_k}, W_i^V in R^{d_model x d_v},
W^O in R^{h*d_v x d_model}, and the paper's choice d_k = d_v = d_model / h.

Why this is free, and why it helps:

* **Free.** Because h * d_k = d_model, the h projections concatenated are just one
  ``d_model x d_model`` matrix. Total FLOPs equal single-head attention computed at
  full width d_model. Multi-head costs nothing over single-head.
* **Helps.** Per part 1, one head computes one weighted average -- one relation. Eight
  heads in 64-dimensional subspaces compute eight relations in parallel, which the
  paper visualises in Figures 3-5 (heads specialising on syntactic dependency,
  coreference, local position). Table 3 row A shows both single-head and
  too-many-head configurations scoring worse than h = 8.

Implementation: rather than h separate small ``Linear`` layers, we use one
``Linear(d_model, d_model)`` per role and then *reshape* its output into h heads:

    (B, L, d_model) --view--> (B, L, h, d_k) --transpose--> (B, h, L, d_k)

This is mathematically identical to h independent projections -- the block structure
is implicit in the reshape -- and is how the operation is made fast.
``test_multihead_equals_manual_per_head_loop`` asserts the equivalence against an
explicit per-head loop.
"""

from __future__ import annotations

import math

import torch
from torch import nn

__all__ = [
    "MultiHeadAttention",
    "masked_fill_value",
    "scaled_dot_product_attention",
]


def masked_fill_value(dtype: torch.dtype) -> float:
    """The value substituted into forbidden attention logits.

    ``torch.finfo(dtype).min`` -- the most negative finite number in ``dtype`` -- and
    deliberately not ``-inf``. See section 1.2 of the module docstring: ``-inf``
    produces NaN for a fully-masked row, which then contaminates the whole model.
    """
    return torch.finfo(dtype).min


def _normalize_mask(mask: torch.Tensor, target_dim: int = 4) -> torch.Tensor:
    """Left-pad a mask with singleton dims so it broadcasts against the logits.

    Accepted inputs (True = attend, per the project convention in
    ``transformer.modules.masking``):

        (L_q, L_k)          -> (1, 1, L_q, L_k)     e.g. a bare causal mask
        (B, L_q, L_k)       -> (B, 1, L_q, L_k)     per-example, shared across heads
        (B, h, L_q, L_k)    -> unchanged            fully explicit

    A 2D mask is read as ``(L_q, L_k)`` and never as ``(B, L_k)``; the latter would be
    ambiguous, so key-padding masks must arrive already shaped ``(B, 1, 1, L_k)`` from
    ``masking.padding_mask``.

    A mask with *more* dims than the logits is accepted as long as the extra leading
    dims are singletons, so the 4D output of ``masking.causal_mask`` can be used
    directly against unbatched or single-batch logits without the caller squeezing it
    by hand.
    """
    if mask.dtype != torch.bool:
        raise TypeError(
            f"mask must be a boolean tensor where True means 'attend', got dtype "
            f"{mask.dtype}. Additive float masks are not supported -- the sign "
            "convention would be ambiguous."
        )
    while mask.dim() > target_dim and mask.size(0) == 1:
        mask = mask.squeeze(0)
    if mask.dim() > target_dim:
        raise ValueError(
            f"mask has {mask.dim()} dims and non-singleton leading dims, cannot "
            f"broadcast against {target_dim}-dim logits: {tuple(mask.shape)}"
        )
    while mask.dim() < target_dim:
        mask = mask.unsqueeze(0 if mask.dim() < 2 else -3)
    return mask


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
    dropout: nn.Dropout | None = None,
    *,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Compute ``softmax(Q K^T / sqrt(d_k)) V``.

    Args:
        query: ``(..., L_q, d_k)``.
        key:   ``(..., L_k, d_k)``.
        value: ``(..., L_k, d_v)``.
        mask: Optional boolean mask broadcastable to ``(..., L_q, L_k)``, where
            **True means the position may be attended to**. Applied to the logits
            before the softmax.
        dropout: Optional dropout module applied to the attention weights after the
            softmax (paper sec. 5.4 applies dropout to attention weights). Passed as a
            module rather than a probability so the caller controls train/eval state.
        scale: Override for the ``1 / sqrt(d_k)`` factor. Exists for the variance
            property test, which needs to measure unscaled logits (``scale=1.0``).
            Leave as ``None`` in all production paths.

    Returns:
        ``(output, weights)`` where ``output`` is ``(..., L_q, d_v)`` and ``weights``
        is ``(..., L_q, L_k)``. The weights are returned unconditionally because they
        are needed for the attention-visualisation notebook and for several property
        tests; they are cheap to return (no copy).

    Leading dimensions are arbitrary batch dims, so this works for an unbatched
    ``(L, d)`` problem, a batched ``(B, L, d)`` one, or the multi-head
    ``(B, h, L, d)`` case, with no change in code.
    """
    if query.size(-1) != key.size(-1):
        raise ValueError(
            f"query and key must share d_k, got {query.size(-1)} and {key.size(-1)}"
        )
    if key.size(-2) != value.size(-2):
        raise ValueError(
            f"key and value must share L_k, got {key.size(-2)} and {value.size(-2)}"
        )

    d_k = query.size(-1)
    if scale is None:
        # The 1/sqrt(d_k) of eq. 1. See module docstring section 1.1.
        scale = 1.0 / math.sqrt(d_k)

    # ---- 1. SCORE: pairwise query-key affinities ---------------------------
    # (..., L_q, d_k) @ (..., d_k, L_k) -> (..., L_q, L_k)
    scores = torch.matmul(query, key.transpose(-2, -1)) * scale

    # ---- 2. MASK (before softmax, see docstring section 1.2) ---------------
    if mask is not None:
        mask = _normalize_mask(mask, target_dim=scores.dim())
        scores = scores.masked_fill(~mask, masked_fill_value(scores.dtype))

    # ---- 3. NORMALISE ------------------------------------------------------
    # Softmax in float32 even when the inputs are fp16/bf16. Attention logits are
    # the most overflow-prone tensor in the model, and half-precision exponentials
    # lose enough mantissa to visibly perturb the weights. This costs nothing in
    # fp32 (the cast is a no-op) and is what makes deviation D3 (AMP) safe.
    compute_dtype = scores.dtype if scores.dtype.itemsize >= 4 else torch.float32
    weights = torch.softmax(scores.to(compute_dtype), dim=-1).to(scores.dtype)

    if dropout is not None:
        weights = dropout(weights)

    # ---- 4. MIX: convex combination of value vectors -----------------------
    # (..., L_q, L_k) @ (..., L_k, d_v) -> (..., L_q, d_v)
    output = torch.matmul(weights, value)
    return output, weights


class MultiHeadAttention(nn.Module):
    r"""Multi-head attention (paper eq. 2).

    Serves all three attention roles in the architecture, distinguished only by what
    the caller passes:

        encoder self-attention      ``mha(x, x, x, mask=src_pad_mask)``
        decoder masked self-attn    ``mha(y, y, y, mask=pad_and_causal_mask)``
        encoder-decoder cross-attn  ``mha(y, memory, memory, mask=src_pad_mask)``

    The module itself is identical in all three; only the tensors and masks differ.
    That is a genuine simplification of the architecture, and worth noticing: the
    paper's Figure 1 has three attention blocks but only one attention mechanism.

    Args:
        d_model: Model width. Must be divisible by ``n_heads``.
        n_heads: Number of attention heads ``h``.
        dropout: Dropout probability on the attention weights.
        bias: Whether the four projections carry bias terms. The paper does not
            specify attention biases; ``True`` matches the common reference
            implementations and is logged in ``docs/deviations.md``.

    Attributes:
        d_k: Per-head query/key dimension, ``d_model // n_heads``.
        d_v: Per-head value dimension, equal to ``d_k`` as in the paper.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads}): "
                "multi-head attention splits d_model into h equal subspaces."
            )

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.d_v = d_model // n_heads

        # One fused Linear per role instead of h small ones. w_q holds all of
        # W_1^Q..W_h^Q side by side; the split into heads happens in _split_heads.
        self.w_q = nn.Linear(d_model, d_model, bias=bias)
        self.w_k = nn.Linear(d_model, d_model, bias=bias)
        self.w_v = nn.Linear(d_model, d_model, bias=bias)
        self.w_o = nn.Linear(d_model, d_model, bias=bias)

        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Xavier-uniform initialisation.

        The paper does not state its initialisation scheme. Xavier/Glorot uniform
        keeps the forward activation variance roughly constant across the projection,
        which is what the ``1/sqrt(d_k)`` analysis in the module docstring assumes
        about its inputs. Logged as a deviation (the paper is simply silent).
        """
        for projection in (self.w_q, self.w_k, self.w_v, self.w_o):
            nn.init.xavier_uniform_(projection.weight)
            if projection.bias is not None:
                nn.init.zeros_(projection.bias)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, L, d_model)`` -> ``(B, h, L, d_head)``.

        ``view`` splits the feature axis into ``(h, d_head)``; ``transpose`` moves the
        head axis next to the batch axis so that the trailing two dims are the
        ``(L, d_head)`` matrix each head attends over.
        """
        batch, length, _ = x.shape
        return x.view(batch, length, self.n_heads, self.d_k).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, h, L, d_head)`` -> ``(B, L, h * d_head)``: the Concat of eq. 2.

        ``contiguous()`` is required because ``transpose`` only permutes strides, and
        ``view`` needs a contiguous buffer.
        """
        batch, _, length, _ = x.shape
        return x.transpose(1, 2).contiguous().view(batch, length, self.d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Apply multi-head attention.

        Args:
            query: ``(B, L_q, d_model)``.
            key:   ``(B, L_k, d_model)``.
            value: ``(B, L_k, d_model)``.
            mask: Optional boolean mask (True = attend) broadcastable to
                ``(B, h, L_q, L_k)``.
            return_weights: If True, also return the per-head attention weights
                ``(B, h, L_q, L_k)`` for visualisation or testing.

        Returns:
            ``(B, L_q, d_model)``, or that tensor paired with the weights.
        """
        for name, tensor in (("query", query), ("key", key), ("value", value)):
            if tensor.dim() != 3:
                raise ValueError(
                    f"{name} must be (B, L, d_model), got {tuple(tensor.shape)}"
                )
            if tensor.size(-1) != self.d_model:
                raise ValueError(
                    f"{name} has width {tensor.size(-1)}, expected d_model="
                    f"{self.d_model}"
                )

        # Project, then split into heads. Projection happens at full width in one
        # matmul; the per-head structure is created by the reshape that follows.
        q = self._split_heads(self.w_q(query))  # (B, h, L_q, d_k)
        k = self._split_heads(self.w_k(key))    # (B, h, L_k, d_k)
        v = self._split_heads(self.w_v(value))  # (B, h, L_k, d_v)

        # All B*h attention problems in one batched call.
        attended, weights = scaled_dot_product_attention(
            q, k, v, mask=mask, dropout=self.dropout
        )

        # Concat the heads and apply the output projection W^O.
        output = self.w_o(self._merge_heads(attended))

        if return_weights:
            return output, weights
        return output

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, n_heads={self.n_heads}, "
            f"d_k={self.d_k}, d_v={self.d_v}"
        )
