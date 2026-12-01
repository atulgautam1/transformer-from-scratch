"""Milestone M1 property tests: scaled dot-product and multi-head attention.

Every test here asserts a *mathematical* property -- a closed form, a conservation
law, an invariance, a gradient path, or an identity against an independently written
reference -- rather than only that a tensor of the right shape comes back. Shape
assertions appear, but never as the sole content of a test: a wrong implementation
passes those.

Tolerance discipline (see ``conftest.py``): anything that passed through a BLAS
matmul is compared with ``assert_close`` at dtype-appropriate tolerance.
``assert_structurally_zero`` is reserved for values that are zero by construction
rather than by cancellation -- masked softmax weights, and gradients blocked by
``masked_fill`` -- where "exactly zero" is itself the property under test.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from transformer.modules import (
    MultiHeadAttention,
    causal_mask,
    masked_fill_value,
    padding_mask,
    scaled_dot_product_attention,
)

from .conftest import assert_close, assert_structurally_zero

# ===========================================================================
# Reference implementation, written independently of the production code.
#
# Tests that compare against this are the strongest evidence in the suite: the
# reference loops over heads explicitly and slices the projection matrices by hand,
# so it shares no code path with the view/transpose trick that makes the real
# implementation fast. If the reshape mapped head i to the wrong rows of W^Q, this
# reference would disagree.
# ===========================================================================


def manual_multihead(
    mha: MultiHeadAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Compute multi-head attention with an explicit per-head Python loop.

    Returns ``(output, per_head_outputs)`` where each per-head output is
    ``(B, L_q, d_v)``.
    """
    d_k = mha.d_k
    heads: list[torch.Tensor] = []

    for i in range(mha.n_heads):
        sl = slice(i * d_k, (i + 1) * d_k)

        # nn.Linear stores weight as (out_features, in_features) and computes
        # x @ W.T + b, so head i's projection is rows [i*d_k : (i+1)*d_k] of W.
        def project(x: torch.Tensor, layer: nn.Linear, sl: slice = sl) -> torch.Tensor:
            out = x @ layer.weight[sl, :].t()
            if layer.bias is not None:
                out = out + layer.bias[sl]
            return out

        q_i = project(query, mha.w_q)
        k_i = project(key, mha.w_k)
        v_i = project(value, mha.w_v)

        head_i, _ = scaled_dot_product_attention(q_i, k_i, v_i, mask=mask)
        heads.append(head_i)

    concatenated = torch.cat(heads, dim=-1)  # the Concat of paper eq. 2
    return mha.w_o(concatenated), heads


# ===========================================================================
# 1. The 1/sqrt(d_k) scaling -- paper sec. 3.2.1, footnote 4
# ===========================================================================


@pytest.mark.statistical
def test_scaled_logits_have_unit_standard_deviation() -> None:
    """With unit-variance Q and K, scaled logits must have std ~= 1.

    THE central property of the paper's attention. Derivation: for
    ``s = <q, k> = sum_i q_i k_i`` with independent unit-variance components,
    ``Var(s) = d_k``, so ``Var(s / sqrt(d_k)) = 1``.

    Why it matters: unit-variance logits keep softmax inside its responsive region,
    where the Jacobian ``dA_i/ds_j = A_i(delta_ij - A_j)`` is far from zero. This is
    what allows Q and K to receive gradient at initialisation.

    Statistical: fixed seed, ~262k logits, 5% relative tolerance.
    """
    batch, heads, length, d_k = 8, 8, 64, 64
    query = torch.randn(batch, heads, length, d_k)
    key = torch.randn(batch, heads, length, d_k)

    scale = 1.0 / math.sqrt(d_k)
    logits = torch.matmul(query, key.transpose(-2, -1)) * scale

    assert logits.std().item() == pytest.approx(1.0, rel=0.05)
    assert logits.mean().item() == pytest.approx(0.0, abs=0.05)


@pytest.mark.statistical
def test_unscaled_logits_have_standard_deviation_sqrt_dk() -> None:
    """Without the scaling, logit std must be ~= sqrt(d_k) -- the failure mode.

    Why it matters: this is the other half of the argument. Asserting that the
    problem is real (std ~= 8 for d_k = 64, i.e. logits spanning roughly +/-24)
    turns the paper's footnote into a measured fact rather than a quoted claim. The
    ``scale`` parameter exists on the production function solely so this test can
    measure the unscaled case without reimplementing the scoring step.
    """
    d_k = 64
    query = torch.randn(4, 8, 64, d_k)
    key = torch.randn(4, 8, 64, d_k)

    _, weights_unscaled = scaled_dot_product_attention(
        query, key, torch.randn(4, 8, 64, d_k), scale=1.0
    )
    logits = torch.matmul(query, key.transpose(-2, -1))

    assert logits.std().item() == pytest.approx(math.sqrt(d_k), rel=0.05)

    # And the consequence: the weight distribution is far more peaked than it
    # should be. Max weight per row approaches 1 as the logits saturate.
    assert weights_unscaled.max(dim=-1).values.mean().item() > 0.5


@pytest.mark.statistical
def test_scaling_keeps_softmax_out_of_saturation() -> None:
    """Scaled attention must be measurably less peaked than unscaled attention.

    Why it matters: states the *purpose* of the scaling directly in terms of the
    quantity that matters for learning -- how close the weights are to one-hot.
    A one-hot softmax has a vanishing Jacobian and therefore passes no gradient.
    """
    d_k = 64
    query = torch.randn(4, 4, 32, d_k)
    key = torch.randn(4, 4, 32, d_k)
    value = torch.randn(4, 4, 32, d_k)

    _, scaled = scaled_dot_product_attention(query, key, value)
    _, unscaled = scaled_dot_product_attention(query, key, value, scale=1.0)

    peak_scaled = scaled.max(dim=-1).values.mean().item()
    peak_unscaled = unscaled.max(dim=-1).values.mean().item()
    assert peak_scaled < peak_unscaled, (
        "the 1/sqrt(d_k) factor must reduce softmax peakedness; "
        f"got scaled={peak_scaled:.4f} unscaled={peak_unscaled:.4f}"
    )


def test_default_scale_equals_one_over_sqrt_dk() -> None:
    """The default scaling must be exactly ``1/sqrt(d_k)``, not an approximation."""
    d_k = 16
    query, key = torch.randn(2, 5, d_k), torch.randn(2, 7, d_k)
    value = torch.randn(2, 7, 3)

    default_out, _ = scaled_dot_product_attention(query, key, value)
    explicit_out, _ = scaled_dot_product_attention(
        query, key, value, scale=1.0 / math.sqrt(d_k)
    )
    assert_close(default_out, explicit_out, "default scale must be 1/sqrt(d_k)")


# ===========================================================================
# 2. Softmax conservation laws
# ===========================================================================


def test_attention_weights_sum_to_one_over_keys() -> None:
    """Each query's weight row must sum to 1.

    Why it matters: the output is a *convex combination* of value vectors. If rows
    did not sum to 1 the output magnitude would drift with sequence length, breaking
    the residual stream's scale and hence LayerNorm's assumptions downstream.
    Compared with tolerance, not equality: a softmax sums to 1 only up to rounding.
    """
    _, weights = scaled_dot_product_attention(
        torch.randn(3, 4, 6, 8), torch.randn(3, 4, 9, 8), torch.randn(3, 4, 9, 5)
    )
    row_sums = weights.sum(dim=-1)
    assert_close(row_sums, torch.ones_like(row_sums), "attention rows must sum to 1")


def test_attention_weights_are_nonnegative() -> None:
    """Weights must be >= 0 exactly -- structural, since softmax outputs exp()/sum.

    Why it matters: together with the row sum this establishes that attention is a
    genuine probability distribution over positions, which is what licenses reading
    the weights as "how much position i attends to position j" in the visualisation
    notebook.
    """
    _, weights = scaled_dot_product_attention(
        torch.randn(2, 3, 5, 8), torch.randn(2, 3, 5, 8), torch.randn(2, 3, 5, 8)
    )
    assert bool((weights >= 0).all()), "softmax output must be non-negative"


# ===========================================================================
# 3. Closed-form identities
# ===========================================================================


def test_identity_values_make_output_equal_the_weight_matrix() -> None:
    """``Attention(Q, K, I) == softmax(QK^T/sqrt(d_k))``.

    Why it matters: an exact algebraic identity that pins down the *final matmul*.
    With ``V = I`` the mixing step ``O = A V`` reduces to ``O = A``, so the returned
    output must equal the returned weights. This catches a transposed or misordered
    final multiplication, which otherwise still produces plausibly-shaped output.
    """
    length, d_k = 6, 8
    query, key = torch.randn(length, d_k), torch.randn(length, d_k)
    identity = torch.eye(length)

    output, weights = scaled_dot_product_attention(query, key, identity)
    assert_close(output, weights, "V = I must make the output equal the weights")


def test_identical_keys_give_uniform_weights_and_mean_of_values() -> None:
    """If every key is the same vector, output must equal the mean of the values.

    Closed form: identical keys make every logit identical, so softmax returns
    ``1/L_k`` for every position and ``O = sum_j (1/L_k) v_j = mean(V)``.

    Why it matters: an end-to-end analytic check with a hand-derivable answer,
    independent of the implementation's internals. It also confirms the degenerate
    case behaves sensibly rather than producing NaN or a biased result.
    """
    length_q, length_k, d_k, d_v = 4, 7, 8, 5
    query = torch.randn(length_q, d_k)
    key = torch.randn(1, d_k).expand(length_k, d_k).contiguous()
    value = torch.randn(length_k, d_v)

    output, weights = scaled_dot_product_attention(query, key, value)

    expected_weights = torch.full((length_q, length_k), 1.0 / length_k)
    assert_close(weights, expected_weights, "identical keys must give uniform weights")

    expected_output = value.mean(dim=0, keepdim=True).expand(length_q, d_v)
    assert_close(output, expected_output, "uniform weights must give the value mean")


def test_matches_hand_computed_two_key_example() -> None:
    """Full manual arithmetic on a 1-query, 2-key problem.

    Setup: ``q = [1, 0]``, ``k = [[1, 0], [0, 1]]``, ``v = [[1, 2], [3, 4]]``,
    ``d_k = 2``.

        logits   = [<q,k0>, <q,k1>] / sqrt(2) = [1, 0] / sqrt(2)
        a0       = exp(1/sqrt 2) / (exp(1/sqrt 2) + exp(0))
        output   = a0 * [1, 2] + a1 * [3, 4]

    Why it matters: every other test checks a property; this one checks the *number*.
    It is the only test that would catch a consistent error shared by both the
    implementation and a property-based expectation -- for example dividing by
    ``d_k`` instead of ``sqrt(d_k)``, which preserves every invariance above.
    """
    query = torch.tensor([[1.0, 0.0]])
    key = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    value = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    output, weights = scaled_dot_product_attention(query, key, value)

    e0, e1 = math.exp(1.0 / math.sqrt(2.0)), math.exp(0.0)
    a0, a1 = e0 / (e0 + e1), e1 / (e0 + e1)

    assert_close(weights, torch.tensor([[a0, a1]]), "hand-computed weights")
    assert_close(
        output,
        torch.tensor([[a0 * 1.0 + a1 * 3.0, a0 * 2.0 + a1 * 4.0]]),
        "hand-computed output",
    )


def test_output_is_invariant_to_joint_permutation_of_keys_and_values() -> None:
    """Permuting keys and values together must not change the output.

    Why it matters: attention is a *set* operation over the key/value positions --
    it has no built-in notion of order. This test is the formal statement of the
    fact that motivates positional encoding (paper sec. 3.5, milestone M2). It also
    rules out an implementation that accidentally depends on index order, e.g. via a
    cumulative operation.
    """
    length_k = 6
    query = torch.randn(3, 8)
    key, value = torch.randn(length_k, 8), torch.randn(length_k, 4)

    output, _ = scaled_dot_product_attention(query, key, value)

    perm = torch.randperm(length_k)
    permuted_output, _ = scaled_dot_product_attention(query, key[perm], value[perm])

    assert_close(
        permuted_output, output, "attention must be permutation-invariant over keys"
    )


# ===========================================================================
# 4. Masking: zero weight, renormalisation, and no gradient leakage
# ===========================================================================


def test_masked_positions_receive_exactly_zero_weight() -> None:
    """A forbidden key must get weight exactly ``0.0``.

    Structural, not approximate: ``masked_fill`` sets the logit to
    ``finfo.min``, and ``exp(finfo.min - row_max)`` underflows to exactly zero.
    Asserting exact zero is strictly stronger than a tolerance -- it says there is
    no leakage at all, rather than not much.
    """
    tokens = torch.tensor([[5, 6, 0, 0]])
    mask = padding_mask(tokens, pad_id=0)

    _, weights = scaled_dot_product_attention(
        torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8), mask
    )
    forbidden = weights[..., 2:]
    assert_structurally_zero(forbidden, "pad keys must receive exactly zero weight")


def test_mask_renormalises_the_surviving_weights() -> None:
    """Rows must still sum to 1 after masking.

    Why it matters: this is why the mask is applied to the *logits* before the
    softmax rather than to the weights after it. Zeroing weights post-softmax would
    leave rows summing to less than 1, silently scaling the output down in
    proportion to how much padding happened to be in the batch.
    """
    tokens = torch.tensor([[5, 6, 0, 0], [1, 2, 3, 0]])
    mask = padding_mask(tokens, pad_id=0)

    _, weights = scaled_dot_product_attention(
        torch.randn(2, 2, 4, 8), torch.randn(2, 2, 4, 8), torch.randn(2, 2, 4, 8), mask
    )
    row_sums = weights.sum(dim=-1)
    assert_close(
        row_sums, torch.ones_like(row_sums), "masked rows must renormalise to 1"
    )


def test_masking_a_key_matches_deleting_it() -> None:
    """Masking position j must give the same result as removing j entirely.

    Why it matters: the semantic definition of masking. If masking merely
    *downweighted* a position rather than eliminating it, this equality would fail.
    """
    length_k, d_k, d_v = 5, 8, 4
    query = torch.randn(2, d_k)
    key, value = torch.randn(length_k, d_k), torch.randn(length_k, d_v)

    keep = torch.ones(length_k, dtype=torch.bool)
    keep[3] = False
    masked_out, _ = scaled_dot_product_attention(
        query, key, value, keep[None, :].expand(2, length_k)
    )
    deleted_out, _ = scaled_dot_product_attention(query, key[keep], value[keep])

    assert_close(masked_out, deleted_out, "masking must be equivalent to deletion")


def test_causal_mask_blocks_all_gradient_from_future_positions() -> None:
    """No gradient path may exist from input ``j`` to output ``i`` when ``j > i``.

    This is the strongest causality test available, and it is exact. We build the
    full Jacobian ``d out[i] / d x[j]`` by autograd and require every future block to
    be identically zero. Zero is guaranteed by construction on two independent
    paths: the value path carries weight ``A[i,j] == 0``, and the key/query path is
    cut by ``masked_fill``, which passes no gradient at masked entries.

    Why it matters above all other tests: a decoder that leaks even one position of
    future context still trains to a low loss and still produces fluent output, then
    fails at inference time when that context genuinely does not exist. Loss curves
    cannot detect it. Only a causality proof can.

    Done in float64 with q = k = v = x so that a single Jacobian covers leakage
    through all three routes simultaneously.
    """
    length, dim = 5, 4
    x = torch.randn(length, dim, dtype=torch.float64)
    mask = causal_mask(length)

    def forward(inp: torch.Tensor) -> torch.Tensor:
        output, _ = scaled_dot_product_attention(inp, inp, inp, mask=mask)
        return output

    jacobian = torch.autograd.functional.jacobian(forward, x)
    assert jacobian.shape == (length, dim, length, dim)

    for i in range(length):
        for j in range(i + 1, length):
            assert_structurally_zero(
                jacobian[i, :, j, :],
                f"output position {i} has a gradient path to future input {j}",
            )

    # Sanity: the permitted directions must NOT be zero, otherwise the test above
    # would pass trivially for an implementation that returns a constant.
    assert jacobian[length - 1, :, 0, :].abs().max() > 0, (
        "the last position must depend on the first; causality test is vacuous"
    )


def test_causal_attention_prefix_is_unaffected_by_later_tokens() -> None:
    """Perturbing a future token must not change earlier outputs.

    The same guarantee as the Jacobian test, approached from the forward direction
    instead of the gradient. Why both: the Jacobian proves no *differentiable* path
    exists, while this catches any non-differentiable dependence -- an index, a
    control-flow branch on sequence content, an in-place write.
    """
    batch, length, dim = 2, 6, 8
    x = torch.randn(batch, length, dim)
    mask = causal_mask(length)

    before, _ = scaled_dot_product_attention(x, x, x, mask=mask)

    perturbed = x.clone()
    perturbed[:, -1, :] = torch.randn(batch, dim) * 100.0  # large, to be unmissable
    after, _ = scaled_dot_product_attention(perturbed, perturbed, perturbed, mask=mask)

    assert_close(
        after[:, :-1], before[:, :-1], "earlier outputs changed when a future token did"
    )
    assert not torch.allclose(after[:, -1], before[:, -1]), (
        "the final position should change; the perturbation did not take effect"
    )


def test_fully_masked_row_produces_no_nan() -> None:
    """A row with every key forbidden must stay finite.

    Why it matters: this is the reason the implementation fills with
    ``finfo.min`` and not ``-inf``. With ``-inf``, softmax computes
    ``exp(-inf - (-inf)) = exp(nan)``, one NaN appears, and on the backward pass it
    propagates into every parameter in the model -- a total training failure whose
    cause is several layers removed from the symptom. Such rows occur in practice
    for pad queries in decoder self-attention.

    With ``finfo.min`` the row's logits are all equal, so softmax returns a uniform
    distribution. Those outputs are meaningless, but they are finite, and the loss
    excludes pad positions so they never reach the gradient.
    """
    length_k = 4
    mask = torch.ones(3, length_k, dtype=torch.bool)
    mask[1] = False  # query 1 may attend to nothing

    output, weights = scaled_dot_product_attention(
        torch.randn(3, 8), torch.randn(length_k, 8), torch.randn(length_k, 6), mask
    )

    assert bool(torch.isfinite(output).all()), "fully-masked row produced non-finite output"
    assert bool(torch.isfinite(weights).all()), "fully-masked row produced non-finite weights"
    assert_close(
        weights[1],
        torch.full((length_k,), 1.0 / length_k),
        "a fully-masked row must fall back to a uniform distribution",
    )


def test_fill_value_is_finite_and_very_negative() -> None:
    """``masked_fill_value`` must be finite (not -inf) yet dominate real logits."""
    for dtype in (torch.float32, torch.float64, torch.float16):
        value = masked_fill_value(dtype)
        assert math.isfinite(value), f"{dtype} fill value must be finite, got {value}"
        assert value < -1e3, f"{dtype} fill value must be very negative, got {value}"


def test_float_mask_is_rejected() -> None:
    """Only boolean masks are accepted, so polarity can never be ambiguous."""
    with pytest.raises(TypeError, match="boolean"):
        scaled_dot_product_attention(
            torch.randn(2, 4), torch.randn(2, 4), torch.randn(2, 4), torch.zeros(2, 2)
        )


# ===========================================================================
# 5. Gradient correctness
# ===========================================================================


def test_gradcheck_against_numerical_jacobian() -> None:
    """Analytic gradients must match finite differences (float64).

    Why it matters: every other test exercises the forward pass. ``gradcheck``
    independently validates the backward pass against numerically estimated
    derivatives, covering the softmax Jacobian, both matmuls and the transpose. A
    forward-correct implementation with a subtly wrong backward would train to a
    worse optimum with no error ever raised.
    """
    length_q, length_k, d_k, d_v = 3, 4, 5, 2
    query = torch.randn(length_q, d_k, dtype=torch.float64, requires_grad=True)
    key = torch.randn(length_k, d_k, dtype=torch.float64, requires_grad=True)
    value = torch.randn(length_k, d_v, dtype=torch.float64, requires_grad=True)

    def forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        output, _ = scaled_dot_product_attention(q, k, v)
        return output

    assert torch.autograd.gradcheck(forward, (query, key, value), eps=1e-6, atol=1e-7)


def test_gradcheck_with_a_causal_mask() -> None:
    """Gradients must also be correct in the presence of a mask.

    Why it matters: ``masked_fill`` participates in the backward pass. Checking the
    masked case separately ensures the mask does not merely zero the forward weights
    while leaving a spurious gradient route open.
    """
    length, dim = 4, 3
    args = tuple(
        torch.randn(length, dim, dtype=torch.float64, requires_grad=True)
        for _ in range(3)
    )
    mask = causal_mask(length)

    def forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        output, _ = scaled_dot_product_attention(q, k, v, mask=mask)
        return output

    assert torch.autograd.gradcheck(forward, args, eps=1e-6, atol=1e-7)


# ===========================================================================
# 6. Shape contracts and input validation
# ===========================================================================


@pytest.mark.parametrize(
    ("q_shape", "k_shape", "v_shape", "out_shape"),
    [
        ((4, 8), (4, 8), (4, 8), (4, 8)),                    # unbatched self-attn
        ((2, 4, 8), (2, 4, 8), (2, 4, 8), (2, 4, 8)),        # batched
        ((2, 3, 4, 8), (2, 3, 4, 8), (2, 3, 4, 8), (2, 3, 4, 8)),  # multi-head
        ((2, 3, 5, 8), (2, 3, 9, 8), (2, 3, 9, 6), (2, 3, 5, 6)),  # cross-attn
    ],
)
def test_output_shapes_for_arbitrary_leading_dims(
    q_shape: tuple[int, ...],
    k_shape: tuple[int, ...],
    v_shape: tuple[int, ...],
    out_shape: tuple[int, ...],
) -> None:
    """Leading dims are pure batch dims; L_q may differ from L_k; d_v from d_k.

    Why it matters: the cross-attention case (row 4) is the one that breaks naive
    implementations which assume a square attention matrix. The encoder-decoder
    attention in paper Figure 1 has exactly this asymmetry.
    """
    output, weights = scaled_dot_product_attention(
        torch.randn(*q_shape), torch.randn(*k_shape), torch.randn(*v_shape)
    )
    assert output.shape == out_shape
    assert weights.shape == (*q_shape[:-2], q_shape[-2], k_shape[-2])


def test_mismatched_dk_is_rejected() -> None:
    with pytest.raises(ValueError, match="d_k"):
        scaled_dot_product_attention(
            torch.randn(4, 8), torch.randn(4, 16), torch.randn(4, 8)
        )


def test_mismatched_key_value_length_is_rejected() -> None:
    with pytest.raises(ValueError, match="L_k"):
        scaled_dot_product_attention(
            torch.randn(4, 8), torch.randn(5, 8), torch.randn(6, 8)
        )


# ===========================================================================
# 7. Multi-head attention
# ===========================================================================


def test_multihead_matches_explicit_per_head_reference() -> None:
    """The fused implementation must equal an explicit per-head loop.

    Why it matters: the production code never materialises the per-head projection
    matrices -- it projects at full width and reshapes. That reshape is where head i
    gets bound to rows ``[i*d_k : (i+1)*d_k]`` of ``W^Q``. The reference slices those
    rows by hand and loops, sharing no code with the reshape. Agreement between the
    two is direct evidence that paper eq. 2 is implemented, not merely something of
    the right shape.
    """
    torch.manual_seed(0)
    mha = MultiHeadAttention(d_model=32, n_heads=4, dropout=0.0).eval()
    x = torch.randn(2, 6, 32)

    fused = mha(x, x, x)
    reference, _ = manual_multihead(mha, x, x, x)

    assert_close(fused, reference, "fused multi-head must equal per-head loop")


def test_multihead_matches_reference_under_a_mask() -> None:
    """Head equivalence must also hold with a causal mask applied."""
    mha = MultiHeadAttention(d_model=16, n_heads=2, dropout=0.0).eval()
    x = torch.randn(2, 5, 16)
    mask = causal_mask(5)

    assert_close(
        mha(x, x, x, mask=mask),
        manual_multihead(mha, x, x, x, mask=mask)[0],
        "masked multi-head must equal the masked per-head loop",
    )


def test_single_head_reduces_to_plain_attention() -> None:
    """With h = 1, multi-head must equal ``W^O * Attention(xW^Q, xW^K, xW^V)``.

    Why it matters: the h = 1 case removes the splitting and concatenation entirely,
    so this isolates the projections from the head bookkeeping. Paper Table 3 row A
    reports h = 1 as a real configuration, so it must also be correct, not just
    non-crashing.
    """
    mha = MultiHeadAttention(d_model=12, n_heads=1, dropout=0.0).eval()
    x = torch.randn(2, 4, 12)

    attended, _ = scaled_dot_product_attention(mha.w_q(x), mha.w_k(x), mha.w_v(x))
    assert_close(mha(x, x, x), mha.w_o(attended), "h=1 must reduce to plain attention")


def test_zeroing_a_head_in_the_output_projection_removes_exactly_its_contribution() -> None:
    """Head attribution: each head's effect on the output is separable and exact.

    ``MultiHead = Concat(head_1..head_h) W^O``, so head i enters only through the
    columns of ``W^O`` that multiply its slice of the concatenation. Zeroing those
    columns must therefore change the output by exactly
    ``head_i @ W^O[:, slice].T`` -- no more, no less.

    Why it matters: establishes that the heads really are independent subspaces
    rather than accidentally entangled by the reshape, and that the concatenation
    order matches ``W^O``'s column order. A transposed or rolled concatenation
    passes every shape and sum check but fails this one. It is also the mechanism
    the M8 head-ablation experiments will rely on.
    """
    mha = MultiHeadAttention(d_model=16, n_heads=4, dropout=0.0).eval()
    x = torch.randn(2, 5, 16)
    head_index, d_v = 2, mha.d_v
    columns = slice(head_index * d_v, (head_index + 1) * d_v)

    full_output = mha(x, x, x)
    _, heads = manual_multihead(mha, x, x, x)

    # nn.Linear computes x @ W.T, so head i's slice of the input corresponds to
    # COLUMNS of weight, not rows.
    expected_delta = heads[head_index] @ mha.w_o.weight[:, columns].t()

    with torch.no_grad():
        mha.w_o.weight[:, columns] = 0.0
    ablated_output = mha(x, x, x)

    assert_close(
        full_output - ablated_output,
        expected_delta,
        "removing a head must change the output by exactly that head's contribution",
    )


def test_multihead_parameter_count_matches_the_algebra() -> None:
    """Parameter count must be exactly ``4 * (d_model^2 + d_model)`` with bias.

    Four projections (W^Q, W^K, W^V, W^O), each ``d_model x d_model`` because
    ``h * d_k = d_model``. This exact count is what makes multi-head attention free
    relative to single-head attention at full width -- the paper's claim in
    sec. 3.2.2. Integer comparison, so no tolerance applies.
    """
    d_model = 64
    with_bias = MultiHeadAttention(d_model, n_heads=8, bias=True)
    without_bias = MultiHeadAttention(d_model, n_heads=8, bias=False)

    assert sum(p.numel() for p in with_bias.parameters()) == 4 * (d_model**2 + d_model)
    assert sum(p.numel() for p in without_bias.parameters()) == 4 * d_model**2


def test_head_count_does_not_change_parameter_count() -> None:
    """h = 1, 2, 4, 8, 16 must all have identical parameter counts.

    Why it matters: the paper's justification for multi-head attention is that it
    costs nothing -- the heads partition ``d_model`` rather than extending it. This
    makes that claim mechanically checkable, and it is the control condition for the
    M8 head-count ablation: any BLEU difference between head counts cannot be
    attributed to capacity.
    """
    d_model = 64
    counts = {
        h: sum(p.numel() for p in MultiHeadAttention(d_model, h).parameters())
        for h in (1, 2, 4, 8, 16)
    }
    assert len(set(counts.values())) == 1, f"parameter count varied with h: {counts}"


def test_multihead_shapes_for_self_and_cross_attention() -> None:
    """Output length must follow the query, not the key.

    Why it matters: in encoder-decoder attention the decoder provides L_q queries
    and the encoder memory provides L_k keys. Returning an L_k-length output would
    be a shape error that only surfaces when source and target lengths differ --
    i.e. not in a square toy test.
    """
    mha = MultiHeadAttention(d_model=16, n_heads=4, dropout=0.0).eval()
    decoder_states = torch.randn(2, 5, 16)
    memory = torch.randn(2, 9, 16)

    self_out = mha(decoder_states, decoder_states, decoder_states)
    assert self_out.shape == (2, 5, 16)

    cross_out, weights = mha(decoder_states, memory, memory, return_weights=True)
    assert cross_out.shape == (2, 5, 16)
    assert weights.shape == (2, 4, 5, 9), "weights are (B, h, L_q, L_k)"


def test_multihead_causal_prefix_consistency() -> None:
    """Outputs for positions ``0..t`` must not depend on the sequence beyond ``t``.

    Computed two ways: once over the full sequence with a causal mask, once over the
    truncated prefix. Causality demands they agree on the overlap.

    Why it matters: this is the module-level form of the single most important
    correctness property of an autoregressive decoder, and it generalises in M3 to
    the full model. It is also precisely the invariant that makes the KV-cache
    incremental decoding of M7 valid -- without it, caching would change results.
    """
    mha = MultiHeadAttention(d_model=16, n_heads=4, dropout=0.0).eval()
    batch, length, prefix = 2, 7, 4
    x = torch.randn(batch, length, 16)

    full = mha(x, x, x, mask=causal_mask(length))
    truncated = mha(x[:, :prefix], x[:, :prefix], x[:, :prefix], mask=causal_mask(prefix))

    assert_close(
        full[:, :prefix], truncated, "causal prefix outputs must be context-independent"
    )


def test_multihead_weights_are_a_distribution_per_head() -> None:
    """Every head's weight rows must independently sum to 1."""
    mha = MultiHeadAttention(d_model=16, n_heads=4, dropout=0.0).eval()
    x = torch.randn(2, 5, 16)
    _, weights = mha(x, x, x, return_weights=True)

    row_sums = weights.sum(dim=-1)
    assert_close(row_sums, torch.ones_like(row_sums), "each head must be normalised")


def test_indivisible_d_model_is_rejected() -> None:
    """``d_model=10, n_heads=3`` must raise with an explanatory message."""
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadAttention(d_model=10, n_heads=3)


@pytest.mark.parametrize("bad_shape", [(5, 16), (2, 3, 5, 16)])
def test_multihead_rejects_wrong_input_rank(bad_shape: tuple[int, ...]) -> None:
    """Inputs must be ``(B, L, d_model)``; 2D or 4D inputs are a caller error."""
    mha = MultiHeadAttention(d_model=16, n_heads=4)
    x = torch.randn(*bad_shape)
    with pytest.raises(ValueError, match=r"\(B, L, d_model\)"):
        mha(x, x, x)


def test_multihead_rejects_wrong_width() -> None:
    mha = MultiHeadAttention(d_model=16, n_heads=4)
    with pytest.raises(ValueError, match="d_model"):
        mha(torch.randn(2, 5, 8), torch.randn(2, 5, 8), torch.randn(2, 5, 8))


def test_dropout_is_active_in_train_mode_and_inert_in_eval() -> None:
    """Dropout must follow module mode.

    Why it matters: attention-weight dropout is part of the paper's regularisation
    (sec. 5.4). If it stayed active at inference, decoding would be stochastic and
    BLEU unreproducible; if it were inert during training, the model would be
    under-regularised. Both failures are silent.
    """
    mha = MultiHeadAttention(d_model=16, n_heads=4, dropout=0.5)
    x = torch.randn(2, 5, 16)

    mha.eval()
    assert_close(mha(x, x, x), mha(x, x, x), "eval mode must be deterministic")

    mha.train()
    assert not torch.allclose(mha(x, x, x), mha(x, x, x)), (
        "train mode must apply dropout to the attention weights"
    )


def test_gradients_reach_every_projection() -> None:
    """All four projections must receive gradient from a scalar loss.

    Why it matters: a dead parameter -- one left out of the forward graph, or
    detached -- never trains, and the only symptom is a slightly worse model.
    ``W^O`` in particular is easy to apply in a way that drops it from the graph.
    """
    mha = MultiHeadAttention(d_model=16, n_heads=4, dropout=0.0)
    x = torch.randn(2, 5, 16)
    mha(x, x, x).sum().backward()

    for name, param in mha.named_parameters():
        assert param.grad is not None, f"{name} received no gradient"
        assert bool(torch.isfinite(param.grad).all()), f"{name} has non-finite gradient"
        if "weight" in name:
            assert param.grad.abs().sum() > 0, f"{name} gradient is identically zero"


def test_mask_with_nonsingleton_extra_dims_is_rejected() -> None:
    """A mask that cannot broadcast must fail loudly rather than be reshaped.

    Why it matters: leading singleton dims are squeezed as a convenience, but a
    genuinely over-ranked mask (e.g. a per-head mask handed to unbatched logits)
    indicates a caller error. Silently squeezing a non-singleton dim would drop
    real masking information.
    """
    query = torch.randn(4, 8)
    bad_mask = torch.ones(2, 3, 4, 4, dtype=torch.bool)
    with pytest.raises(ValueError, match="non-singleton"):
        scaled_dot_product_attention(query, query, query, bad_mask)


def test_extra_repr_reports_head_dimensions() -> None:
    """``repr`` must expose d_model, h and d_k.

    Why it matters: this is the line a reader checks when debugging a shape error
    in a stacked model, and ``d_k`` is derived rather than configured.
    """
    text = repr(MultiHeadAttention(d_model=32, n_heads=4))
    for fragment in ("d_model=32", "n_heads=4", "d_k=8", "d_v=8"):
        assert fragment in text, f"{fragment!r} missing from repr: {text}"


@pytest.mark.parametrize("mask_shape", [(5, 5), (2, 5, 5)])
def test_low_rank_mask_broadcasts_over_batch_and_heads(mask_shape: tuple[int, ...]) -> None:
    """A ``(L_q, L_k)`` or ``(B, L_q, L_k)`` mask must lift to 4D multi-head logits.

    Why it matters: a bare causal mask is naturally 2D and a per-example mask 3D,
    while multi-head logits are ``(B, h, L_q, L_k)``. Requiring callers to unsqueeze
    by hand is how off-by-one axis errors get introduced, so the padding happens in
    one tested place. Correctness is checked by comparing against the same mask
    expanded explicitly to full rank -- if the new axes were inserted in the wrong
    position, the two would disagree.
    """
    batch, heads, length, dim = 2, 4, 5, 8
    q = torch.randn(batch, heads, length, dim)
    k = torch.randn(batch, heads, length, dim)
    v = torch.randn(batch, heads, length, dim)

    low_rank = torch.tril(torch.ones(*mask_shape, dtype=torch.bool))
    full_rank = low_rank.reshape(
        (batch, 1, length, length) if len(mask_shape) == 3 else (1, 1, length, length)
    ).expand(batch, heads, length, length)

    broadcast_out, _ = scaled_dot_product_attention(q, k, v, low_rank)
    explicit_out, _ = scaled_dot_product_attention(q, k, v, full_rank)

    assert_close(
        broadcast_out, explicit_out, "low-rank mask must broadcast like the explicit one"
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_attention_is_numerically_safe_in_half_precision(dtype: torch.dtype) -> None:
    """Masking and normalisation must survive fp16/bf16 inputs.

    Why it matters: deviation D3 runs training under AMP, where attention logits are
    the most overflow-prone tensor in the model. Two mechanisms are under test here,
    and both are the kind that fail silently:

    1. The fill value is derived from the *input* dtype. ``finfo(float16).min`` is
       -65504; the commonly used hard-coded ``-1e9`` is not representable in fp16 and
       becomes ``-inf``, which then produces NaN for any fully-masked row.
    2. The softmax is computed in fp32 and cast back, so the exponentials do not
       lose mantissa at half precision.

    Together these must still give exactly-zero masked weights, rows summing to 1,
    and finite output. Runs on CPU, so the AMP safety path is verified without a GPU.
    """
    tokens = torch.tensor([[7, 8, 0, 0]])
    mask = padding_mask(tokens, pad_id=0)

    q = torch.randn(1, 2, 4, 8, dtype=dtype)
    k = torch.randn(1, 2, 4, 8, dtype=dtype)
    v = torch.randn(1, 2, 4, 8, dtype=dtype)

    output, weights = scaled_dot_product_attention(q, k, v, mask)

    assert output.dtype == dtype, "output dtype must match the input dtype"
    assert bool(torch.isfinite(output).all()), f"non-finite output in {dtype}"
    assert_structurally_zero(
        weights[..., 2:], f"pad keys must get exactly zero weight in {dtype}"
    )

    row_sums = weights.sum(dim=-1)
    assert_close(row_sums, torch.ones_like(row_sums), f"rows must sum to 1 in {dtype}")


def test_half_precision_fill_value_is_representable() -> None:
    """The fp16 fill value must be finite in fp16, unlike a hard-coded -1e9.

    Why it matters: ``torch.tensor(-1e9, dtype=torch.float16)`` overflows to ``-inf``.
    Deriving the fill from ``finfo(dtype).min`` is what keeps the fully-masked-row
    guarantee intact under AMP rather than only in fp32.
    """
    fill = masked_fill_value(torch.float16)
    assert torch.isfinite(torch.tensor(fill, dtype=torch.float16)), (
        f"fp16 fill value {fill} is not representable in fp16"
    )
    assert not torch.isfinite(torch.tensor(-1e9, dtype=torch.float16)), (
        "sanity check: -1e9 should overflow in fp16, which is why it is not used"
    )
