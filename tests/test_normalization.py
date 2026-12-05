"""Property tests for the hand-written LayerNorm and the residual sublayer.

The organising question for this file: would each test fail on a plausibly wrong
implementation? The reference here is ``nn.LayerNorm``, which the project refuses to
use in source but is happy to measure itself against. Beyond that reference there are
the two invariances (shift, positive scale), the biased-variance detail, and the
post-/pre-norm wiring, each of which a shape test cannot see.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from transformer.modules.normalization import LayerNorm, SublayerConnection

from .conftest import assert_close

# --- Against the reference implementation -----------------------------------


@pytest.mark.parametrize("shape", [(16,), (4, 16), (2, 5, 16), (2, 3, 5, 16)])
def test_layernorm_matches_torch_forward(shape: tuple[int, ...]) -> None:
    """Forward pass equals ``nn.LayerNorm`` for any number of leading dims.

    Why it matters: this is the headline claim -- the hand-written version is the
    same function, not merely a function of the same shape. Parametrised over
    leading-dimension counts because normalising over the wrong axis still produces
    the right shape when the tensor happens to be square-ish.
    """
    d_model = shape[-1]
    x = torch.randn(*shape, dtype=torch.float64)

    ours = LayerNorm(d_model).double()
    reference = nn.LayerNorm(d_model).double()

    assert_close(ours(x), reference(x), "hand-written LayerNorm disagrees with nn.LayerNorm")


def test_layernorm_matches_torch_backward() -> None:
    """Gradients w.r.t. input, gamma and beta all equal ``nn.LayerNorm``.

    Why it matters: a forward-only match is not enough. The normalisation's backward
    pass is where the subtlety lives, because mu and var both depend on every
    component of x, so dy_i/dx_j is dense -- not the diagonal Jacobian a careless
    derivation assumes.
    """
    d_model = 16
    x = torch.randn(3, 7, d_model, dtype=torch.float64)

    x_ours = x.clone().requires_grad_(True)
    x_ref = x.clone().requires_grad_(True)

    ours = LayerNorm(d_model).double()
    reference = nn.LayerNorm(d_model).double()
    # Non-trivial affine parameters: gamma = 1, beta = 0 would hide errors in their
    # own gradients and in how they scale the input gradient.
    with torch.no_grad():
        gamma = torch.randn(d_model, dtype=torch.float64)
        beta = torch.randn(d_model, dtype=torch.float64)
        ours.gamma.copy_(gamma)
        ours.beta.copy_(beta)
        reference.weight.copy_(gamma)
        reference.bias.copy_(beta)

    # A random output weighting, so the backward pass is not the degenerate
    # all-ones cotangent that sum() would give.
    cotangent = torch.randn(3, 7, d_model, dtype=torch.float64)
    (ours(x_ours) * cotangent).sum().backward()
    (reference(x_ref) * cotangent).sum().backward()

    assert_close(x_ours.grad, x_ref.grad, "input gradient disagrees with nn.LayerNorm")
    assert_close(ours.gamma.grad, reference.weight.grad, "gamma gradient disagrees")
    assert_close(ours.beta.grad, reference.bias.grad, "beta gradient disagrees")


def test_layernorm_passes_gradcheck() -> None:
    """Analytic gradient matches a finite-difference estimate.

    Why it matters: ``gradcheck`` is independent of ``nn.LayerNorm`` entirely. If
    both implementations shared a conceptual error, the comparison above would agree
    and still be wrong; numerical differentiation cannot collude.
    """
    d_model = 8
    layer = LayerNorm(d_model).double()
    x = torch.randn(2, 4, d_model, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(layer, (x,), eps=1e-6, atol=1e-8)


def test_layernorm_uses_biased_variance() -> None:
    """The variance divides by d, not d-1.

    Why it matters: ``torch.var`` defaults to the unbiased estimator. Using it would
    scale every output by sqrt((d-1)/d) -- at d_model=8 a 6.5% error, at 512 a 0.1%
    error, invisible to a loose tolerance and wrong at every width. This test
    constructs the unbiased result explicitly and asserts the implementation does
    NOT produce it.
    """
    d_model = 8
    x = torch.randn(4, d_model, dtype=torch.float64)
    layer = LayerNorm(d_model, elementwise_affine=False).double()

    mean = x.mean(dim=-1, keepdim=True)
    biased = (x - mean) / torch.sqrt(x.var(dim=-1, keepdim=True, correction=0) + layer.eps)
    unbiased = (x - mean) / torch.sqrt(x.var(dim=-1, keepdim=True, correction=1) + layer.eps)

    assert_close(layer(x), biased, "LayerNorm should use the biased (population) variance")
    assert not torch.allclose(biased, unbiased, rtol=1e-3, atol=1e-3), (
        "the two estimators are indistinguishable at this width, so this test proves "
        "nothing -- lower d_model"
    )


# --- The statistics are per position, over features -------------------------


def test_layernorm_output_is_standardised_per_position() -> None:
    """With gamma=1, beta=0 every feature vector has mean 0 and variance 1.

    Why it matters: this is the definition, checked directly rather than through a
    reference. Asserted per (batch, position) pair, which is what catches a
    normalisation taken over the batch axis: that also yields zero mean, but pooled
    across examples rather than within each one.

    eps is set far below the input variance. At the default eps=1e-5 the output
    variance is var/(var + eps), which for the smallest scale used here (var ~ 0.01)
    falls 0.1% short of 1 -- the claim is "unit variance as eps -> 0", and asserting
    it at the default eps would be asserting something false.
    """
    d_model = 32
    layer = LayerNorm(d_model, eps=1e-12, elementwise_affine=False).double()
    # Deliberately heterogeneous scales and offsets per position, so a batch-pooled
    # reduction cannot accidentally satisfy the per-position claim.
    x = torch.randn(5, 7, d_model, dtype=torch.float64)
    x = x * torch.linspace(0.1, 10.0, 7, dtype=torch.float64)[None, :, None]
    x = x + torch.linspace(-5.0, 5.0, 5, dtype=torch.float64)[:, None, None]

    y = layer(x)

    assert_close(y.mean(dim=-1), torch.zeros(5, 7, dtype=torch.float64), "per-position mean")
    assert_close(
        y.var(dim=-1, correction=0),
        torch.ones(5, 7, dtype=torch.float64),
        "per-position variance",
        atol=1e-9,
    )


def test_layernorm_positions_are_independent() -> None:
    """Perturbing one position leaves every other position bitwise unchanged.

    Why it matters: the sharpest statement that nothing is pooled across the batch
    or sequence axes. Bitwise, because the other rows are not merely close -- their
    computation does not involve the perturbed row at all.
    """
    d_model = 16
    layer = LayerNorm(d_model, elementwise_affine=False).double()
    x = torch.randn(3, 4, d_model, dtype=torch.float64)

    before = layer(x)
    x_perturbed = x.clone()
    x_perturbed[1, 2] += 100.0
    after = layer(x_perturbed)

    mask = torch.ones(3, 4, dtype=torch.bool)
    mask[1, 2] = False
    assert torch.equal(before[mask], after[mask]), (
        "changing one position altered another: statistics are being pooled across "
        "the batch or sequence axis"
    )


# --- The invariances --------------------------------------------------------


@pytest.mark.parametrize("shift", [-100.0, -1.0, 0.5, 42.0])
def test_layernorm_is_shift_invariant(shift: float) -> None:
    """``LN(x + c) == LN(x)`` exactly, for any scalar c.

    Why it matters: subtracting the mean is what buys this, and it holds for every
    eps because eps only touches the variance, which a shift does not change.
    """
    d_model = 16
    layer = LayerNorm(d_model, elementwise_affine=False).double()
    x = torch.randn(4, d_model, dtype=torch.float64)

    assert_close(layer(x + shift), layer(x), f"not invariant to a shift of {shift}")


@pytest.mark.parametrize("scale", [0.01, 0.5, 2.0, 1000.0])
def test_layernorm_is_invariant_to_positive_scaling(scale: float) -> None:
    """``LN(a*x) == LN(x)`` for a > 0.

    Why it matters: the division by the standard deviation buys this. The identity is
    exact only at eps = 0, since eps does not scale with a -- so eps is set far below
    the variance of the input and the comparison carries a stated tolerance. That is
    the honest form of the claim; asserting exact equality at the default eps would
    be asserting something false.
    """
    d_model = 16
    layer = LayerNorm(d_model, eps=1e-12, elementwise_affine=False).double()
    x = torch.randn(4, d_model, dtype=torch.float64)

    assert_close(
        layer(x * scale),
        layer(x),
        f"not invariant to positive scaling by {scale}",
        rtol=1e-8,
        atol=1e-8,
    )


def test_layernorm_negative_scale_flips_sign() -> None:
    """``LN(-x) == -LN(x)``: the invariance is to positive scaling only.

    Why it matters: records the asymmetry rather than leaving it implicit. sqrt(a^2 x)
    returns |a|, so a negative factor survives as a sign flip on the normalised
    vector. A test asserting invariance for all nonzero a would be wrong.
    """
    d_model = 16
    layer = LayerNorm(d_model, eps=1e-12, elementwise_affine=False).double()
    x = torch.randn(4, d_model, dtype=torch.float64)

    assert_close(layer(-x), -layer(x), "LN(-x) should equal -LN(x)", rtol=1e-8, atol=1e-8)


def test_layernorm_handles_constant_input_without_nan() -> None:
    """A constant feature vector has zero variance and must not produce NaN.

    Why it matters: this is the entire reason eps exists. A zero-variance row divides
    by sqrt(0), and eps is what keeps that finite. The result is the zero vector,
    which is the right answer: a constant vector carries no directional information.
    """
    d_model = 16
    layer = LayerNorm(d_model, elementwise_affine=False)
    x = torch.full((3, d_model), 7.0)

    y = layer(x)

    assert torch.isfinite(y).all(), "constant input produced NaN or inf: eps is not protecting"
    assert_close(y, torch.zeros_like(y), "constant input should normalise to zero")


# --- Affine parameters ------------------------------------------------------


def test_layernorm_affine_parameters_are_applied_elementwise() -> None:
    """``y == gamma * x_hat + beta`` with gamma and beta broadcast over features.

    Why it matters: a transposed or mis-broadcast gamma would still produce the right
    shape at the common case of a square-ish tensor. Random per-feature values make
    any axis confusion visible.
    """
    d_model = 16
    affine = LayerNorm(d_model).double()
    plain = LayerNorm(d_model, elementwise_affine=False).double()
    with torch.no_grad():
        affine.gamma.copy_(torch.randn(d_model, dtype=torch.float64))
        affine.beta.copy_(torch.randn(d_model, dtype=torch.float64))

    x = torch.randn(2, 5, d_model, dtype=torch.float64)

    expected = affine.gamma * plain(x) + affine.beta
    assert_close(affine(x), expected, "affine parameters are not applied elementwise")


def test_affine_free_layernorm_has_no_parameters() -> None:
    """``elementwise_affine=False`` contributes nothing to ``.parameters()``.

    Why it matters: the M3 parameter-count check against the paper's 65M sums over
    ``.parameters()``. A LayerNorm that registers unused tensors would inflate it.
    """
    assert list(LayerNorm(16, elementwise_affine=False).parameters()) == []
    assert len(list(LayerNorm(16).parameters())) == 2


def test_layernorm_parameter_count_is_two_d_model() -> None:
    """An affine LayerNorm holds exactly ``2 * d_model`` parameters."""
    d_model = 64
    total = sum(p.numel() for p in LayerNorm(d_model).parameters())
    assert total == 2 * d_model, f"expected {2 * d_model} parameters, got {total}"


# --- Validation -------------------------------------------------------------


def test_layernorm_rejects_wrong_feature_width() -> None:
    layer = LayerNorm(16)
    with pytest.raises(ValueError, match="expected last dimension 16"):
        layer(torch.randn(2, 5, 8))


@pytest.mark.parametrize("d_model", [0, -1])
def test_layernorm_rejects_nonpositive_width(d_model: int) -> None:
    with pytest.raises(ValueError, match="d_model must be positive"):
        LayerNorm(d_model)


def test_layernorm_rejects_negative_eps() -> None:
    with pytest.raises(ValueError, match="eps must be non-negative"):
        LayerNorm(16, eps=-1e-5)


# --- The residual sublayer: post-norm vs pre-norm ---------------------------


def test_prenorm_with_zero_sublayer_is_exact_identity() -> None:
    """Pre-norm returns its input bit-for-bit when the branch contributes zero.

    Why it matters: the crispest possible statement of what pre-norm is. The identity
    path is unnormalised, so a zero branch leaves x untouched -- exactly, not
    approximately. Post-norm cannot satisfy this (see the test below), so the pair
    distinguishes the two wirings in a way no shape or magnitude check could.
    """
    d_model = 16
    connection = SublayerConnection(d_model, dropout=0.0, norm_position="pre").double()
    x = torch.randn(2, 5, d_model, dtype=torch.float64)

    y = connection(x, lambda t: torch.zeros_like(t))

    assert torch.equal(y, x), "pre-norm with a zero sublayer must be the exact identity"


def test_postnorm_with_zero_sublayer_is_layernorm() -> None:
    """Post-norm returns ``LayerNorm(x)`` when the branch contributes zero.

    Why it matters: the other half of the pair. Post-norm normalises the residual
    sum, so even a zero branch changes x. Also confirms the connection's own
    LayerNorm is the thing being applied, not some other normalisation.
    """
    d_model = 16
    connection = SublayerConnection(d_model, dropout=0.0, norm_position="post").double()
    x = torch.randn(2, 5, d_model, dtype=torch.float64)

    y = connection(x, lambda t: torch.zeros_like(t))

    assert_close(y, connection.norm(x), "post-norm with a zero sublayer should be LayerNorm(x)")
    assert not torch.allclose(y, x, rtol=1e-3, atol=1e-3), (
        "post-norm returned its input unchanged, which means the norm is not being applied"
    )


def test_postnorm_matches_the_published_formula() -> None:
    """``y == LayerNorm(x + sublayer(x))``, spelled out.

    Why it matters: pins the operation order against the paper's sec. 3.1. Uses a
    non-trivial sublayer so that a wrapper which dropped the residual add, or applied
    the norm to the branch instead of the sum, would disagree.
    """
    d_model = 16
    connection = SublayerConnection(d_model, dropout=0.0, norm_position="post").double()
    x = torch.randn(2, 5, d_model, dtype=torch.float64)

    def sublayer(t: torch.Tensor) -> torch.Tensor:
        return t * 2.0 + 1.0

    assert_close(
        connection(x, sublayer),
        connection.norm(x + sublayer(x)),
        "post-norm does not match LayerNorm(x + Sublayer(x))",
    )


def test_prenorm_matches_the_published_alternative() -> None:
    """``y == x + sublayer(LayerNorm(x))``, spelled out."""
    d_model = 16
    connection = SublayerConnection(d_model, dropout=0.0, norm_position="pre").double()
    x = torch.randn(2, 5, d_model, dtype=torch.float64)

    def sublayer(t: torch.Tensor) -> torch.Tensor:
        return t * 2.0 + 1.0

    assert_close(
        connection(x, sublayer),
        x + sublayer(connection.norm(x)),
        "pre-norm does not match x + Sublayer(LayerNorm(x))",
    )


def test_the_two_norm_positions_are_not_the_same_function() -> None:
    """Post-norm and pre-norm disagree on a non-trivial sublayer.

    Why it matters: guards against a refactor that silently makes ``norm_position``
    a no-op. Both branches would keep working, every other test would pass, and
    deviation D6 would quietly stop being a deviation.
    """
    d_model = 16
    x = torch.randn(2, 5, d_model, dtype=torch.float64)

    def sublayer(t: torch.Tensor) -> torch.Tensor:
        return t * 2.0 + 1.0

    post = SublayerConnection(d_model, 0.0, "post").double()
    pre = SublayerConnection(d_model, 0.0, "pre").double()
    with torch.no_grad():  # identical parameters, so only the wiring differs
        pre.norm.gamma.copy_(post.norm.gamma)
        pre.norm.beta.copy_(post.norm.beta)

    assert not torch.allclose(post(x, sublayer), pre(x, sublayer), rtol=1e-3, atol=1e-3), (
        "norm_position has no effect: the two wirings have collapsed into one"
    )


def test_sublayer_gradient_reaches_the_input_through_both_paths() -> None:
    """Both the residual path and the branch carry gradient.

    Why it matters: the residual connection exists so gradients can skip the
    sublayer. With a zero-gradient branch (a detached sublayer) the input must still
    receive gradient through the identity path -- that is the whole point of the
    skip, and a wrapper that returned only the branch output would fail here while
    passing every forward-pass test.
    """
    d_model = 16
    connection = SublayerConnection(d_model, 0.0, "pre").double()
    x = torch.randn(2, 5, d_model, dtype=torch.float64, requires_grad=True)

    connection(x, lambda t: t.detach() * 0.0).sum().backward()

    assert x.grad is not None, "no gradient reached the input"
    assert x.grad.abs().sum() > 0, "the residual path carried no gradient"


@pytest.mark.parametrize("gradcheck_position", ["post", "pre"])
def test_sublayer_passes_gradcheck(gradcheck_position: str) -> None:
    """Finite-difference check on the whole wrapper, both wirings.

    Tolerances are gradcheck's own, not the project's fp64 comparison tolerances: a
    central-difference estimate with a step of 1e-6 carries truncation error around
    1e-10 relative, so demanding RTOL_FP64 (1e-10) of it would fail on correct code.
    """
    d_model = 8
    connection = SublayerConnection(d_model, 0.0, gradcheck_position).double()
    x = torch.randn(2, 3, d_model, dtype=torch.float64, requires_grad=True)

    def wrapped(inp: torch.Tensor) -> torch.Tensor:
        return connection(inp, lambda t: t * 3.0 - 0.5)

    assert torch.autograd.gradcheck(wrapped, (x,), eps=1e-6, atol=1e-8)


def test_sublayer_rejects_unknown_norm_position() -> None:
    with pytest.raises(ValueError, match="norm_position must be"):
        SublayerConnection(16, 0.0, "middle")


def test_sublayer_rejects_a_non_callable_sublayer() -> None:
    connection = SublayerConnection(16, 0.0, "post")
    with pytest.raises(TypeError, match="must be callable"):
        connection(torch.randn(2, 3, 16), torch.randn(2, 3, 16))
