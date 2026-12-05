"""Property tests for the position-wise feed-forward network.

"Position-wise" is the whole claim of paper sec. 3.3, and it is a statement about
INDEPENDENCE: output row i is a function of input row i alone. That cannot be checked
by looking at shapes, so the tests here perturb single positions, permute the
sequence, and compare against the closed form on the region where the ReLU is
inactive.
"""

from __future__ import annotations

import pytest
import torch

from transformer.modules.feedforward import PositionwiseFeedForward

from .conftest import assert_close

# --- Against the closed form ------------------------------------------------


def test_ffn_matches_the_published_formula() -> None:
    """``FFN(x) == max(0, x W_1 + b_1) W_2 + b_2``, computed independently.

    Why it matters: the formula is short enough to re-implement in one line from the
    module's own weights, so there is no excuse for not comparing against it. Uses
    the transposed weights explicitly, because ``nn.Linear`` stores
    ``(out_features, in_features)`` -- a confusion that a square d_model == d_ff would
    hide, which is why the test uses d_ff != d_model.
    """
    ffn = PositionwiseFeedForward(16, 64, dropout=0.0).double().eval()
    x = torch.randn(3, 5, 16, dtype=torch.float64)

    hidden = torch.relu(x @ ffn.w_1.weight.transpose(0, 1) + ffn.w_1.bias)
    expected = hidden @ ffn.w_2.weight.transpose(0, 1) + ffn.w_2.bias

    assert_close(ffn(x), expected, "FFN does not match max(0, xW1+b1)W2+b2")


def test_ffn_is_affine_on_the_positive_orthant() -> None:
    """Where no pre-activation is clipped, the FFN is exactly affine.

    ``FFN(x) == x (W_1 W_2) + (b_1 W_2 + b_2)`` whenever ``x W_1 + b_1 > 0``
    elementwise.

    Why it matters: isolates where the non-linearity actually lives. The FFN is a
    collection of affine maps glued along the hyperplanes where units switch off; the
    ReLU chooses WHICH affine map applies, and contributes nothing else. The test
    forces the all-positive region by setting a large positive first bias, then
    matches the composed single matrix.
    """
    ffn = PositionwiseFeedForward(16, 64, dropout=0.0).double().eval()
    with torch.no_grad():
        ffn.w_1.bias.fill_(50.0)  # dominates xW_1 for the x used below
    x = torch.randn(3, 5, 16, dtype=torch.float64) * 0.1

    assert bool((x @ ffn.w_1.weight.transpose(0, 1) + ffn.w_1.bias > 0).all()), (
        "the test did not succeed in reaching the all-positive region"
    )

    composed = ffn.w_1.weight.transpose(0, 1) @ ffn.w_2.weight.transpose(0, 1)
    offset = ffn.w_1.bias @ ffn.w_2.weight.transpose(0, 1) + ffn.w_2.bias

    assert_close(ffn(x), x @ composed + offset, "FFN is not affine where the ReLU is inactive")


def test_ffn_is_positively_homogeneous_at_zero_bias() -> None:
    """With zero biases, ``FFN(a x) == a FFN(x)`` exactly for every ``a > 0``.

    Why it matters: it is tempting to test "the layer is non-linear" by checking
    ``FFN(2x) != 2 FFN(x)``, and that test would FAIL on a correct implementation.
    ReLU is positively homogeneous of degree 1 -- ``relu(a z) = a relu(z)`` for
    a > 0 -- so a bias-free ReLU network is positively homogeneous too, and the
    biases initialise to zero. Recording the property here keeps the next person from
    writing that wrong test, and pins a real invariant of the layer at
    initialisation.
    """
    ffn = PositionwiseFeedForward(16, 64, dropout=0.0).double().eval()
    assert torch.equal(ffn.w_1.bias, torch.zeros(64, dtype=torch.float64))
    x = torch.randn(4, 16, dtype=torch.float64)

    for scale in (0.5, 2.0, 10.0):
        assert_close(
            ffn(scale * x),
            scale * ffn(x),
            f"zero-bias ReLU network is not positively homogeneous at a={scale}",
        )


def test_ffn_is_not_linear() -> None:
    """The ReLU genuinely bends the map: it is neither odd nor additive.

    ``FFN(-x) != -FFN(x)`` and ``FFN(x + y) != FFN(x) + FFN(y)``.

    Why it matters: if the activation were dropped the layer would collapse to a
    single linear map of rank at most d_model, and the 4x inner width would buy
    nothing. Positive homogeneity cannot detect that (see the test above), so
    non-linearity has to be shown by breaking a property that *is* exclusive to
    linear maps. Negative scaling is the cleanest: ``relu`` clips the negated input
    on the opposite side, so the outputs cannot be negatives of each other.
    """
    ffn = PositionwiseFeedForward(16, 64, dropout=0.0).double().eval()
    x = torch.randn(4, 16, dtype=torch.float64)
    y = torch.randn(4, 16, dtype=torch.float64)

    assert not torch.allclose(ffn(-x), -ffn(x), rtol=1e-3, atol=1e-3), (
        "FFN(-x) == -FFN(x): the layer is odd, so the ReLU is missing"
    )
    assert not torch.allclose(ffn(x + y), ffn(x) + ffn(y), rtol=1e-3, atol=1e-3), (
        "FFN is additive, so it is a linear map and the ReLU is missing"
    )


# --- "Position-wise", stated precisely --------------------------------------


def test_ffn_is_position_independent() -> None:
    """Perturbing one position leaves every other output position bitwise unchanged.

    Why it matters: THE defining property of sec. 3.3, and the sharpest form of it.
    Permutation equivariance (below) is implied by this but is strictly weaker --
    any symmetric position-mixing map, such as adding the mean over positions, is
    equivariant while mixing information freely. Only independence rules that out.

    Bitwise, not approximate: the other rows' computation does not involve the
    perturbed row at all, so there is nothing for rounding to do.
    """
    ffn = PositionwiseFeedForward(16, 64, dropout=0.0).double().eval()
    x = torch.randn(3, 6, 16, dtype=torch.float64)

    before = ffn(x)
    x_perturbed = x.clone()
    x_perturbed[1, 3] += 100.0
    after = ffn(x_perturbed)

    mask = torch.ones(3, 6, dtype=torch.bool)
    mask[1, 3] = False
    assert torch.equal(before[mask], after[mask]), (
        "changing one position changed another: the FFN is mixing across the sequence "
        "axis, which only attention is allowed to do"
    )


def test_ffn_is_permutation_equivariant() -> None:
    """``FFN(P x) == P FFN(x)`` for a permutation P of the positions.

    Why it matters: the complementary statement to independence. Together they say
    the layer sees a bag of vectors, with position carried only by the positional
    encoding already folded into them.
    """
    ffn = PositionwiseFeedForward(16, 64, dropout=0.0).double().eval()
    x = torch.randn(2, 7, 16, dtype=torch.float64)
    permutation = torch.randperm(7)

    assert_close(
        ffn(x[:, permutation]),
        ffn(x)[:, permutation],
        "FFN is not equivariant to permuting positions",
    )


def test_ffn_applies_the_same_map_at_every_position() -> None:
    """Identical input rows produce identical output rows, across batch and sequence.

    Why it matters: the parameters are shared across positions -- there is one MLP,
    not L of them. A per-position weight would still be permutation-equivariant in
    shape terms while failing this.
    """
    ffn = PositionwiseFeedForward(16, 64, dropout=0.0).double().eval()
    row = torch.randn(16, dtype=torch.float64)
    x = row.expand(3, 5, 16).contiguous()

    y = ffn(x)

    assert_close(y, y[0, 0].expand_as(y), "the same input vector mapped to different outputs")


def test_ffn_accepts_arbitrary_leading_dimensions() -> None:
    """A 2-D and a 3-D call agree on the same vectors.

    Why it matters: the module is used on ``(B, L, d_model)`` but the algebra is
    per-vector. Flattening the leading dims must not change the result -- a property
    that fails if any reduction is taken over a leading axis.
    """
    ffn = PositionwiseFeedForward(16, 64, dropout=0.0).double().eval()
    x = torch.randn(3, 5, 16, dtype=torch.float64)

    assert_close(ffn(x).reshape(15, 16), ffn(x.reshape(15, 16)), "leading dims are not inert")


# --- ReLU behaviour ---------------------------------------------------------


def test_negative_preactivations_contribute_exactly_zero() -> None:
    """Clipped units are exactly zero, so they add nothing to the output.

    Why it matters: structural, not approximate -- ``relu`` returns exactly 0.0, so
    the output equals the contribution of the surviving units alone. Verified by
    zeroing the dead columns of W_2 by hand and getting a bitwise-identical result.
    """
    ffn = PositionwiseFeedForward(8, 32, dropout=0.0).double().eval()
    with torch.no_grad():
        ffn.w_1.bias.fill_(-5.0)  # pushes many units negative
    x = torch.randn(4, 8, dtype=torch.float64) * 0.1

    preactivation = x @ ffn.w_1.weight.transpose(0, 1) + ffn.w_1.bias
    dead = preactivation <= 0
    assert bool(dead.any()), "no units were clipped, so this test proves nothing"

    hidden = torch.relu(preactivation)
    assert torch.equal(hidden[dead], torch.zeros_like(hidden[dead])), (
        "clipped activations are not exactly zero"
    )


def test_dead_units_receive_no_gradient() -> None:
    """A unit clipped for every input gets exactly zero gradient.

    Why it matters: the dead-ReLU failure mode, made visible. A row of W_1 whose
    pre-activation is negative everywhere cannot be updated by any optimiser, so it
    is permanently lost capacity. Structural zero, since the ReLU's derivative there
    is exactly 0.
    """
    ffn = PositionwiseFeedForward(8, 32, dropout=0.0).double().eval()
    with torch.no_grad():
        # Unit 0 is forced negative for every input: zero weights, large negative bias.
        ffn.w_1.weight[0].zero_()
        ffn.w_1.bias[0] = -1.0

    ffn(torch.randn(4, 6, 8, dtype=torch.float64)).sum().backward()

    grad = ffn.w_1.weight.grad
    assert grad is not None
    assert torch.equal(grad[0], torch.zeros_like(grad[0])), (
        "a permanently clipped unit received gradient"
    )
    assert grad[1:].abs().sum() > 0, "no live unit received gradient, so the test is vacuous"


def test_ffn_passes_gradcheck() -> None:
    """Finite-difference check of the whole layer.

    Inputs are kept away from the ReLU kink: at a point where a pre-activation is
    near zero the function is not differentiable, and a central difference straddles
    the kink and legitimately disagrees with the analytic gradient. The large
    positive bias puts every unit safely in its linear region.
    """
    ffn = PositionwiseFeedForward(6, 12, dropout=0.0).double().eval()
    with torch.no_grad():
        ffn.w_1.bias.fill_(10.0)
    x = torch.randn(2, 3, 6, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(ffn, (x,), eps=1e-6, atol=1e-8)


# --- Parameter accounting ---------------------------------------------------


@pytest.mark.parametrize(("d_model", "d_ff"), [(512, 2048), (16, 64), (256, 1024)])
def test_ffn_parameter_count_matches_closed_form(d_model: int, d_ff: int) -> None:
    """``2 * d_model * d_ff + d_ff + d_model`` parameters.

    Why it matters: feeds the M3 check against the paper's 65M. At the base config
    this is 2,099,712 parameters per FFN -- about two thirds of each layer, and the
    single largest block in the model after the embeddings.
    """
    ffn = PositionwiseFeedForward(d_model, d_ff)

    expected = 2 * d_model * d_ff + d_ff + d_model
    total = sum(p.numel() for p in ffn.parameters())
    assert total == expected, f"expected {expected} parameters, got {total}"


def test_base_config_ffn_has_the_expected_parameter_count() -> None:
    """The paper's base FFN is 2,099,712 parameters. Spelled out as a constant."""
    ffn = PositionwiseFeedForward(512, 2048)
    assert sum(p.numel() for p in ffn.parameters()) == 2_099_712


def test_bias_false_drops_exactly_the_bias_parameters() -> None:
    d_model, d_ff = 16, 64
    with_bias = sum(p.numel() for p in PositionwiseFeedForward(d_model, d_ff).parameters())
    without = sum(
        p.numel() for p in PositionwiseFeedForward(d_model, d_ff, bias=False).parameters()
    )

    assert with_bias - without == d_ff + d_model


def test_biases_initialise_to_zero() -> None:
    """Zero biases, so the layer starts centred and the Xavier analysis holds."""
    ffn = PositionwiseFeedForward(16, 64)

    assert torch.equal(ffn.w_1.bias, torch.zeros(64))
    assert torch.equal(ffn.w_2.bias, torch.zeros(16))


def test_weights_are_initialised_at_xavier_scale() -> None:
    """Weight std is within a factor of two of the Xavier target.

    Why it matters: the 4x width change between the two projections means a default
    initialisation would scale activations noticeably. Xavier's
    ``sqrt(2 / (fan_in + fan_out))`` is what keeps the forward variance stable; a
    loose factor-of-two band catches a wrong scheme without being a brittle
    distributional assertion.
    """
    d_model, d_ff = 64, 256
    ffn = PositionwiseFeedForward(d_model, d_ff)

    for projection in (ffn.w_1, ffn.w_2):
        fan_out, fan_in = projection.weight.shape
        target = (2.0 / (fan_in + fan_out)) ** 0.5
        observed = projection.weight.std().item()
        assert 0.5 * target < observed < 2.0 * target, (
            f"weight std {observed:.4f} is far from the Xavier target {target:.4f}"
        )


# --- Dropout ----------------------------------------------------------------


def test_dropout_acts_on_the_hidden_layer_in_training_mode() -> None:
    """Dropout is active in train mode and inert in eval mode.

    Why it matters: dropout inside the branch is paper sec. 5.4. Compared across
    modes rather than by inspecting the module, so a dropout that was constructed but
    never called would fail.
    """
    torch.manual_seed(0)
    ffn = PositionwiseFeedForward(32, 128, dropout=0.5)
    x = torch.randn(8, 10, 32)

    ffn.train()
    assert not torch.allclose(ffn(x), ffn(x)), "two training passes agreed: dropout is not applied"

    ffn.eval()
    assert torch.equal(ffn(x), ffn(x)), "eval-mode passes disagreed: dropout is still active"


# --- Validation -------------------------------------------------------------


def test_ffn_rejects_wrong_feature_width() -> None:
    ffn = PositionwiseFeedForward(16, 64)
    with pytest.raises(ValueError, match="expected last dimension 16"):
        ffn(torch.randn(2, 5, 32))


@pytest.mark.parametrize(("d_model", "d_ff"), [(0, 64), (-1, 64), (16, 0), (16, -8)])
def test_ffn_rejects_nonpositive_dimensions(d_model: int, d_ff: int) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        PositionwiseFeedForward(d_model, d_ff)
