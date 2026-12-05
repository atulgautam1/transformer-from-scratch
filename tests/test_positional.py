"""Property tests for positional encoding.

The sinusoidal encoding is a closed form, which makes it the most testable component
in the architecture: every claim the paper makes about it is a theorem, so every test
here compares against algebra rather than against a golden tensor.

The three substantive properties, in increasing sharpness:

    1. ||PE(pos)|| is constant at sqrt(d_model/2)       -- catches sin/cos mix-ups
    2. <PE(pos), PE(pos+k)> depends only on k           -- catches frequency errors
    3. PE(pos+k) = R(k) PE(pos) with R(k) free of pos   -- the paper's actual claim

Property 3 implies 2, and 2 implies a weak form of 1, but all three are kept: when a
change breaks the implementation, the first to fail localises the fault.
"""

from __future__ import annotations

import math

import pytest
import torch

from transformer.modules.positional import (
    LearnedPositionalEncoding,
    SinusoidalPositionalEncoding,
    sinusoidal_table,
)

from .conftest import assert_close

# --- Against the closed form ------------------------------------------------


@pytest.mark.parametrize(("max_seq_len", "d_model"), [(1, 2), (8, 4), (64, 16), (37, 64)])
def test_sinusoidal_matches_closed_form(max_seq_len: int, d_model: int) -> None:
    """The table equals the paper's formula evaluated term by term.

    Why it matters: the implementation computes the frequencies in log space for
    stability, which is algebraically but not obviously the same thing as
    ``pos / 10000**(2i/d_model)``. This test evaluates the literal formula in
    float64, one entry at a time with Python scalars, and compares. Nothing is
    shared between the two computations, so a transcription error in either shows up.
    """
    table = sinusoidal_table(max_seq_len, d_model)

    expected = torch.zeros(max_seq_len, d_model, dtype=torch.float64)
    for pos in range(max_seq_len):
        for i in range(d_model // 2):
            angle = pos / (10000.0 ** (2 * i / d_model))
            expected[pos, 2 * i] = math.sin(angle)
            expected[pos, 2 * i + 1] = math.cos(angle)

    assert_close(
        table.double(),
        expected,
        "table disagrees with PE(pos,2i)=sin(pos/10000^(2i/d)), PE(pos,2i+1)=cos(...)",
        rtol=1e-6,
        atol=1e-6,
    )


def test_position_zero_is_alternating_zeros_and_ones() -> None:
    """``PE(0)`` is ``[0, 1, 0, 1, ...]``.

    Why it matters: a cheap, exact check on the sin/cos interleaving. At pos = 0 every
    angle is 0, so sin gives 0 and cos gives 1. Writing both halves with ``sin``
    (a common slip) yields all zeros; writing the pairs in blocks rather than
    interleaved yields ``[0,0,...,1,1,...]``. Both fail here, exactly.
    """
    table = sinusoidal_table(4, 8)

    assert torch.equal(table[0, 0::2], torch.zeros(4)), "even dimensions at pos=0 must be sin(0)=0"
    assert torch.equal(table[0, 1::2], torch.ones(4)), "odd dimensions at pos=0 must be cos(0)=1"


def test_frequencies_are_a_decreasing_geometric_progression() -> None:
    """Wavelengths run from 2*pi to 2*pi*10000, geometrically.

    Why it matters: the frequency geometry is the design. Recovering omega_i from the
    table itself (via the pos=1 entries) and checking the ratio between consecutive
    frequencies is constant verifies the exponent ``2i/d_model`` rather than trusting
    it.
    """
    d_model = 16
    table = sinusoidal_table(2, d_model).double()

    # At pos = 1 the angle IS omega_i, and all omega_i are in (0, 1], a range where
    # atan2 recovers the angle without wrapping.
    omega = torch.atan2(table[1, 0::2], table[1, 1::2])
    ratios = omega[:-1] / omega[1:]

    expected_ratio = 10000.0 ** (2.0 / d_model)
    assert_close(
        ratios,
        torch.full_like(ratios, expected_ratio),
        "consecutive frequencies are not in constant geometric ratio",
        rtol=1e-6,
        atol=1e-6,
    )
    # The table is built in float32, so recovered angles carry ~1e-7 relative error
    # even after .double(); the fp64 default tolerance would be measuring the cast.
    assert_close(
        omega[0],
        torch.tensor(1.0, dtype=torch.float64),
        "fastest clock should be omega = 1 (wavelength 2*pi)",
        rtol=1e-6,
        atol=1e-6,
    )


# --- Property 1: constant norm ----------------------------------------------


@pytest.mark.parametrize("d_model", [2, 8, 64, 512])
def test_positional_norm_is_constant_sqrt_d_model_over_two(d_model: int) -> None:
    """``||PE(pos)|| == sqrt(d_model/2)`` for every position.

    Why it matters: sin^2 + cos^2 = 1 holds once per dimension pair, so the squared
    norm is exactly d_model/2 regardless of pos. The encoding therefore carries no
    magnitude information -- only direction. Any sin/cos interleaving bug destroys
    this immediately, which is why it is the first property tested.
    """
    table = sinusoidal_table(128, d_model).double()
    norms = table.norm(dim=-1)

    expected = math.sqrt(d_model / 2)
    assert_close(
        norms,
        torch.full_like(norms, expected),
        f"positional norms are not constant at sqrt({d_model}/2) = {expected:.4f}",
        rtol=1e-6,
        atol=1e-6,
    )


def test_positional_norm_is_comparable_to_the_scaled_embedding_norm() -> None:
    """The positional norm is within a small factor of sqrt(d_model).

    Why it matters: this is the quantitative reason the embeddings are multiplied by
    sqrt(d_model) (sec. 3.4). The positional vector has norm sqrt(d_model/2) and a
    scaled embedding row has expected norm ~sqrt(d_model), so the ratio is 1/sqrt(2)
    -- the two addends are comparable. Without the embedding scale the ratio would be
    sqrt(d_model/2) : 1, i.e. 16:1 at the base config, and token identity would be
    swamped by position. Documents the coupling between the two modules so that
    changing one without the other fails a test.
    """
    d_model = 512
    positional_norm = sinusoidal_table(64, d_model).norm(dim=-1).mean().item()
    scaled_embedding_norm = math.sqrt(d_model)  # E||e|| ~ 1 before the sqrt(d) scale

    ratio = positional_norm / scaled_embedding_norm
    assert 0.5 < ratio < 2.0, (
        f"positional and scaled-embedding norms differ by {ratio:.2f}x; the sqrt(d_model) "
        "embedding scale exists to keep this ratio near 1/sqrt(2)"
    )


# --- Property 2: the dot product depends only on the offset -----------------


@pytest.mark.parametrize("offset", [0, 1, 2, 5, 17])
def test_dot_product_depends_only_on_offset(offset: int) -> None:
    """``<PE(pos), PE(pos+k)>`` is the same for every pos.

    Why it matters: by cos(x-y) = cos x cos y + sin x sin y the dot product collapses
    to ``sum_i cos(k * omega_i)``, in which pos does not appear. This is the
    translation invariance of the encoding's geometry -- "two tokens five apart" has
    one fixed geometric signature wherever it occurs in the sentence. Also compared
    against the closed form, not merely checked for self-consistency.
    """
    d_model = 32
    table = sinusoidal_table(100, d_model).double()

    positions = torch.arange(0, 100 - offset)
    products = (table[positions] * table[positions + offset]).sum(dim=-1)

    even_index = torch.arange(0, d_model, 2, dtype=torch.float64)
    omega = torch.exp(-(even_index / d_model) * math.log(10000.0))
    expected = torch.cos(offset * omega).sum()

    assert_close(
        products,
        torch.full_like(products, expected.item()),
        f"dot product at offset {offset} varies with absolute position",
        rtol=1e-6,
        atol=1e-5,
    )


def test_dot_product_decreases_with_offset_at_short_range() -> None:
    """Nearby positions have more similar encodings than distant ones.

    Why it matters: the encoding is only useful if geometric similarity tracks
    proximity, at least locally. Checked over the first few offsets rather than
    globally, because ``sum_i cos(k*omega_i)`` is a sum of cosines and does oscillate
    at long range -- asserting monotonicity everywhere would be asserting something
    false.
    """
    d_model = 64
    table = sinusoidal_table(64, d_model).double()
    anchor = table[20]

    similarities = [(anchor * table[20 + k]).sum().item() for k in range(5)]

    assert similarities == sorted(similarities, reverse=True), (
        f"similarity does not decrease over the first few offsets: {similarities}"
    )


# --- Property 3: the paper's linearity claim --------------------------------


@pytest.mark.parametrize("offset", [1, 3, 10])
def test_relative_position_is_a_pos_independent_rotation(offset: int) -> None:
    """``PE(pos+k) == R(k) PE(pos)`` with ``R(k)`` built from k alone.

    Why it matters: this is the paper's stated justification for choosing sinusoids --
    "PE(pos+k) can be represented as a linear function of PE(pos)". The test
    constructs the block-diagonal rotation matrix R(k) from the offset only, never
    looking at pos, and applies it to every position. If R(k) had any pos dependence
    the single matrix could not work for all of them.

    This is the strongest of the three properties and the one that makes
    relative-position attention learnable: a fixed linear map, shared across the whole
    sequence, implements "k tokens back".
    """
    d_model = 16
    max_seq_len = 50
    table = sinusoidal_table(max_seq_len, d_model).double()

    even_index = torch.arange(0, d_model, 2, dtype=torch.float64)
    omega = torch.exp(-(even_index / d_model) * math.log(10000.0))

    # Block-diagonal R(k): for pair i, [[cos, sin], [-sin, cos]] at angle k*omega_i.
    rotation = torch.zeros(d_model, d_model, dtype=torch.float64)
    for i, w in enumerate(omega.tolist()):
        angle = offset * w
        c, s = math.cos(angle), math.sin(angle)
        rotation[2 * i, 2 * i] = c
        rotation[2 * i, 2 * i + 1] = s
        rotation[2 * i + 1, 2 * i] = -s
        rotation[2 * i + 1, 2 * i + 1] = c

    source = table[: max_seq_len - offset]
    target = table[offset:]

    assert_close(
        source @ rotation.transpose(0, 1),
        target,
        f"PE(pos+{offset}) is not R({offset}) PE(pos) for a pos-independent R",
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("offset", [1, 4, 9])
def test_the_relative_position_map_is_an_isometry(offset: int) -> None:
    """Shifting a whole window of positions preserves every pairwise inner product.

    ``<PE(p), PE(q)> == <PE(p+k), PE(q+k)>`` for all p, q and any k. Since inner
    products determine norms and angles, the map taking the window to the shifted
    window is an isometry -- which is what makes R(k) in the test above a rotation
    rather than an arbitrary linear map, and is why the constant norm of property 1
    and the linearity of property 3 are two faces of one structure.

    Why it matters: this generalises ``test_dot_product_depends_only_on_offset``,
    which is the p == q diagonal of the same statement, to the full Gram matrix.

    Written as a Gram-matrix comparison rather than by recovering R(k) with a least-
    squares solve: over a short window the slowest clock (omega = 1e-3 at d_model=8)
    barely turns, so the stacked table is near rank-deficient and the solve is
    numerically meaningless. Comparing Gram matrices needs no inverse and is exact
    to the table's own precision.
    """
    d_model = 16
    window_len = 20
    table = sinusoidal_table(window_len + offset, d_model).double()

    window = table[:window_len]
    shifted = table[offset : window_len + offset]

    assert_close(
        window @ window.transpose(0, 1),
        shifted @ shifted.transpose(0, 1),
        f"shifting the window by {offset} changed the pairwise inner products, so the "
        "relative-position map is not an isometry",
        rtol=1e-5,
        atol=1e-5,
    )


# --- Extrapolation, the paper's reason for preferring sinusoids -------------


def test_sinusoidal_table_extends_consistently() -> None:
    """A longer table agrees with a shorter one on their shared rows.

    Why it matters: the closed form has no notion of training length, so extending
    ``max_seq_len`` must not perturb the encodings of positions that already existed.
    This is the concrete content of "it may allow the model to extrapolate to sequence
    lengths longer than the ones encountered during training" -- and it is exactly
    what the learned variant cannot do.
    """
    short = sinusoidal_table(16, 32)
    long = sinusoidal_table(256, 32)

    assert torch.equal(short, long[:16]), "extending the table changed existing positions"


# --- The module wrapper -----------------------------------------------------


def test_module_adds_the_table_to_its_input() -> None:
    """``forward(x) == x + PE[:L]``, with the batch axis broadcast.

    Why it matters: checks the module does the one thing it exists for, and that the
    table is indexed by position rather than broadcast along the wrong axis. A
    transposed add would still typecheck when L == d_model, so the test uses L != d.
    """
    d_model, seq_len = 16, 7
    module = SinusoidalPositionalEncoding(d_model, max_seq_len=32, dropout=0.0).eval()
    x = torch.randn(3, seq_len, d_model)

    expected = x + sinusoidal_table(32, d_model)[:seq_len]
    assert_close(module(x), expected, "module output is not x + PE[:L]")


def test_module_adds_the_same_encoding_to_every_batch_element() -> None:
    """Position is absolute, so every example receives the identical offset."""
    d_model = 16
    module = SinusoidalPositionalEncoding(d_model, max_seq_len=32, dropout=0.0).eval()
    x = torch.zeros(4, 5, d_model)

    y = module(x)

    for b in range(1, 4):
        assert torch.equal(y[0], y[b]), "batch elements received different positional encodings"


def test_module_table_is_not_a_parameter() -> None:
    """The sinusoidal table is a buffer, never trained.

    Why it matters: if the table were a Parameter, the optimiser would drift it away
    from the closed form and every property above would silently stop holding during
    training. Also matters for the M3 parameter count: a 512x512 table would add
    262144 parameters that the paper's 65M does not include.
    """
    module = SinusoidalPositionalEncoding(16, max_seq_len=32)

    assert list(module.parameters()) == [], "sinusoidal encoding must contribute no parameters"
    assert "pe" in dict(module.named_buffers()), "the table should be registered as a buffer"


def test_module_table_is_excluded_from_the_state_dict() -> None:
    """The buffer is non-persistent: reconstructible, so not checkpointed.

    Why it matters: keeps checkpoints free of a tensor that is fully determined by
    ``(max_seq_len, d_model, base)``, and prevents a stale table from being restored
    over a changed configuration.
    """
    module = SinusoidalPositionalEncoding(16, max_seq_len=32)
    assert "pe" not in module.state_dict()


def test_module_moves_the_table_with_the_module() -> None:
    """``.to(dtype)`` reaches the buffer, not just the parameters.

    Why it matters: a bare tensor attribute would be left behind by ``.to()`` and
    then fail at the add with a device or dtype mismatch. Checked via dtype, which is
    testable on a machine with no GPU; the Colab notebook covers the device case.
    """
    module = SinusoidalPositionalEncoding(16, max_seq_len=32).double()
    assert module.pe.dtype == torch.float64
    assert module(torch.randn(2, 4, 16, dtype=torch.float64)).dtype == torch.float64


def test_module_rejects_sequences_longer_than_the_table() -> None:
    """Raises rather than silently truncating or wrapping around."""
    module = SinusoidalPositionalEncoding(16, max_seq_len=8)
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        module(torch.randn(2, 9, 16))


def test_module_rejects_wrong_feature_width() -> None:
    module = SinusoidalPositionalEncoding(16, max_seq_len=8)
    with pytest.raises(ValueError, match="expected last dimension 16"):
        module(torch.randn(2, 4, 32))


def test_module_rejects_non_3d_input() -> None:
    module = SinusoidalPositionalEncoding(16, max_seq_len=8)
    with pytest.raises(ValueError, match="3-D"):
        module(torch.randn(4, 16))


@pytest.mark.parametrize("d_model", [1, 3, 15])
def test_odd_d_model_is_rejected(d_model: int) -> None:
    """An odd width has no consistent sin/cos pairing.

    Why it matters: ``table[:, 0::2]`` and ``table[:, 1::2]`` have different lengths
    when d_model is odd, so the assignment would either broadcast-fail or silently
    drop a frequency. Failing loudly at construction is the only honest option.
    """
    with pytest.raises(ValueError, match="d_model must be even"):
        sinusoidal_table(8, d_model)


@pytest.mark.parametrize(("max_seq_len", "d_model"), [(0, 8), (-1, 8), (8, 0), (8, -2)])
def test_table_rejects_nonpositive_dimensions(max_seq_len: int, d_model: int) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        sinusoidal_table(max_seq_len, d_model)


@pytest.mark.parametrize("base", [1.0, 0.5, 0.0, -10.0])
def test_table_rejects_degenerate_base(base: float) -> None:
    """A base of 1 makes every clock identical; below 1 inverts the progression."""
    with pytest.raises(ValueError, match="base must be greater than 1"):
        sinusoidal_table(8, 16, base=base)


def test_base_changes_the_frequency_geometry() -> None:
    """The ``base`` argument actually reaches the frequencies.

    Why it matters: an unused keyword argument is worse than no argument, because the
    ablation it promises would silently measure nothing.
    """
    default = sinusoidal_table(8, 16)
    altered = sinusoidal_table(8, 16, base=100.0)

    assert not torch.allclose(default, altered), "the base argument has no effect"
    # pos = 0 is all-zeros/ones regardless of base, so only later rows may differ.
    assert torch.equal(default[0], altered[0])


# --- Dropout ----------------------------------------------------------------


def test_dropout_is_applied_to_the_sum_in_training_mode() -> None:
    """Paper sec. 5.4 applies dropout to the (embedding + positional) sum.

    Why it matters: pins both that dropout exists and where it sits. Applied to the
    sum, a dropped unit zeroes the combined value -- so with a nonzero input some
    entries of the output must be exactly zero in train mode, and none in eval mode.
    """
    torch.manual_seed(0)
    module = SinusoidalPositionalEncoding(32, max_seq_len=16, dropout=0.5)
    x = torch.ones(8, 12, 32)

    module.train()
    assert (module(x) == 0).any(), "no units were dropped in training mode"

    module.eval()
    assert not (module(x) == 0).any(), "dropout is still active in eval mode"


# --- The learned variant (paper Table 3, row E) -----------------------------


def test_learned_encoding_has_one_parameter_row_per_position() -> None:
    """``max_seq_len * d_model`` trainable parameters, and they are trainable.

    Why it matters: the whole difference from the sinusoidal arm. This is also the
    cost of the ablation -- at the base config, 512 * 512 = 262144 extra parameters.
    """
    module = LearnedPositionalEncoding(16, max_seq_len=32)

    total = sum(p.numel() for p in module.parameters())
    assert total == 32 * 16, f"expected {32 * 16} parameters, got {total}"
    assert module.pe.weight.requires_grad


def test_learned_encoding_receives_gradient() -> None:
    """Gradient reaches the position table, and only at the positions used.

    Why it matters: confirms the lookup is by position index. Rows beyond the
    sequence length must receive exactly zero gradient -- they took no part in the
    computation, so this is structural, not approximate.
    """
    module = LearnedPositionalEncoding(16, max_seq_len=32)
    module(torch.randn(2, 5, 16)).sum().backward()

    grad = module.pe.weight.grad
    assert grad is not None
    assert grad[:5].abs().sum() > 0, "used positions received no gradient"
    assert torch.equal(grad[5:], torch.zeros_like(grad[5:])), (
        "unused position rows received gradient, so the lookup is not by index"
    )


def test_learned_encoding_cannot_extrapolate() -> None:
    """Raises past ``max_seq_len`` -- the paper's reason for preferring sinusoids.

    Why it matters: records the actual limitation rather than describing it. There is
    no row to read, so the only correct behaviour is to fail.
    """
    module = LearnedPositionalEncoding(16, max_seq_len=8)
    with pytest.raises(ValueError, match="cannot extrapolate"):
        module(torch.randn(2, 9, 16))


def test_learned_encoding_is_initialised_small() -> None:
    """Initial scale is well below the sqrt(d_model)-scaled embedding it is added to.

    Why it matters: at ``nn.Embedding``'s default N(0, 1) the position table would
    start with norm sqrt(d_model), swamping the token signal before training has
    shaped it. The sinusoidal arm it substitutes for has per-entry magnitude at most 1.
    """
    module = LearnedPositionalEncoding(256, max_seq_len=64)
    assert module.pe.weight.std().item() < 0.1


def test_learned_and_sinusoidal_agree_on_shape_and_broadcasting() -> None:
    """The two arms are interchangeable at the call site.

    Why it matters: the ablation is only a clean comparison if swapping
    ``pos_encoding`` changes nothing else about the model.
    """
    x = torch.randn(3, 7, 16)
    sinusoidal = SinusoidalPositionalEncoding(16, max_seq_len=32, dropout=0.0).eval()
    learned = LearnedPositionalEncoding(16, max_seq_len=32, dropout=0.0).eval()

    assert sinusoidal(x).shape == learned(x).shape == x.shape
