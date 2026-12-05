"""Property tests for token embeddings, the sqrt(d_model) scale, and weight tying.

Paper sec. 3.4 makes two claims in one sentence: the matrix is shared three ways, and
the embedding lookup multiplies it by sqrt(d_model). Both are easy to implement
almost-right -- sharing values instead of storage, or applying the scale on the output
side too -- and neither mistake changes any shape. The tests here check object
identity for the sharing and exact arithmetic for the scale.
"""

from __future__ import annotations

import math

import pytest
import torch

from transformer.modules.embeddings import TiedOutputProjection, TokenEmbedding

from .conftest import assert_close

# --- The sqrt(d_model) scale ------------------------------------------------


@pytest.mark.parametrize("d_model", [1, 16, 512])
def test_embedding_applies_sqrt_scale(d_model: int) -> None:
    """``forward(idx) == weight[idx] * sqrt(d_model)``, exactly.

    Why it matters: the paper's "we multiply those weights by sqrt(d_model)", checked
    literally. Exact rather than approximate: the forward pass is one gather and one
    scalar multiply, so there is no summation whose order could vary.
    """
    embedding = TokenEmbedding(64, d_model)
    tokens = torch.tensor([[3, 17, 0], [63, 1, 8]])

    expected = embedding.weight[tokens] * math.sqrt(d_model)
    assert torch.equal(embedding(tokens), expected), (
        "embedding output is not weight[idx] * sqrt(d_model)"
    )


def test_the_scale_is_exactly_sqrt_d_model() -> None:
    """The constant is sqrt(d_model), not d_model or 1/sqrt(d_model).

    Why it matters: a wrong power still trains, just badly, and nothing else in the
    code would complain. Measured as the ratio of output to raw weight.
    """
    d_model = 256
    embedding = TokenEmbedding(32, d_model)
    tokens = torch.tensor([5])

    ratio = (embedding(tokens) / embedding.weight[tokens]).mean().item()
    assert abs(ratio - math.sqrt(d_model)) < 1e-4, (
        f"scale is {ratio:.4f}, expected sqrt({d_model}) = {math.sqrt(d_model):.4f}"
    )


def test_scaled_embedding_norm_is_comparable_to_the_positional_norm() -> None:
    """After scaling, embedding rows have norm ~sqrt(d_model).

    Why it matters: this is the reason the scale exists. The positional encoding it is
    added to has norm sqrt(d_model/2) (see ``test_positional.py``), so the two
    addends end up within a factor of sqrt(2). Without the scale the embedding would
    have norm ~1 against the positional 16 at the base config, and position would
    drown out token identity. Statistical in nature, so the band is wide.
    """
    d_model = 512
    embedding = TokenEmbedding(1000, d_model)
    tokens = torch.arange(1000)

    observed = embedding(tokens).norm(dim=-1).mean().item()
    positional = math.sqrt(d_model / 2)

    assert 0.5 < observed / math.sqrt(d_model) < 2.0, (
        f"scaled embedding norm {observed:.2f} is far from sqrt(d_model)={math.sqrt(d_model):.2f}"
    )
    assert 0.5 < observed / positional < 3.0, (
        f"scaled embedding norm {observed:.2f} is not comparable to the positional "
        f"norm {positional:.2f}; the two addends are on different scales"
    )


def test_initialisation_variance_is_one_over_d_model() -> None:
    """Weights start at std ~1/sqrt(d_model), not ``nn.Embedding``'s default of 1.

    Why it matters: the variance is chosen for the matrix's second role as the
    pre-softmax projection -- entries of variance 1/d_model keep ``<h, W_v>`` at O(1)
    and the softmax responsive. The default N(0,1) would give logits of std
    sqrt(d_model) ~ 22 at the base config, saturating the softmax at step zero. The
    lookup path then needs the sqrt(d_model) boost, which is exactly the scale above.
    """
    d_model = 256
    embedding = TokenEmbedding(2000, d_model)

    target = 1.0 / math.sqrt(d_model)
    observed = embedding.weight.std().item()
    assert 0.5 * target < observed < 2.0 * target, (
        f"weight std {observed:.5f} is far from the 1/sqrt(d_model) target {target:.5f}"
    )


# --- Weight tying -----------------------------------------------------------


def test_tying_shares_storage_not_just_values() -> None:
    """The projection holds the SAME ``Parameter`` object as the embedding.

    Why it matters: the distinction that matters. Copying the values would pass any
    equality check, then immediately diverge once the optimiser steps -- and the
    parameter count would be double what the paper reports. Checked by object
    identity and by ``data_ptr``, so neither a copy nor a view can slip through.
    """
    embedding = TokenEmbedding(100, 32)
    projection = TiedOutputProjection(32, weight=embedding.weight)

    assert projection.weight is embedding.weight, "tying must share the Parameter object"
    assert projection.weight.data_ptr() == embedding.weight.data_ptr()


def test_tying_does_not_double_count_parameters() -> None:
    """A tied pair reports one matrix worth of parameters, not two.

    Why it matters: feeds the M3 check against the paper's 65M. ``nn.Module``
    deduplicates shared parameters in ``.parameters()``, which is the mechanism this
    relies on -- worth pinning, since an implementation that stored a second
    ``Parameter`` would inflate the count by 18.9M at the base config.
    """
    vocab_size, d_model = 100, 32
    embedding = TokenEmbedding(vocab_size, d_model)
    projection = TiedOutputProjection(d_model, weight=embedding.weight)

    container = torch.nn.ModuleList([embedding, projection])
    total = sum(p.numel() for p in container.parameters())

    assert total == vocab_size * d_model, (
        f"expected {vocab_size * d_model} parameters for a tied pair, got {total}"
    )


def test_untied_projection_holds_its_own_matrix() -> None:
    """Without tying there are two independent matrices."""
    vocab_size, d_model = 100, 32
    embedding = TokenEmbedding(vocab_size, d_model)
    projection = TiedOutputProjection(d_model, vocab_size=vocab_size)

    assert projection.weight is not embedding.weight
    container = torch.nn.ModuleList([embedding, projection])
    assert sum(p.numel() for p in container.parameters()) == 2 * vocab_size * d_model


def test_tied_gradients_sum_over_all_three_paths() -> None:
    """The shared matrix accumulates the sum of the gradients from its three uses.

    Why it matters: the real consequence of tying, and the one that is invisible in a
    forward pass. The source embedding, the target embedding and the pre-softmax
    projection all write into one ``.grad``, so the update is driven by all three
    roles at once -- which is why a tied embedding receives signal from every output
    position, not only from positions where the token appears as input.

    Verified by computing the three gradients in isolation against independent copies
    of the matrix and asserting their sum equals the accumulated one.
    """
    vocab_size, d_model = 50, 16
    embedding = TokenEmbedding(vocab_size, d_model)
    projection = TiedOutputProjection(d_model, weight=embedding.weight)

    src = torch.tensor([[1, 2, 3]])
    tgt = torch.tensor([[4, 5, 6]])
    hidden = torch.randn(1, 3, d_model)

    # All three paths, accumulating into the single shared .grad.
    loss = embedding(src).sum() + embedding(tgt).sum() + projection(hidden).sum()
    loss.backward()
    accumulated = embedding.weight.grad.clone()

    # The same three paths, each against its own copy of the matrix.
    separate = torch.zeros_like(accumulated)
    for term in ("src", "tgt", "projection"):
        weight = embedding.weight.detach().clone().requires_grad_(True)
        if term == "src":
            out = (weight[src] * math.sqrt(d_model)).sum()
        elif term == "tgt":
            out = (weight[tgt] * math.sqrt(d_model)).sum()
        else:
            out = (hidden @ weight.transpose(0, 1)).sum()
        out.backward()
        separate += weight.grad

    assert_close(
        accumulated,
        separate,
        "the tied gradient is not the sum of the three paths' gradients",
    )


def test_tied_projection_does_not_apply_the_scale() -> None:
    """``logits == hidden @ weight.T``, with no sqrt(d_model) factor.

    Why it matters: the asymmetry at the heart of sec. 3.4. One matrix serves two
    roles that want different scales, so the boost is applied at the lookup only.
    Applying it on the output side as well would multiply every logit by
    sqrt(d_model) -- 22.6x at the base config -- and saturate the softmax. Easy to
    get wrong by factoring the scale into the shared parameter instead of the
    forward pass.
    """
    d_model = 64
    embedding = TokenEmbedding(40, d_model)
    projection = TiedOutputProjection(d_model, weight=embedding.weight)
    hidden = torch.randn(2, 3, d_model)

    assert_close(
        projection(hidden),
        hidden @ embedding.weight.transpose(0, 1),
        "the output projection should not apply the sqrt(d_model) scale",
    )


def test_tied_logits_are_dot_products_against_embedding_rows() -> None:
    """``logit[v] == <hidden, weight[v]>``: a similarity against each token's vector.

    Why it matters: the representational content of tying. "The direction that means
    token v coming in" and "the direction that predicts token v going out" are forced
    to be the same vector, which is the prior tying buys. Checked one token at a
    time, so a transposed matmul cannot pass.
    """
    d_model, vocab_size = 32, 20
    embedding = TokenEmbedding(vocab_size, d_model)
    projection = TiedOutputProjection(d_model, weight=embedding.weight)
    hidden = torch.randn(d_model)

    logits = projection(hidden)

    for token in range(vocab_size):
        expected = torch.dot(hidden, embedding.weight[token])
        assert_close(logits[token], expected, f"logit {token} is not <hidden, weight[{token}]>")


def test_a_hidden_state_equal_to_an_embedding_row_scores_that_row_highest() -> None:
    """Feeding back a token's own (unscaled) vector makes it the argmax.

    Why it matters: a behavioural consequence of tying that would not hold for an
    untied projection. If the hidden state IS token v's row, the dot product with
    row v is ``||w_v||^2`` while others are inner products of near-orthogonal random
    vectors -- so v wins. This is the sense in which the tied projection "recognises"
    embeddings.
    """
    torch.manual_seed(0)
    d_model, vocab_size = 128, 200
    embedding = TokenEmbedding(vocab_size, d_model)
    projection = TiedOutputProjection(d_model, weight=embedding.weight)

    for token in (0, 7, 199):
        logits = projection(embedding.weight[token])
        assert int(logits.argmax()) == token, (
            f"token {token}'s own embedding did not score highest under the tied projection"
        )


# --- Padding ----------------------------------------------------------------


def test_padding_row_is_exactly_zero() -> None:
    """``weight[padding_idx]`` is the zero vector, and so is its scaled output.

    Why it matters: structural zero -- the scale cannot disturb it (0 * c = 0). A pad
    position therefore contributes nothing but its positional encoding. The attention
    mask is what actually protects the model from pad tokens, but a zero row keeps
    the pad vector from drifting into a meaningful direction and being picked up by
    the tied output projection.
    """
    embedding = TokenEmbedding(32, 16, padding_idx=0)

    assert torch.equal(embedding.weight[0], torch.zeros(16))
    out = embedding(torch.tensor([[0, 0]]))
    assert torch.equal(out, torch.zeros(1, 2, 16))


def test_padding_row_receives_no_gradient() -> None:
    """``nn.Embedding`` excludes ``padding_idx`` from updates, so it stays zero.

    Why it matters: zero at initialisation is worth little if the first optimiser
    step moves it. Structural, not approximate: the gradient at that row is exactly
    zero by construction.
    """
    embedding = TokenEmbedding(32, 16, padding_idx=0)
    embedding(torch.tensor([[0, 1, 2, 0]])).sum().backward()

    grad = embedding.weight.grad
    assert grad is not None
    assert torch.equal(grad[0], torch.zeros(16)), "the padding row received gradient"
    assert grad[1].abs().sum() > 0, "non-padding rows received no gradient, so the test is vacuous"


def test_padding_idx_is_range_checked() -> None:
    with pytest.raises(ValueError, match="padding_idx"):
        TokenEmbedding(32, 16, padding_idx=32)
    with pytest.raises(ValueError, match="padding_idx"):
        TokenEmbedding(32, 16, padding_idx=-1)


# --- Lookup semantics -------------------------------------------------------


def test_identical_tokens_map_to_identical_vectors() -> None:
    """The lookup depends on the token id alone, not on position or batch index."""
    embedding = TokenEmbedding(32, 16)
    tokens = torch.tensor([[5, 9, 5], [5, 5, 9]])

    out = embedding(tokens)

    for index in ((0, 0), (0, 2), (1, 0), (1, 1)):
        assert torch.equal(out[index], out[0, 0]), "the same token id produced different vectors"


def test_gradient_reaches_only_the_rows_that_were_used() -> None:
    """Unused vocabulary rows receive exactly zero gradient.

    Why it matters: confirms the gather is sparse in the right way. A dense
    implementation (one-hot matmul) would also be correct mathematically but would
    produce zero-valued rather than structurally-absent gradients; either way the
    unused rows must be exactly zero, and a bug that scattered gradient across the
    vocabulary would show here.
    """
    embedding = TokenEmbedding(20, 8)
    embedding(torch.tensor([[2, 5]])).sum().backward()

    grad = embedding.weight.grad
    used = torch.zeros(20, dtype=torch.bool)
    used[[2, 5]] = True

    assert grad[used].abs().sum() > 0
    assert torch.equal(grad[~used], torch.zeros_like(grad[~used])), (
        "gradient leaked into vocabulary rows that were never looked up"
    )


def test_repeated_token_accumulates_gradient_once_per_occurrence() -> None:
    """A token appearing n times gets n times the gradient of a token appearing once.

    Why it matters: the scatter-add semantics of an embedding backward pass. An
    implementation that overwrote rather than accumulated would give the same
    gradient regardless of frequency, and frequent tokens would be under-trained.
    """
    embedding = TokenEmbedding(20, 8)
    embedding(torch.tensor([[3, 3, 3, 7]])).sum().backward()

    grad = embedding.weight.grad
    assert_close(grad[3], 3 * grad[7], "repeated-token gradient does not accumulate per occurrence")


# --- Validation -------------------------------------------------------------


def test_out_of_range_token_ids_are_rejected() -> None:
    """Raises with the offending ids, rather than indexing out of bounds.

    Why it matters: an out-of-range id is a tokenizer/vocabulary mismatch (M5), and
    the error should name the problem rather than surfacing as a CUDA assert deep in
    a gather, which is notoriously hard to trace back.
    """
    embedding = TokenEmbedding(32, 16)
    with pytest.raises(ValueError, match="out of range"):
        embedding(torch.tensor([[1, 32]]))
    with pytest.raises(ValueError, match="out of range"):
        embedding(torch.tensor([[-1]]))


@pytest.mark.parametrize(("vocab_size", "d_model"), [(0, 16), (-1, 16), (32, 0), (32, -4)])
def test_embedding_rejects_nonpositive_dimensions(vocab_size: int, d_model: int) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        TokenEmbedding(vocab_size, d_model)


def test_projection_rejects_wrong_hidden_width() -> None:
    projection = TiedOutputProjection(16, vocab_size=32)
    with pytest.raises(ValueError, match="expected last dimension 16"):
        projection(torch.randn(2, 3, 8))


def test_projection_requires_either_vocab_size_or_weight() -> None:
    with pytest.raises(ValueError, match="either vocab_size .* or weight"):
        TiedOutputProjection(16)


def test_projection_rejects_a_mismatched_tied_weight() -> None:
    """A tied matrix of the wrong width fails at construction, not at the matmul."""
    embedding = TokenEmbedding(32, 8)
    with pytest.raises(ValueError, match="width 8, expected d_model 16"):
        TiedOutputProjection(16, weight=embedding.weight)


def test_projection_rejects_a_vocab_size_contradicting_the_tied_weight() -> None:
    embedding = TokenEmbedding(32, 16)
    with pytest.raises(ValueError, match="32 rows, but vocab_size=64"):
        TiedOutputProjection(16, vocab_size=64, weight=embedding.weight)


# --- Projection bias --------------------------------------------------------


def test_projection_has_no_bias_by_default() -> None:
    """The paper's "usual learned linear transformation" is bias-free here.

    Why it matters: a per-token bias acts as a learned unigram prior, which changes
    what the model is. Logged as a deviation if ever enabled; the default matches the
    reference implementations.
    """
    projection = TiedOutputProjection(16, vocab_size=32)
    assert projection.bias is None
    assert sum(p.numel() for p in projection.parameters()) == 32 * 16


def test_projection_bias_is_added_when_requested() -> None:
    d_model, vocab_size = 16, 32
    projection = TiedOutputProjection(d_model, vocab_size=vocab_size, bias=True)
    with torch.no_grad():
        projection.bias.copy_(torch.randn(vocab_size))
    hidden = torch.randn(2, d_model)

    assert_close(
        projection(hidden),
        hidden @ projection.weight.transpose(0, 1) + projection.bias,
        "the projection bias is not being added",
    )


def test_projection_returns_raw_logits_not_probabilities() -> None:
    """Output is unnormalised: rows do not sum to 1 and may be negative.

    Why it matters: the loss (M4) fuses the log-softmax for numerical stability, so
    the projection must hand it logits. A module that helpfully applied a softmax
    would make the loss wrong in a way that still trains, just badly.
    """
    projection = TiedOutputProjection(16, vocab_size=32)
    logits = projection(torch.randn(4, 16))

    assert (logits < 0).any(), "no negative values: something has normalised the output"
    row_sums = logits.sum(dim=-1)
    assert not torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-3), (
        "logit rows sum to 1, so a softmax has been applied inside the projection"
    )
