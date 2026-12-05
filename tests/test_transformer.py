"""Property tests for the assembled encoder-decoder model.

M3 adds no new mathematics, so these tests are about WIRING, and the two that matter
most are:

    test_future_target_tokens_cannot_affect_earlier_logits
        End-to-end causality. Every component test in the suite can pass while the
        assembled model leaks the future -- a mask handed to the wrong attention
        call, or a cross-attention that is causally masked when it should not be.
        This test perturbs the tail of the decoder input and asserts the head of the
        output is bitwise unchanged. If training ever looks too good, this is the
        test that should have caught why.

    test_cross_attention_uses_the_source_mask
        The most common wiring bug in a from-scratch Transformer: passing the target
        mask to cross-attention. It is invisible whenever L_tgt == L_src, because
        both masks broadcast to the same shape, so this file uses L_tgt != L_src
        throughout.

Plus the parameter-count accounting that ``configs/base.yaml`` promises.
"""

from __future__ import annotations

import pytest
import torch

from transformer.model import Transformer
from transformer.modules.masking import causal_mask, padding_mask
from transformer.utils import load_config

from .conftest import CONFIG_DIR, assert_close

PAD = 0

# Closed-form parameter count for the paper's base configuration. Derived in
# src/transformer/model/transformer.py docstring section 3; restated here so the
# test does not depend on the implementation it is checking.
BASE_EMBEDDING = 37000 * 512
BASE_ATTENTION = 4 * 512 * 512 + 4 * 512
BASE_FEED_FORWARD = 2 * 512 * 2048 + 2048 + 512
BASE_LAYER_NORM = 2 * 512
BASE_ENCODER_LAYER = BASE_ATTENTION + BASE_FEED_FORWARD + 2 * BASE_LAYER_NORM
BASE_DECODER_LAYER = 2 * BASE_ATTENTION + BASE_FEED_FORWARD + 3 * BASE_LAYER_NORM
BASE_TOTAL = BASE_EMBEDDING + 6 * BASE_ENCODER_LAYER + 6 * BASE_DECODER_LAYER


def tiny_model(**overrides: object) -> Transformer:
    """A small post-norm model with dropout off, for deterministic tests."""
    kwargs: dict[str, object] = {
        "vocab_size": 50,
        "d_model": 32,
        "n_heads": 4,
        "n_encoder_layers": 2,
        "n_decoder_layers": 2,
        "d_ff": 64,
        "max_seq_len": 32,
        "dropout": 0.0,
        "attention_dropout": 0.0,
        "pad_id": PAD,
    }
    kwargs.update(overrides)
    return Transformer(**kwargs).eval()  # type: ignore[arg-type]


# --- Causality, end to end --------------------------------------------------


def test_future_target_tokens_cannot_affect_earlier_logits() -> None:
    """Perturbing ``tgt[:, k:]`` leaves ``logits[:, :k]`` bitwise unchanged.

    Why it matters: the single most important test in the project. Teacher forcing
    feeds the whole target in one pass, so the causal mask is the only thing stopping
    position i from reading the answer at position i+1. A leak here makes the
    training loss meaningless -- it would fall beautifully while the model learned to
    copy the next token -- and leaves every shape, every gradient and every component
    test perfectly healthy.

    Bitwise rather than approximate: a masked position contributes exactly zero to
    the softmax (``masked_fill`` with ``finfo.min`` underflows to exactly 0.0), so
    the earlier outputs do not merely stay close, their computation never involves
    the perturbed tokens at all.
    """
    torch.manual_seed(0)
    model = tiny_model()
    src = torch.randint(1, 50, (3, 9))
    tgt = torch.randint(1, 50, (3, 7))

    with torch.no_grad():
        baseline = model(src, tgt)

    for split in range(1, 7):
        perturbed = tgt.clone()
        # Replace the entire suffix with different tokens.
        perturbed[:, split:] = (perturbed[:, split:] + 7) % 49 + 1
        with torch.no_grad():
            after = model(src, perturbed)

        assert torch.equal(baseline[:, :split], after[:, :split]), (
            f"changing target positions {split}: altered logits at positions <{split}; "
            "the decoder is leaking the future"
        )


def test_the_leak_test_would_catch_a_missing_causal_mask() -> None:
    """Sanity-check the test above by disabling causality on purpose.

    Why it matters: a test that asserts "nothing changed" is vacuous if nothing could
    have changed. Passing a padding-only target mask -- no causal component -- must
    make the previous test's assertion fail. If it does not, the leak test is
    measuring nothing.
    """
    torch.manual_seed(0)
    model = tiny_model()
    src = torch.randint(1, 50, (3, 9))
    tgt = torch.randint(1, 50, (3, 7))

    # Padding mask only: positions may attend freely in both directions.
    leaky_mask = padding_mask(tgt, PAD)

    with torch.no_grad():
        baseline = model(src, tgt, tgt_mask=leaky_mask)
        perturbed = tgt.clone()
        perturbed[:, 4:] = (perturbed[:, 4:] + 7) % 49 + 1
        after = model(src, perturbed, tgt_mask=leaky_mask)

    assert not torch.equal(baseline[:, :4], after[:, :4]), (
        "without a causal mask the earlier logits still did not change, so the "
        "causality test above cannot be detecting anything"
    )


def test_causal_mask_is_not_applied_to_cross_attention() -> None:
    """Every target position may attend to the whole source.

    Why it matters: the complement of causality. Only the target direction is
    constrained; the full source sentence is available at every decoding step.
    Causally masking cross-attention would hide the tail of the source from early
    target positions -- a bug that lowers quality without ever crashing. Detected by
    perturbing the END of the source and requiring the FIRST target logit to react.
    """
    torch.manual_seed(0)
    model = tiny_model()
    src = torch.randint(1, 50, (2, 9))
    tgt = torch.randint(1, 50, (2, 6))

    with torch.no_grad():
        baseline = model(src, tgt)
        altered_src = src.clone()
        altered_src[:, -1] = (altered_src[:, -1] + 11) % 49 + 1
        after = model(altered_src, tgt)

    assert not torch.allclose(baseline[:, 0], after[:, 0], rtol=1e-5, atol=1e-6), (
        "the last source token did not affect the first target logit, so "
        "cross-attention is being causally masked"
    )


# --- Masks reach the right attention calls ----------------------------------


def test_cross_attention_uses_the_source_mask() -> None:
    """Padded SOURCE positions cannot influence any output.

    Why it matters: the classic wiring bug is handing the target mask to
    cross-attention. With L_tgt != L_src that mask cannot even broadcast correctly,
    but with square inputs it silently does -- which is why this test uses
    L_src = 9, L_tgt = 6.

    The mask is built ONCE and passed explicitly to both calls. That is the whole
    point: letting ``forward`` rebuild it from the altered ids would change the mask
    along with the content, and the output would differ for a legitimate reason. With
    the mask held fixed, the content at excluded key positions must not reach any
    logit -- bitwise, since those keys are removed before the softmax.
    """
    torch.manual_seed(0)
    model = tiny_model()
    src = torch.randint(1, 50, (2, 9))
    src[:, 6:] = PAD  # last three source positions are padding
    tgt = torch.randint(1, 50, (2, 6))

    src_mask = padding_mask(src, PAD)  # fixed for both calls

    with torch.no_grad():
        baseline = model(src, tgt, src_mask=src_mask)
        altered = src.clone()
        altered[:, 6:] = torch.randint(1, 50, (2, 3))  # junk under the pad mask
        after = model(altered, tgt, src_mask=src_mask)

    assert torch.equal(baseline, after), (
        "content at masked-out source positions changed the output: the source "
        "padding mask is not reaching both the encoder and cross-attention"
    )


def test_source_padding_does_not_affect_the_encoder_memory() -> None:
    """Real source positions encode identically regardless of trailing padding.

    Why it matters: isolates the encoder half of the claim above. If a padded key
    leaked into self-attention, every downstream representation would depend on how
    much padding the batch happened to carry -- so the same sentence would encode
    differently in two different batches.
    """
    torch.manual_seed(0)
    model = tiny_model()
    sentence = torch.randint(1, 50, (1, 5))

    short = sentence
    padded = torch.cat([sentence, torch.full((1, 4), PAD)], dim=1)

    with torch.no_grad():
        memory_short = model.encode(short)
        memory_padded = model.encode(padded)

    assert_close(
        memory_padded[:, :5],
        memory_short,
        "trailing padding changed the encoding of the real tokens",
    )


def test_explicit_masks_match_the_masks_built_from_pad_id() -> None:
    """Passing masks explicitly reproduces the automatic path exactly.

    Why it matters: inference (M7) and the training loop (M6) will supply masks
    themselves. The two paths must agree, or a bug appears only in one of them.
    """
    torch.manual_seed(0)
    model = tiny_model()
    src = torch.randint(1, 50, (2, 9))
    src[:, 7:] = PAD
    tgt = torch.randint(1, 50, (2, 6))
    tgt[:, 5:] = PAD

    from transformer.modules.masking import decoder_self_attention_mask

    with torch.no_grad():
        automatic = model(src, tgt)
        explicit = model(
            src,
            tgt,
            src_mask=padding_mask(src, PAD),
            tgt_mask=decoder_self_attention_mask(tgt, PAD),
        )

    assert torch.equal(automatic, explicit), "explicit and automatic masks disagree"


# --- The forward contract ---------------------------------------------------


def test_logits_are_aligned_with_the_decoder_input() -> None:
    """Output length equals decoder-input length; the model does no shifting.

    Why it matters: the contract stated in the module docstring. The teacher-forcing
    shift belongs to the data pipeline (M5), and a model that shifted internally
    would double-shift once the pipeline does its job -- producing a loss that
    trains, slowly, toward the wrong target.
    """
    model = tiny_model()
    src = torch.randint(1, 50, (3, 9))
    tgt = torch.randint(1, 50, (3, 6))

    with torch.no_grad():
        logits = model(src, tgt)

    assert logits.shape == (3, 6, 50), f"expected (3, 6, 50) logits, got {tuple(logits.shape)}"


def test_encode_then_decode_equals_forward() -> None:
    """``forward`` is exactly the composition of its two public halves.

    Why it matters: M7 drives ``encode`` once and ``decode`` repeatedly. If the
    composition differed from ``forward`` -- a mask built differently, a dropout
    applied twice -- greedy decoding would disagree with training and the bug would
    surface as poor BLEU rather than as an error.
    """
    torch.manual_seed(0)
    model = tiny_model()
    src = torch.randint(1, 50, (2, 9))
    src[:, 7:] = PAD
    tgt = torch.randint(1, 50, (2, 6))

    with torch.no_grad():
        combined = model(src, tgt)

        src_mask = padding_mask(src, PAD)
        memory = model.encode(src, src_mask)
        hidden = model.decode(tgt, memory, memory_mask=src_mask)
        staged = model.output_projection(hidden)

    assert torch.equal(combined, staged), "forward is not encode-then-decode"


def test_logits_are_unnormalised() -> None:
    """The model returns raw logits, not probabilities.

    Why it matters: the label-smoothing loss (M4) fuses the log-softmax for
    stability. A model that softmaxed internally would make that loss subtly wrong.
    """
    model = tiny_model()
    with torch.no_grad():
        logits = model(torch.randint(1, 50, (2, 7)), torch.randint(1, 50, (2, 5)))

    assert (logits < 0).any(), "no negative logits: something normalised the output"
    sums = logits.exp().sum(dim=-1)
    assert not torch.allclose(sums, torch.ones_like(sums), atol=1e-2), (
        "exponentials sum to 1: a softmax has been applied inside the model"
    )


def test_batch_elements_are_independent() -> None:
    """One example's tokens cannot affect another's logits.

    Why it matters: catches any accidental reduction over the batch axis. Checked
    bitwise by running an example alone and inside a batch.
    """
    torch.manual_seed(0)
    model = tiny_model()
    src = torch.randint(1, 50, (4, 9))
    tgt = torch.randint(1, 50, (4, 6))

    with torch.no_grad():
        batched = model(src, tgt)
        alone = model(src[1:2], tgt[1:2])

    assert_close(alone[0], batched[1], "batch elements are not independent")


# --- Parameter accounting ---------------------------------------------------


def test_base_config_parameter_count_matches_the_closed_form() -> None:
    """The base model has exactly 63,082,496 parameters.

    Why it matters: this is the structural verification of the architecture that
    ``configs/base.yaml`` promises, and it is sharp. A missing LayerNorm, an untied
    embedding, a shared layer stack, a dropped bias, a learned positional table --
    each changes this number, and the closed form is derived from the paper rather
    than read off the implementation.
    """
    model = Transformer.from_config(load_config(CONFIG_DIR / "base.yaml"))

    assert model.count_parameters() == BASE_TOTAL, (
        f"expected {BASE_TOTAL:,} parameters, got {model.count_parameters():,}"
    )
    assert BASE_TOTAL == 63_082_496, "the closed form itself changed; check the derivation"


def test_base_config_parameter_count_is_close_to_the_published_figure() -> None:
    """63.1M is within 5% of the paper's reported 65M -- and not equal to it.

    Why it matters: Table 3 reports 65 x 10^6 for the base model. The exact count for
    the architecture as specified is 63.08M, about 3% low, and the gap does not close
    under any reading this project could find (the sinusoidal table is parameter-free,
    biases are counted, and untying any embedding use overshoots by 18.9M). The
    discrepancy is recorded in docs/deviations.md as an unexplained residual.

    This test deliberately asserts the weaker, honest claim. The exact count is
    pinned by the closed-form test above; loosening THAT to make 65M pass would throw
    away the only sharp structural check in the file.
    """
    model = Transformer.from_config(load_config(CONFIG_DIR / "base.yaml"))
    published = 65_000_000

    ratio = model.count_parameters() / published
    assert 0.95 < ratio < 1.05, (
        f"parameter count {model.count_parameters():,} is {ratio:.3f}x the published "
        f"{published:,}, outside the 5% band -- the architecture has drifted"
    )


def test_parameter_breakdown_sums_to_the_total() -> None:
    """The per-component accounting is exhaustive and double-counts nothing."""
    model = Transformer.from_config(load_config(CONFIG_DIR / "base.yaml"))

    breakdown = model.parameter_breakdown()
    assert sum(breakdown.values()) == model.count_parameters()
    assert breakdown["embeddings"] == BASE_EMBEDDING
    assert breakdown["encoder"] == 6 * BASE_ENCODER_LAYER
    assert breakdown["decoder"] == 6 * BASE_DECODER_LAYER


def test_sinusoidal_encoding_contributes_no_parameters() -> None:
    """Positional encoding is free in the published configuration.

    Why it matters: part of why the count lands where it does, and the quantitative
    cost of the Table 3 row E ablation -- the learned variant adds
    ``2 * max_seq_len * d_model`` (one table per stack).
    """
    config = load_config(CONFIG_DIR / "base.yaml")
    sinusoidal = Transformer.from_config(config)
    assert sinusoidal.parameter_breakdown()["positional"] == 0

    config.model.pos_encoding = "learned"
    learned = Transformer.from_config(config)
    expected = 2 * config.model.max_seq_len * config.model.d_model
    assert learned.count_parameters() - sinusoidal.count_parameters() == expected


def test_tying_saves_exactly_two_embedding_matrices() -> None:
    """Untying costs ``2 * vocab_size * d_model`` more parameters.

    Why it matters: quantifies sec. 3.4. At the base config that is 37.9M on a 63.1M
    model -- tying is the difference between the embeddings being a third of the
    model and being most of it.
    """
    config = load_config(CONFIG_DIR / "base.yaml")
    tied = Transformer.from_config(config)

    config.model.share_embeddings = False
    untied = Transformer.from_config(config)

    expected = 2 * config.model.vocab_size * config.model.d_model
    assert untied.count_parameters() - tied.count_parameters() == expected


def test_tied_model_shares_one_matrix_three_ways() -> None:
    """Source embedding, target embedding and output projection are one Parameter.

    Why it matters: object identity, not equal values. Copies would pass a value
    check and then diverge on the first optimiser step.
    """
    model = tiny_model(share_embeddings=True)

    assert model.src_embedding is model.tgt_embedding
    assert model.output_projection.weight is model.src_embedding.weight


def test_untied_model_keeps_three_separate_matrices() -> None:
    model = tiny_model(share_embeddings=False)

    assert model.src_embedding is not model.tgt_embedding
    assert model.output_projection.weight is not model.src_embedding.weight
    assert model.output_projection.weight is not model.tgt_embedding.weight


def test_layers_are_structurally_identical_but_not_weight_shared() -> None:
    """"N identical layers" means identical in form, with independent weights.

    Why it matters: sharing weights across depth is a real architecture (Universal
    Transformer, ALBERT) and would cut the stack's parameters by a factor of N while
    leaving every shape and every forward pass working. The parameter count would
    then be ~13M instead of 63M, so this is pinned by identity, not just by count.
    """
    model = tiny_model(n_encoder_layers=3, n_decoder_layers=3)

    first, second = model.encoder.layers[0], model.encoder.layers[1]
    assert first is not second
    assert first.self_attention.w_q.weight is not second.self_attention.w_q.weight
    assert not torch.equal(first.self_attention.w_q.weight, second.self_attention.w_q.weight), (
        "two layers initialised to identical weights, which suggests shared state"
    )


@pytest.mark.parametrize("n_layers", [1, 2, 4])
def test_parameter_count_scales_linearly_with_depth(n_layers: int) -> None:
    """Depth multiplies the stack's parameters, confirming no sharing."""
    one = tiny_model(n_encoder_layers=1, n_decoder_layers=1)
    many = tiny_model(n_encoder_layers=n_layers, n_decoder_layers=n_layers)

    embedding_only = one.src_embedding.weight.numel()
    per_layer = one.count_parameters() - embedding_only
    assert many.count_parameters() - embedding_only == n_layers * per_layer


# --- Normalisation placement ------------------------------------------------


def test_final_norm_exists_only_for_prenorm() -> None:
    """Post-norm ends with a LayerNorm already; pre-norm needs one added.

    Why it matters: a pre-norm stack's last operation is a residual add, so without a
    final norm the unnormalised residual stream feeds straight into the output
    projection. Omitting it is a real bug; adding it to post-norm would be an
    undeclared deviation from Figure 1.
    """
    post = tiny_model(norm_position="post")
    assert post.encoder.final_norm is None
    assert post.decoder.final_norm is None

    pre = tiny_model(norm_position="pre")
    assert pre.encoder.final_norm is not None
    assert pre.decoder.final_norm is not None

    d_model = 32
    assert pre.count_parameters() - post.count_parameters() == 2 * 2 * d_model


def test_both_norm_positions_produce_finite_output() -> None:
    for position in ("post", "pre"):
        model = tiny_model(norm_position=position)
        with torch.no_grad():
            logits = model(torch.randint(1, 50, (2, 7)), torch.randint(1, 50, (2, 5)))
        assert torch.isfinite(logits).all(), f"{position}-norm produced non-finite logits"


def test_the_two_norm_positions_are_different_models() -> None:
    """Guards against ``norm_position`` silently becoming a no-op."""
    torch.manual_seed(0)
    post = tiny_model(norm_position="post")
    torch.manual_seed(0)
    pre = tiny_model(norm_position="pre")

    src = torch.randint(1, 50, (2, 7))
    tgt = torch.randint(1, 50, (2, 5))
    with torch.no_grad():
        assert not torch.allclose(post(src, tgt), pre(src, tgt), rtol=1e-3, atol=1e-3), (
            "post-norm and pre-norm produced the same logits"
        )


# --- Gradients --------------------------------------------------------------


def test_every_parameter_receives_gradient() -> None:
    """No parameter is orphaned from the computation graph.

    Why it matters: a sublayer that was constructed but never called -- easy to do
    when wiring three decoder sublayers -- shows up here and nowhere else. Its
    forward pass would still be correct, just missing a component the parameter count
    claims is present.
    """
    model = tiny_model()
    model.train()
    src = torch.randint(1, 50, (2, 7))
    tgt = torch.randint(1, 50, (2, 5))

    model(src, tgt).sum().backward()

    missing = [name for name, p in model.named_parameters() if p.grad is None]
    assert not missing, f"these parameters received no gradient: {missing}"

    dead = [
        name
        for name, p in model.named_parameters()
        # The padding row is excluded from updates by design.
        if p.grad is not None and p.grad.abs().sum() == 0 and "embedding" not in name
    ]
    assert not dead, f"these parameters received only zero gradient: {dead}"


def test_gradient_reaches_the_source_embedding_through_cross_attention() -> None:
    """Source tokens influence the loss only via cross-attention; check they do.

    Why it matters: if cross-attention were mis-wired to attend over the target
    instead of the memory, the model would still run and the encoder would simply
    become dead weight -- receiving no gradient at all. That is a silent, severe bug.
    """
    model = tiny_model(share_embeddings=False)
    model.train()

    model(torch.randint(1, 50, (2, 7)), torch.randint(1, 50, (2, 5))).sum().backward()

    encoder_grad = sum(
        p.grad.abs().sum().item() for p in model.encoder.parameters() if p.grad is not None
    )
    assert encoder_grad > 0, (
        "the encoder received no gradient, so its output is not reaching the loss: "
        "cross-attention is not attending over the encoder memory"
    )


# --- Config construction ----------------------------------------------------


@pytest.mark.parametrize(
    "config_name", ["base.yaml", "big.yaml", "tiny_debug.yaml", "multi30k_small.yaml"]
)
def test_every_config_builds_a_model(config_name: str) -> None:
    """All four shipped configs construct, and the geometry survives the trip.

    Why it matters: an experiment in this project is (git SHA, config file), so a
    config that cannot build is a dead experiment. Checked for all four rather than
    just the one under active use.
    """
    config = load_config(CONFIG_DIR / config_name)
    model = Transformer.from_config(config)

    assert model.d_model == config.model.d_model
    assert model.n_heads == config.model.n_heads
    assert len(model.encoder.layers) == config.model.n_encoder_layers
    assert len(model.decoder.layers) == config.model.n_decoder_layers


def test_tiny_debug_config_runs_a_forward_pass() -> None:
    """The CPU config completes a forward pass with finite output.

    Why it matters: ``tiny_debug.yaml`` exists to make the overfit smoke test (M4)
    and these tests fast. If it cannot run, the fast path is gone.
    """
    config = load_config(CONFIG_DIR / "tiny_debug.yaml")
    model = Transformer.from_config(config).eval()

    vocab = config.model.vocab_size
    with torch.no_grad():
        logits = model(torch.randint(1, vocab, (2, 8)), torch.randint(1, vocab, (2, 6)))

    assert logits.shape == (2, 6, vocab)
    assert torch.isfinite(logits).all()


def test_multi30k_small_is_the_documented_size() -> None:
    """The primary run's config is ~8.1M parameters.

    Why it matters: deviation D1/D2 justify the reduced config by Colab's budget.
    Pinning the number keeps "small" from drifting upward unnoticed.
    """
    model = Transformer.from_config(load_config(CONFIG_DIR / "multi30k_small.yaml"))

    total = model.count_parameters()
    assert 7_000_000 < total < 9_500_000, f"multi30k_small is {total:,} parameters"


# --- Dropout and modes ------------------------------------------------------


def test_eval_mode_is_deterministic_and_train_mode_is_not() -> None:
    """Dropout is wired into the model and respects ``train()``/``eval()``."""
    torch.manual_seed(0)
    model = Transformer(
        vocab_size=50, d_model=32, n_heads=4, n_encoder_layers=2, n_decoder_layers=2,
        d_ff=64, max_seq_len=32, dropout=0.3, attention_dropout=0.3, pad_id=PAD,
    )
    src = torch.randint(1, 50, (2, 7))
    tgt = torch.randint(1, 50, (2, 5))

    model.eval()
    with torch.no_grad():
        assert torch.equal(model(src, tgt), model(src, tgt)), "eval mode is not deterministic"

    model.train()
    assert not torch.allclose(model(src, tgt), model(src, tgt)), "dropout is not active in training"


# --- Validation -------------------------------------------------------------


def test_rejects_non_2d_token_ids() -> None:
    model = tiny_model()
    with pytest.raises(ValueError, match="2-D"):
        model(torch.randint(1, 50, (2, 7, 3)), torch.randint(1, 50, (2, 5)))


def test_rejects_mismatched_batch_sizes() -> None:
    model = tiny_model()
    with pytest.raises(ValueError, match="batch size mismatch"):
        model(torch.randint(1, 50, (3, 7)), torch.randint(1, 50, (2, 5)))


def test_rejects_unknown_pos_encoding() -> None:
    with pytest.raises(ValueError, match="pos_encoding must be"):
        tiny_model(pos_encoding="rotary")


def test_rejects_sequences_longer_than_max_seq_len() -> None:
    """The positional table has no row past ``max_seq_len``."""
    model = tiny_model(max_seq_len=8)
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        model(torch.randint(1, 50, (2, 9)), torch.randint(1, 50, (2, 5)))


@pytest.mark.parametrize("n_layers", [0, -1])
def test_rejects_nonpositive_depth(n_layers: int) -> None:
    with pytest.raises(ValueError, match="n_layers must be positive"):
        tiny_model(n_encoder_layers=n_layers)


def test_decoder_input_longer_than_source_is_allowed() -> None:
    """L_tgt may exceed L_src: the two sequences are independent lengths.

    Why it matters: translation changes length, and beam search (M7) grows the target
    past the source routinely. A mask built with the wrong length would fail here.
    """
    model = tiny_model()
    with torch.no_grad():
        logits = model(torch.randint(1, 50, (2, 3)), torch.randint(1, 50, (2, 12)))

    assert logits.shape == (2, 12, 50)


def test_causal_mask_shape_broadcasts_against_the_decoder() -> None:
    """A bare ``(1, 1, L, L)`` causal mask works as a target mask.

    Why it matters: M7 decodes without padding, so it will pass exactly this. Checked
    against the padding-free automatic path, which must agree when no token is pad.
    """
    model = tiny_model()
    src = torch.randint(1, 50, (2, 9))
    tgt = torch.randint(1, 50, (2, 6))

    with torch.no_grad():
        explicit = model(src, tgt, tgt_mask=causal_mask(6))
        automatic = model(src, tgt)

    assert torch.equal(explicit, automatic), (
        "a bare causal mask disagrees with the automatic mask on pad-free input"
    )
