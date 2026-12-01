# Deviations from the original paper

Living document, per requirement 10. Every departure from Vaswani et al. (2017) is
recorded here with its justification and, where applicable, its measured impact.

Status key: **planned** (agreed, not yet implemented) · **active** (in the code now)
· **n/a** (no longer applicable).

---

## Scope and compute

### D1 — Multi30k instead of WMT14 as the primary corpus · planned

The paper trains on WMT14 EN-DE (4.5M sentence pairs) for 100k steps: ~12 hours on
8× P100, i.e. roughly **96 GPU-hours**. This project has a free Colab T4 with ~4h
sessions and no allocation guarantee. Full reproduction is not reachable.

Primary run is Multi30k (~29k EN-DE pairs), which converges in 1–2 hours.

**Consequence:** reported BLEU is not comparable to the paper's 27.3. The
reproduction validates *architectural correctness*, not the headline number. Results
will be labelled a scaled reproduction, never presented as matching the paper.

An IWSLT14 or WMT14-subset run is an optional M9 once M0–M8 are complete.

### D2 — Reduced architecture for the primary run · planned

`configs/multi30k_small.yaml`: `d_model` 512→256, `h` 8→4, `N` 6→3, `d_ff` 2048→1024.

65M parameters on 29k sentence pairs overfits severely, and the reduction keeps GPU
memory low (requirement 9).

`d_k = 256/4 = 64` is **unchanged** from the paper, deliberately: the
`1/sqrt(d_k)` behaviour under test is numerically identical to the paper's.

The exact paper configuration remains in `configs/base.yaml` and is verified
structurally — M3 asserts its parameter count matches the published 65M.

### D3 — Mixed precision and gradient accumulation · planned

The paper uses fp32 across 8 GPUs with ~25000 source + 25000 target tokens per
batch. We use AMP plus 8-step gradient accumulation on one T4 to approximate the
effective batch size within memory limits (requirement 9).

**Risk handled in code:** attention logits are the most overflow-prone tensor in the
model. `scaled_dot_product_attention` computes the softmax in fp32 even when inputs
are fp16/bf16, and masks with `finfo(dtype).min` rather than a hard-coded `-1e9`
(which is not representable in fp16 and would become `-inf`). Both are active now.

---

## Architecture

### D6 — Pre-LN available behind a flag · active (config), planned (model)

Post-LN `LayerNorm(x + Sublayer(x))` is the published formulation and remains the
default (`norm_position: post`). Pre-LN `x + Sublayer(LayerNorm(x))` is selectable.

Rationale: post-LN provides no normalization on the residual trunk and therefore
*requires* learning-rate warmup to train at all (Xiong et al. 2020). Rather than
assert this, M8 measures it — post-LN vs pre-LN × warmup on/off is a planned
ablation. The flag exists so the paper's own design choice can be shown to matter.

Additive only; the default path is unchanged.

### D10 — Xavier-uniform initialization · active

The paper does not state its initialization scheme. We use Xavier/Glorot uniform on
all attention projections, which keeps forward activation variance roughly constant
across a projection — the assumption the `1/sqrt(d_k)` variance analysis makes about
its inputs.

This is a gap in the paper rather than a disagreement with it.

### D11 — Bias terms on attention projections · active

The paper specifies biases for the position-wise FFN (eq. 2 includes `b_1`, `b_2`)
but is silent on the attention projections. We default to `bias: true`, matching
common reference implementations, and expose `bias` in config so the alternative is
testable.

### D12 — `finfo(dtype).min` as the mask fill value · active

The paper says only that illegal connections are masked out. Naive implementations
use `-inf` or `-1e9`. We use `finfo(dtype).min` for two reasons documented in
`docs/math_derivations.md` §1.5: `-inf` produces NaN for a fully-masked row (which
occurs for pad queries in decoder self-attention), and `-1e9` is not representable
in fp16.

Mathematically equivalent to `-inf` for all non-degenerate rows — masked weights
still underflow to exactly `0.0`.

---

## Data and evaluation

### D4 — SacreBLEU instead of `multi-bleu.perl` · planned

The paper's BLEU comes from a specific tokenization + `multi-bleu.perl` pipeline.
Modern practice is SacreBLEU, which is tokenization-independent and reproducible.

**Consequence:** numbers shift relative to the paper, usually downward. Every
reported score will carry its full SacreBLEU signature so it is comparable to other
modern work.

### D5 — HuggingFace `tokenizers` BPE · planned

The paper uses a 37k shared BPE vocabulary (EN-DE) and 32k word-piece (EN-FR).
Byte-level reproduction of their exact vocabulary is not feasible, and vocabulary
size must scale with corpus size — 37k subwords on 29k sentences is pathological.
We train a shared BPE of ~10k merges on Multi30k.

Tokenization is not the paper's contribution. The normalizer in use will be recorded
here once chosen, because what counts as a "lossless" tokenizer round-trip depends on
it (see `docs/testing_strategy.md`, correction 4).

### D8 — Checkpoint averaging by step, not wall-clock · planned

Paper §6.1 averages the last 5 checkpoints (base) or 20 (big), written at 10-minute
intervals. Wall-clock intervals are hardware-dependent and not reproducible, so we
average the last `N` checkpoints by *step* at a fixed step interval.

Equivalent in spirit; the averaging arithmetic is unchanged.

### D9 — Shared vocabulary and 3-way weight tying as default · active (config)

Matches the paper's EN-DE setup (§3.4: input embedding, output embedding and
pre-softmax projection share one matrix, valid because the BPE vocabulary is shared
across both languages, both Latin-script).

Must be disabled for any language pair not sharing a script. Guarded by
`share_embeddings` in config.

---

## Additions not in the paper

### D7 — KV-cache incremental decoding · planned

The paper does not discuss inference efficiency. Caching keys and values across
decoding steps is standard and reduces decoding from `O(L²)` recomputation to `O(L)`.

**Risk:** a subtly wrong cache changes results silently. M7 asserts cached
incremental decoding is numerically equivalent to full recomputation. The validity
of caching rests on causal prefix consistency, which is already tested at the
attention level (`test_multihead_causal_prefix_consistency`).

### D13 — Gradient clipping available · planned

Not in the paper. Exposed as `grad_clip` in config, default `None` (off), so the
faithful path is unchanged. Available only as a stability aid if a run diverges, and
its use will be recorded per-experiment in `docs/experiments.md`.

### D14 — Test-only `scale` override on attention · active

`scaled_dot_product_attention` accepts a `scale` argument overriding `1/sqrt(d_k)`.
It exists solely so the property test can measure *unscaled* logit variance without
reimplementing the scoring step, turning the paper's footnote 4 into a measured fact.
Never used in production paths; the default is exactly `1/sqrt(d_k)` and that
default is itself asserted (`test_default_scale_equals_one_over_sqrt_dk`).

---

## Not deviations

Recorded to prevent future confusion:

- **Mask polarity.** This project uses `True = attend`; PyTorch's `nn.Transformer`
  uses `True = ignore`. An internal convention, not a departure from the paper
  (which specifies no API). Asserted in `test_padding_mask_polarity_is_true_for_real_tokens`.
- **Fused QKV projections.** Using one `Linear(d_model, d_model)` per role and
  reshaping into heads is mathematically identical to `h` separate projections, and
  is verified against an explicit per-head reference implementation.
