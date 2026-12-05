# Testing strategy

## The rule

**Every research component must have at least one independent mathematical
validation test. A shape assertion is not evidence.**

A shape test passes on a wrong implementation. `softmax(QK^T/d_k)V` — dividing by
`d_k` instead of `sqrt(d_k)` — returns a tensor of exactly the right shape, trains
to a loss that decreases, and is wrong. So each component is paired with a property
that is derivable on paper: a closed form, a conservation law, an invariance, a
gradient path, or an identity against an independently written reference.

A component is not "done" until its property test is green.

## Three categories of assertion

Floating-point comparison discipline matters as much as the properties themselves.
A test that asserts bitwise equality on a matmul result passes on one machine and
fails on another, because BLAS summation order varies with shape, thread count and
backend. Every assertion in this project declares which category it belongs to.

| Category | Helper | When it applies |
|---|---|---|
| **Tolerance-based** | `assert_close` | Algebraic identities computed in floating point. Compared at dtype-appropriate `rtol`/`atol` (fp32: 1e-5 / 1e-6, fp64: 1e-10 / 1e-12). This is the default and covers most tests. |
| **Structurally exact** | `assert_structurally_zero`, integer `==` | Values exact by *construction*, not by cancellation: a softmax weight on a masked logit underflows to exactly `0.0`; `masked_fill` blocks gradient to exactly `0.0`; parameter counts are integers. Here exactness is stronger than tolerance — it asserts *no* leakage rather than *little* leakage. |
| **Statistical** | `@pytest.mark.statistical` | Properties holding in distribution, e.g. logit variance. Requires a fixed seed, a stated sample size, and a stated tolerance. Marked so they can be excluded or re-run across seeds. |

Helpers and the tolerance table live in `tests/conftest.py`.

## Corrections applied to the original matrix

Five claims in the first draft of this matrix were mathematically wrong or
imprecise. Recording them here because the reasoning is part of the project's value.

### 1. LayerNorm affine invariance is only exact as `eps -> 0`

The draft asserted `LN(a*x + b) == LN(x)` for scalar `a > 0`. That is false for the
actual implementation, because `eps` sits inside the square root:

```
LN(a*x) uses  sqrt(a^2 * sigma^2 + eps)
a * LN(x) uses  a * sqrt(sigma^2 + eps) = sqrt(a^2*sigma^2 + a^2*eps)
```

These differ unless `a = 1` or `eps = 0`. The discrepancy grows as `a` shrinks,
since `eps` then dominates the variance term.

**Revised (M2):** two separate tests. (a) With `eps = 0`, assert exact scale
invariance to fp64 tolerance. (b) With the production `eps`, assert the deviation is
bounded — invariance holds to within `O(eps / sigma^2)` — using inputs whose
variance is well away from `eps`. Claiming unconditional invariance would have been
a test that either failed or silently needed a tolerance wide enough to hide real
bugs.

### 2. Beam search does **not** guarantee a better log-probability than greedy

The draft asserted `score(beam=4) >= score(greedy)`. This is false. Beam search is
a heuristic, not an optimisation guarantee. The greedy path can be pruned: greedy
extends the single best prefix at each step, but at step `t` that prefix's
continuation may fall outside the global top-`k` because some other beam member has
`k` continuations that all score higher. Once pruned, the greedy sequence is
unreachable and beam search can return a strictly worse total log-probability. A
length penalty makes it worse still, since it reorders candidates by a criterion
that is not total log-probability at all.

**Revised (M7):** the assertion is dropped. What survives is the exact and true
statement `beam_size=1` is token-identical to greedy decoding, plus the optimality
tests below.

### 3. Exhaustive beam-search optimality needs a full-width beam

The draft proposed brute-forcing all `3^4 = 81` sequences on a toy model and
asserting beam search finds the optimum with `beam=4`. Invalid for the same reason
as (2): a width-4 beam over an 81-sequence space is not exhaustive and is not
guaranteed to find the argmax.

**Revised (M7):** three tests, each valid on its own terms.

- **Optimality with a full-width beam.** With `beam_size >= V^L`, beam search
  degenerates to exhaustive breadth-first search and *provably* returns the argmax.
  Assert it equals the brute-force optimum computed by enumerating all sequences.
- **Soundness with a narrow beam.** With `beam_size=4`, assert the returned score is
  `<=` the brute-force optimum and that the returned sequence is one the model can
  actually produce with that score. Beam search may be suboptimal; it may never be
  *wrong* about the score of what it returns, nor exceed the true maximum.
- **Monotone improvement in expectation.** Across many random toy models, a wider
  beam must find the optimum at least as often as a narrower one. A distributional
  claim, marked `statistical` — not a per-instance guarantee.

### 4. Tokenizer round-trip is only lossless up to normalization

The draft asserted `decode(encode(s)) == s`. False for any real tokenizer. BPE
pipelines apply a normalizer (NFKC, whitespace stripping, optionally lowercasing)
before segmentation, and that step is deliberately not invertible.

**Revised (M5):** state the guarantee at the right level.

- `decode(encode(s)) == normalize(s)` — decoding recovers the *normalized* text.
- `normalize(normalize(s)) == normalize(s)` — normalization is idempotent, so the
  round-trip is stable under repetition.
- `encode(decode(ids)) == ids` for any `ids` the tokenizer itself produced — the
  token-level round-trip, which *is* exact and is the stronger property.
- Special tokens survive: `<bos>`/`<eos>`/`<pad>` map to their reserved ids and back.

The normalizer in use is recorded in `docs/deviations.md`, since what counts as
"lossless" depends on it.

### 5. Tolerances everywhere, not bitwise equality

Applied globally — see the table above. Bitwise comparison is used only for
integer-valued quantities, structural zeros, and RNG reproducibility (where
`torch.equal` is the correct assertion because identical seeds must give identical
bits).

## Current status (M0 - M3)

345 tests passing. Components covered so far:

| Component | Property | Category |
|---|---|---|
| `scaled_dot_product_attention` | Scaled logit std ~= 1 with unit-variance Q, K | statistical |
| | Unscaled logit std ~= `sqrt(d_k)` (the failure mode) | statistical |
| | Scaling reduces softmax peakedness | statistical |
| | Default scale is exactly `1/sqrt(d_k)` | tolerance |
| | Weight rows sum to 1 | tolerance |
| | Weights are non-negative | exact |
| | `Attention(Q,K,I) == softmax(QK^T/sqrt(d_k))` | tolerance |
| | Identical keys give uniform weights and `mean(V)` | tolerance |
| | Hand-computed 1-query/2-key arithmetic | tolerance |
| | Invariant to joint permutation of K and V | tolerance |
| | Masked keys get weight exactly `0.0` | **exact** |
| | Masking renormalizes surviving weights to sum 1 | tolerance |
| | Masking position `j` == deleting position `j` | tolerance |
| | No gradient path from input `j>i` to output `i` (full Jacobian) | **exact** |
| | Future-token perturbation leaves prefix outputs unchanged | tolerance |
| | Fully-masked row stays finite (no NaN) | tolerance |
| | Fill value is finite and very negative | exact |
| | Analytic gradients match finite differences | `gradcheck` |
| | ... also with a causal mask | `gradcheck` |
| | Shape contract incl. asymmetric cross-attention | exact |
| `MultiHeadAttention` | Equals an explicit per-head loop over sliced weights | tolerance |
| | ... also under a causal mask | tolerance |
| | `h=1` reduces to plain attention | tolerance |
| | Zeroing head `i` in `W^O` removes exactly its contribution | tolerance |
| | Param count `== 4*(d_model^2 + d_model)` | **exact** |
| | Param count independent of `h` | **exact** |
| | Causal prefix consistency | tolerance |
| | Per-head weight rows sum to 1 | tolerance |
| | Dropout active in train, inert in eval | tolerance |
| | All four projections receive gradient | exact |
| `masking` | Polarity: True means attend | exact |
| | Pad mask shape broadcasts over heads and queries | exact |
| | Causal mask is lower-triangular (index comparison) | exact |
| | Diagonal always True (self-attention permitted) | exact |
| | Row `i` permits exactly `i+1` keys | exact |
| | Composition is AND, not OR | exact |
| | Float masks rejected | raises |
| | Decoder mask never permits a pad key | exact |
| Project constraint | No built-in attention: AST scan of attribute access | static |
| | No built-in attention: AST scan of imports | static |
| | Only whitelisted `nn` layers used | static |
| | Live module tree contains only primitives | runtime |
| | Output matches a softmax rebuilt from `exp` and manual sums | tolerance |
| `config` | All shipped configs load and validate | exact |
| | `base.yaml` matches Table 3 "base" exactly | exact |
| | `big.yaml` matches Table 3 "big", `d_k` still 64 | exact |
| | `extends` inherits and does not mutate the parent | exact |
| | Unknown/misspelled keys rejected | raises |
| `seeding` | Same seed reproduces tensors bitwise | bitwise |
| | Python, NumPy and torch RNGs all covered | bitwise |
| | `auto` device falls back to CPU | exact |

| `LayerNorm` | Forward matches `nn.LayerNorm`, 1-4 leading dims | tolerance |
| | Backward matches `nn.LayerNorm` (input, gamma, beta) | tolerance |
| | Analytic gradients match finite differences | `gradcheck` |
| | Variance is biased (`/d`), and the unbiased form is excluded | tolerance |
| | Output has mean 0, variance 1 per position (as `eps -> 0`) | tolerance |
| | Perturbing one position leaves others unchanged | **exact** |
| | `LN(x + c) == LN(x)` | tolerance |
| | `LN(a*x) == LN(x)` for `a > 0` (as `eps -> 0`) | tolerance |
| | `LN(-x) == -LN(x)`: invariance is to positive scaling only | tolerance |
| | Constant input gives zeros, not NaN (what `eps` is for) | tolerance |
| | Affine params applied elementwise; `2*d_model` of them | exact |
| `SublayerConnection` | Pre-norm + zero sublayer is the exact identity | **exact** |
| | Post-norm + zero sublayer is `LayerNorm(x)` | tolerance |
| | Post-norm matches `LayerNorm(x + Sublayer(x))` | tolerance |
| | Pre-norm matches `x + Sublayer(LayerNorm(x))` | tolerance |
| | The two wirings are not the same function | tolerance |
| | Residual path carries gradient with a dead branch | exact |
| | Analytic gradients match finite differences, both wirings | `gradcheck` |
| `positional` | Table matches the closed form, evaluated scalar-wise | tolerance |
| | `PE(0)` is exactly `[0, 1, 0, 1, ...]` | **exact** |
| | Frequencies are a geometric progression; fastest `w = 1` | tolerance |
| | `\|\|PE(pos)\|\| == sqrt(d_model/2)` for all pos | tolerance |
| | `<PE(pos), PE(pos+k)>` depends only on `k` | tolerance |
| | `PE(pos+k) == R(k) PE(pos)` for `R(k)` built from `k` alone | tolerance |
| | Shifting a window preserves the whole Gram matrix (isometry) | tolerance |
| | Similarity decreases over the first few offsets | exact |
| | Extending `max_seq_len` does not change existing rows | **exact** |
| | Table is a non-persistent buffer, contributes no parameters | exact |
| | Odd `d_model` and over-long sequences rejected | raises |
| | Learned variant: gradient only at used positions | **exact** |
| | Learned variant cannot extrapolate | raises |
| `PositionwiseFeedForward` | Matches `max(0, xW1+b1)W2+b2` recomputed from the weights | tolerance |
| | Affine where no pre-activation is clipped | tolerance |
| | Positively homogeneous at zero bias (and why that is not a bug) | tolerance |
| | Not odd and not additive, so genuinely non-linear | tolerance |
| | Perturbing one position leaves others unchanged | **exact** |
| | Permutation equivariant | tolerance |
| | Same map at every position; leading dims inert | tolerance |
| | Clipped units contribute exactly zero | **exact** |
| | Permanently dead unit receives exactly zero gradient | **exact** |
| | Param count `== 2*d_model*d_ff + d_ff + d_model` | **exact** |
| | Analytic gradients match finite differences (away from the kink) | `gradcheck` |
| `TokenEmbedding` | Output `== weight[idx] * sqrt(d_model)` | **exact** |
| | Scale is `sqrt(d_model)`, not another power | tolerance |
| | Scaled norm comparable to the positional norm | statistical |
| | Init std `~ 1/sqrt(d_model)`, not `nn.Embedding`'s default | statistical |
| | Pad row is exactly zero and receives no gradient | **exact** |
| | Gradient reaches only the rows looked up | **exact** |
| | Repeated token accumulates gradient per occurrence | tolerance |
| | Out-of-range ids rejected | raises |
| `TiedOutputProjection` | Shares the `Parameter` object, by identity and `data_ptr` | exact |
| | Tied pair counts one matrix, not two | **exact** |
| | Gradient equals the sum over all three tied paths | tolerance |
| | Does **not** apply the `sqrt(d_model)` scale | tolerance |
| | `logit[v] == <hidden, weight[v]>`, checked per token | tolerance |
| | An embedding row scores itself highest | exact |
| | Returns raw logits, not probabilities | exact |
| `Transformer` | Future target tokens cannot affect earlier logits | **exact** |
| | ... and that test fails without the causal mask (its own control) | exact |
| | Cross-attention is **not** causally masked | tolerance |
| | Masked source content cannot reach any logit (`L_tgt != L_src`) | **exact** |
| | Trailing source padding does not change the encoding | tolerance |
| | Explicit masks match the masks built from `pad_id` | **exact** |
| | Logits align position-for-position with the decoder input | exact |
| | `forward` equals `encode` then `decode` | **exact** |
| | Batch elements are independent | tolerance |
| | Base param count `== 63,082,496` (closed form; see finding F1) | **exact** |
| | ... and within 5% of the published 65M (the weaker claim) | exact |
| | Sinusoidal encoding adds 0 parameters; learned adds `2*L*d` | **exact** |
| | Untying costs exactly `2*vocab*d_model` | **exact** |
| | Layers are independent, not weight-shared; count scales with `N` | exact |
| | Final norm exists only for pre-norm | exact |
| | Every parameter receives non-zero gradient | exact |
| | Encoder receives gradient, so cross-attention reaches memory | exact |
| | All four shipped configs build a model | exact |
| | Over-long sequences and bad shapes rejected | raises |

## Deferred to later milestones

Properties already designed but not yet implementable, listed so they are not lost:

- **Label smoothing** (M4): `eps=0` reduces exactly to `F.cross_entropy`; loss
  minimized at the smoothed distribution, not one-hot; pad positions contribute zero.
- **Noam schedule** (M4): closed-form match; peak exactly at `step == warmup`.
- **Tokenizer** (M5): round-trip per correction 4 above.
- **Beam search / KV cache** (M7): per corrections 2 and 3 above; cache equals full
  recompute.
