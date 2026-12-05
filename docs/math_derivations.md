# Mathematical derivations

Consolidated derivations for the components implemented so far. Each has a
corresponding property test; test names are given so a claim here can be traced to
the assertion that checks it.

Notation: `B` batch, `h` heads, `L_q`/`L_k` query/key length, `d_model` model width,
`d_k`/`d_v` per-head key/value width, `V` vocabulary size.

---

## 1. Scaled dot-product attention

### 1.1 Definition (paper eq. 1)

```
Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) ) V
```

with `Q ∈ R^{L_q×d_k}`, `K ∈ R^{L_k×d_k}`, `V ∈ R^{L_k×d_v}`.

Three steps:

| Step | Operation | Shape | Meaning |
|---|---|---|---|
| Score | `S = Q K^T` | `(L_q, L_k)` | `S[i,j] = <q_i, k_j>`, affinity of query `i` to key `j` |
| Normalize | `A = softmax(S / sqrt(d_k), dim=-1)` | `(L_q, L_k)` | each row a distribution over keys |
| Mix | `O = A V` | `(L_q, d_v)` | `o_i = Σ_j A[i,j] v_j` |

The third step is the conceptual core: **attention output is always a convex
combination of value vectors.** Each row of `A` is non-negative and sums to 1, so
`o_i` lies in the convex hull of the rows of `V`.

Two consequences follow directly, and both are tested:

- One head computes **one** averaging pattern per layer — one relation. This is the
  limitation multi-head attention exists to lift (§2).
- Attention is a **set** operation over key/value positions. Permuting `K` and `V`
  by the same permutation `π` leaves the output unchanged, because
  `Σ_j A[i,π(j)] v_π(j) = Σ_j A[i,j] v_j`. The model has no intrinsic notion of
  order, which is precisely why positional encoding is required (paper §3.5).
  → `test_output_is_invariant_to_joint_permutation_of_keys_and_values`

### 1.2 Why `1/sqrt(d_k)` — the variance argument

This is the most load-bearing constant in the paper. Assume the components of `q`
and `k` are independent with mean 0 and variance 1. For a single logit
`s = <q,k> = Σ_{i=1}^{d_k} q_i k_i`:

```
E[s]   = Σ_i E[q_i] E[k_i]                            = 0

Var(s) = Σ_i Var(q_i k_i)                             (independence)
       = Σ_i ( E[q_i² k_i²] − (E[q_i k_i])² )
       = Σ_i ( E[q_i²] E[k_i²] − (E[q_i] E[k_i])² )   (independence)
       = Σ_i ( 1·1 − 0 )
       = d_k
```

So `sd(s) = sqrt(d_k)`. With the paper's `d_k = 64` that is 8, meaning logits
routinely span ±24 — three standard deviations. Softmax over such logits is
effectively one-hot.

**Why saturation is fatal.** The softmax Jacobian is

```
∂A_i / ∂s_j = A_i (δ_ij − A_j)
```

As `A` approaches one-hot, every entry vanishes: for the winning index `A_i → 1`
gives `A_i(1 − A_i) → 0`, and for the rest `A_i → 0` kills the row outright. No
gradient reaches `Q` or `K`. The model cannot learn *what to attend to* — only the
value pathway still trains.

**The fix.** Dividing the logits by `sqrt(d_k)`:

```
Var( s / sqrt(d_k) ) = Var(s) / d_k = d_k / d_k = 1
```

restores unit-variance logits and keeps softmax in its responsive region.

Note this is a **fixed constant**, not a learned temperature. Nothing adapts it
during training; it is a once-and-for-all correction for the dimensionality of the
dot product.

→ `test_scaled_logits_have_unit_standard_deviation` (std ≈ 1)
→ `test_unscaled_logits_have_standard_deviation_sqrt_dk` (std ≈ 8, the failure mode)
→ `test_scaling_keeps_softmax_out_of_saturation` (peakedness strictly reduced)

### 1.3 Why dot-product rather than additive attention

Additive (Bahdanau) attention scores with a small MLP:

```
score(q, k) = v^T tanh(W_q q + W_k k)
```

Theoretical complexity is comparable, but it cannot be written as a single matrix
product. Dot-product attention is two GEMMs, which map onto hardware matrix-multiply
units. Paper §3.2.1 reports comparable quality and "much faster and more
space-efficient in practice" — but only *with* the scaling fix, which is why the
paper notes additive attention outperforms unscaled dot-product at large `d_k`.

### 1.4 Complexity, and why quadratic attention is not a regression

Paper Table 1:

| Layer type | Complexity per layer | Sequential ops | Max path length |
|---|---|---|---|
| Self-attention | `O(L² · d)` | `O(1)` | `O(1)` |
| Recurrent | `O(L · d²)` | `O(L)` | `O(L)` |
| Convolutional (kernel `k`) | `O(k · L · d²)` | `O(1)` | `O(log_k L)` |

Two readings matter:

1. **Sequential operations drop from `O(L)` to `O(1)`.** An RNN's
   `h_t = f(h_{t−1}, x_t)` cannot be parallelized across time within one example.
   Attention computes all positions simultaneously. This is the paper's actual
   contribution — not accuracy, but the removal of the sequential bottleneck.
2. **Maximum gradient path length drops from `O(L)` to `O(1)`.** Any two positions
   interact in a single layer, so gradients between distant tokens traverse one
   step instead of `L`.

The `L² d` vs `L d²` comparison favours attention whenever `L < d`. For the paper's
`d_model = 512` and typical `L ≈ 100`, self-attention is *cheaper* per layer than
the recurrent alternative, not merely more parallel.

### 1.5 Masking: why before the softmax, and why `finfo.min`

**Before the softmax.** A forbidden position must receive weight exactly 0 *and* the
surviving weights must still sum to 1. Zeroing entries of `A` after the softmax
satisfies the first requirement and breaks the second: the row would sum to
`1 − Σ_{forbidden} A[i,j] < 1`, scaling the output down by an amount that depends on
how much padding happened to land in the batch. Applying the mask to `S` instead
lets the softmax denominator renormalize automatically:

```
A[i,j] = exp(S'[i,j]) / Σ_{j'} exp(S'[i,j'])   where S'[i,j] = −∞ for forbidden j
```

The forbidden terms drop out of both numerator and denominator. Masking position `j`
then becomes *exactly* equivalent to deleting it from the sequence.

→ `test_mask_renormalises_the_surviving_weights`, `test_masking_a_key_matches_deleting_it`

**Why `finfo.min` rather than `-inf`.** Consider a row where *every* position is
forbidden — which occurs in practice for pad queries in decoder self-attention.
Softmax is computed in the numerically stable form `exp(s − max(s))`. With `-inf`
everywhere, `max(s) = -inf` and every term becomes `exp(-inf − (-inf)) = exp(nan)`.
One NaN appears, the backward pass propagates it into every parameter, and training
fails with a symptom several layers removed from its cause.

Substituting `finfo.min` — the most negative *finite* float — makes all logits in
such a row equal, so `exp(s − max(s)) = exp(0) = 1` for each and softmax returns a
uniform distribution. The output is meaningless but finite, and the loss excludes
pad positions, so it never reaches the gradient.

For a normal row, `exp(finfo.min − max) ≈ exp(−3.4e38)` underflows to **exactly**
`0.0`, so masked positions get exactly zero weight. That exactness is asserted
rather than approximated: any nonzero value, however small, would be real
information leakage.

→ `test_masked_positions_receive_exactly_zero_weight`, `test_fully_masked_row_produces_no_nan`

### 1.6 Causality

The decoder's self-attention uses a lower-triangular mask: query `i` may attend to
key `j` only if `j ≤ i` (paper §3.1). Two facts:

- **It is what makes the decoder autoregressive.** `p(y) = Π_t p(y_t | y_{<t})`
  requires position `t` to be computed without access to `y_{≥t}`.
- **It is what makes parallel training possible.** With the mask in place, all target
  positions can be computed in one forward pass (teacher forcing) while each still
  only sees its own prefix. Without it we would be back to `O(L)` sequential steps.

Formally, the required property is that for `j > i`,

```
∂ output_i / ∂ input_j = 0
```

This holds along two independent routes, which is why it is exactly zero rather than
merely small:

1. **Value route.** `o_i = Σ_j A[i,j] v_j` with `A[i,j] = 0` for `j > i`.
2. **Query/key route.** `masked_fill` passes no gradient at masked entries, so
   `∂A[i,j']/∂s[i,j] = 0` for masked `j`.

The test builds the full Jacobian by autograd and requires every future block to be
identically zero, plus a non-vacuity check that permitted directions *are* nonzero.

→ `test_causal_mask_blocks_all_gradient_from_future_positions` (gradient direction)
→ `test_causal_attention_prefix_is_unaffected_by_later_tokens` (forward direction)

Both directions are tested because they fail differently: the Jacobian proves no
*differentiable* path exists; the forward perturbation catches non-differentiable
dependence — an index, a branch on sequence content, an in-place write.

**Why this matters more than any other test in the project.** A decoder that leaks
even one position of future context still trains to a low loss and still emits
fluent output, then degrades at inference when that context genuinely does not
exist. Loss curves cannot detect it.

### 1.7 Closed forms used as tests

Three cases where the result is derivable by hand, giving assertions independent of
the implementation:

| Setup | Closed form | Reason |
|---|---|---|
| `V = I` (`d_v = L_k`) | `O = A` | mixing step `O = A V` reduces to identity |
| All keys equal | `A[i,j] = 1/L_k`, `O = mean(V)` | equal logits ⇒ uniform softmax |
| `q=[1,0]`, `k=[[1,0],[0,1]]`, `v=[[1,2],[3,4]]`, `d_k=2` | `a₀ = e^{1/√2}/(e^{1/√2}+1)`, `o = a₀v₀ + a₁v₁` | direct arithmetic |

The last is the only test that checks a *number* rather than a property, and it is
the only one that would catch an error shared between the implementation and a
property-based expectation — dividing by `d_k` instead of `sqrt(d_k)`, for instance,
preserves every invariance in §1.1 but changes this value.

→ `test_identity_values_make_output_equal_the_weight_matrix`,
`test_identical_keys_give_uniform_weights_and_mean_of_values`,
`test_matches_hand_computed_two_key_example`

---

## 2. Multi-head attention

### 2.1 Definition (paper eq. 2)

```
MultiHead(Q, K, V) = Concat(head_1, …, head_h) W^O
head_i             = Attention(Q W_i^Q, K W_i^K, V W_i^V)

W_i^Q, W_i^K ∈ R^{d_model×d_k}
W_i^V        ∈ R^{d_model×d_v}
W^O          ∈ R^{h·d_v × d_model}
```

with the paper's choice `d_k = d_v = d_model / h`.

### 2.2 Why it is free

Because `h · d_k = d_model`, the `h` query projections stacked side by side form a
single `d_model × d_model` matrix. Parameter count:

```
4 projections × (d_model² + d_model)    [W^Q, W^K, W^V, W^O, with bias]
```

independent of `h`. Total FLOPs equal single-head attention computed at full width
`d_model`: the `h` smaller matmuls of size `(L, d_k) × (d_k, L)` sum to the same work
as one `(L, d_model) × (d_model, L)` product. **Multi-head attention costs nothing
over single-head.**

This also makes the M8 head-count ablation clean: any BLEU difference between `h=1`
and `h=8` cannot be attributed to capacity, because the parameter count is identical.

→ `test_multihead_parameter_count_matches_the_algebra`,
`test_head_count_does_not_change_parameter_count`

### 2.3 Why it helps

Per §1.1, one head computes one convex combination — one relation. `h` heads in
`d_model/h`-dimensional subspaces compute `h` relations simultaneously, which the
paper visualizes in Figures 3–5 (heads specializing on syntactic dependency,
coreference, local position). Table 3 row A shows both `h=1` and excessive `h`
scoring worse than `h=8`: too few heads cannot express enough relations, too many
leave each subspace too small (`d_k` shrinks as `h` grows at fixed `d_model`).

### 2.4 Implementation: projection by reshape

Rather than `h` small `Linear` layers, one `Linear(d_model, d_model)` per role,
reshaped:

```
(B, L, d_model) --view--> (B, L, h, d_k) --transpose(1,2)--> (B, h, L, d_k)
```

This is mathematically identical to `h` independent projections — the block
structure is implicit in the reshape, with head `i` bound to rows
`[i·d_k : (i+1)·d_k]` of the fused weight. The `(B, h)` prefix is then pure batch
dimensions for `torch.matmul`, so all `B·h` attention problems are solved by one
batched call with no Python loop.

The equivalence is not assumed. `tests/test_attention.py` contains a reference
implementation that loops over heads and slices the projection matrices by hand,
sharing no code with the reshape, and asserts agreement. If the reshape bound head
`i` to the wrong rows, the reference would disagree.

→ `test_multihead_matches_explicit_per_head_reference`,
`test_multihead_matches_reference_under_a_mask`,
`test_single_head_reduces_to_plain_attention`

### 2.5 Head separability

Since `MultiHead = Concat(head_1..head_h) W^O` and `nn.Linear` computes `x W^T + b`,
head `i` enters the output **only** through columns `[i·d_v : (i+1)·d_v]` of `W^O`.
Zeroing those columns must therefore change the output by exactly

```
Δ = head_i · W^O[:, i·d_v:(i+1)·d_v]^T
```

— no more, no less. This establishes that heads are genuinely independent subspaces
rather than entangled by the reshape, and that the concatenation order matches
`W^O`'s column order. A transposed or rolled concatenation passes every shape and
sum check but fails this. It is also the mechanism the M8 head-ablation experiments
rely on.

→ `test_zeroing_a_head_in_the_output_projection_removes_exactly_its_contribution`

### 2.6 One mechanism, three roles

The architecture's three attention blocks (paper Figure 1) are the same module,
distinguished only by arguments:

| Role | Call | `L_q` vs `L_k` | Mask |
|---|---|---|---|
| Encoder self-attention | `mha(x, x, x)` | equal | source padding |
| Decoder masked self-attention | `mha(y, y, y)` | equal | target padding **and** causal |
| Encoder–decoder cross-attention | `mha(y, mem, mem)` | differ | source padding |

The asymmetric third case is where naive implementations break, since they assume a
square attention matrix. Output length follows the **query**, not the key.

→ `test_multihead_shapes_for_self_and_cross_attention`

---

## 3. Shape reference

| Tensor | Shape |
|---|---|
| token ids | `(B, L)` |
| padding mask | `(B, 1, 1, L_k)` |
| causal mask | `(1, 1, L_q, L_k)` |
| `query` after split | `(B, h, L_q, d_k)` |
| `key` after split | `(B, h, L_k, d_k)` |
| `value` after split | `(B, h, L_k, d_v)` |
| scores / weights | `(B, h, L_q, L_k)` |
| attended | `(B, h, L_q, d_v)` |
| merged | `(B, L_q, h·d_v) = (B, L_q, d_model)` |
| output | `(B, L_q, d_model)` |

Singleton axes in the masks are deliberate: a pad key is forbidden to every head and
every query, and causality depends on position alone, so those axes are genuinely
size 1 and broadcast for free.

---

## 4. Positional encoding (sec. 3.5)

### 4.1 Why it is needed at all

Attention is permutation-equivariant. For a permutation matrix `P`,

    softmax((PQ)(PK)^T / sqrt(d_k))(PV) = P · softmax(QK^T/sqrt(d_k))V

because `(PQ)(PK)^T = P (QK^T) P^T` and the row-wise softmax commutes with a
permutation of rows. So the attention block cannot distinguish a sentence from any
reordering of it. Position has to enter through the representation itself.

### 4.2 Definition

    PE(pos, 2i)   = sin(pos · w_i),      PE(pos, 2i+1) = cos(pos · w_i)
    w_i           = 1 / 10000^(2i/d_model)

Dimension pair `i` is a clock of angular frequency `w_i`. The wavelengths `2*pi/w_i`
form a geometric progression from `2*pi` to `2*pi*10000`: the fast clocks separate
adjacent positions, the slow ones carry absolute position across a long sequence.

Computed as `w_i = exp(-(2i/d_model) * ln 10000)` for stability.

### 4.3 Constant norm

    ||PE(pos)||^2 = sum_i [sin^2(pos*w_i) + cos^2(pos*w_i)] = sum_i 1 = d_model/2

by the Pythagorean identity, once per dimension pair. Every positional vector lies on
a sphere of radius `sqrt(d_model/2)`, independent of `pos`: the encoding carries
direction, not magnitude. Tested by
`test_positional_norm_is_constant_sqrt_d_model_over_two`, and the first thing to
check, because any sin/cos interleaving slip destroys it immediately.

### 4.4 Relative position is a position-independent rotation

The paper's stated motivation. By the angle-addition formulae, with `t = pos*w_i` and
`p = k*w_i`:

    [ PE(pos+k, 2i)   ]   [  cos(k*w_i)  sin(k*w_i) ] [ PE(pos, 2i)   ]
    [ PE(pos+k, 2i+1) ] = [ -sin(k*w_i)  cos(k*w_i) ] [ PE(pos, 2i+1) ]

So `PE(pos+k) = R(k) PE(pos)` with `R(k)` block-diagonal of 2x2 rotations -- and
`R(k)` does not depend on `pos`. One fixed linear map therefore implements "k tokens
back" at every absolute position, which is what makes relative attention learnable by
a linear projection inside the attention block. Tested by
`test_relative_position_is_a_pos_independent_rotation`, which builds `R(k)` from the
offset alone.

Two corollaries, both tested:

    <PE(pos), PE(pos+k)> = sum_i cos(k*w_i)        — independent of pos
    <PE(p+k), PE(q+k)>   = <PE(p), PE(q)>          — the shift is an isometry

The second is the full Gram-matrix statement; the first is its diagonal.

### 4.5 Why not least squares

Recovering `R(k)` numerically from the table with `lstsq` fails: over a short window
the slowest clock (`w ~ 1e-3` at `d_model = 8`) barely turns, so the stacked table is
near rank-deficient and the solve is numerically meaningless. The Gram-matrix form
above needs no inverse. Recorded because the ill-conditioning is not obvious, and the
resulting test failure looks exactly like an implementation bug.

### 4.6 Learned encodings (Table 3, row E)

The paper tried learned position embeddings and reports "nearly identical results".
It keeps the sinusoids because they extrapolate: the closed form assigns a sensible
encoding to a position never seen in training, whereas a learned table has no row for
it. Implemented as `LearnedPositionalEncoding`, which raises rather than reading out
of bounds, and costs `2 * max_seq_len * d_model` parameters (one table per stack).

---

## 5. Layer normalisation (sec. 3.1)

### 5.1 Definition

Per feature vector `x` in `R^d`, with statistics taken over FEATURES, independently
for every `(batch, position)` pair:

    mu    = (1/d) sum_i x_i
    var   = (1/d) sum_i (x_i - mu)^2        <- biased: divide by d, not d-1
    x_hat = (x - mu) / sqrt(var + eps)
    y     = gamma * x_hat + beta

Nothing is shared across the batch. That is the whole difference from BatchNorm, and
it is why LayerNorm behaves identically at train and eval time and works with
variable-length sequences.

`torch.var` defaults to the unbiased estimator, so it must be called with
`correction=0`. Using `d-1` scales every output by `sqrt((d-1)/d)` -- a 0.1% error at
`d_model = 512`, invisible to a loose tolerance and wrong at every width. Tested by
`test_layernorm_uses_biased_variance`.

### 5.2 The two invariances

    LN(x + c*1) = LN(x)        any scalar c
    LN(a*x)     = LN(x)        any a > 0

Shift: adding `c` moves `mu -> mu + c`, so the numerator `x_i + c - (mu + c)` is
unchanged, and `var` is unchanged. Scale: `mu -> a*mu` and `var -> a^2 var`, so

    (a x_i - a mu) / sqrt(a^2 var) = a (x_i - mu) / (a sqrt(var)) = x_hat

using `a > 0` to pull `a` out of the root as `+a`. For `a < 0` the root yields `|a|`
and the normalised vector flips sign -- the invariance is to POSITIVE scaling only,
and `LN(-x) = -LN(x)`.

Both are exact only at `eps = 0`. `eps` does not scale with `a`, so shrinking `x`
makes `eps` relatively larger and pulls `x_hat` toward zero; the output variance is
in fact `var/(var + eps)`. This is correction 1 in `docs/testing_strategy.md`, and
the tests set a small `eps` with a stated tolerance rather than asserting an identity
that is false at the default.

### 5.3 Post-norm vs pre-norm (deviation D6)

    POST (published)   y = LayerNorm(x + Dropout(Sublayer(x)))
    PRE                y = x + Dropout(Sublayer(LayerNorm(x)))

Pre-norm leaves an unnormalised identity path from input to output, so at
initialisation the stack is close to the identity and gradients reach the first layer
undamped -- such models train without a warmup schedule. Post-norm routes every
residual sum through a normalisation, breaking that path, which is precisely why the
paper needs 4000 warmup steps (sec. 5.3).

A pre-norm stack must end with one extra LayerNorm, because its last operation is a
residual add and the stream would otherwise reach the output projection
unnormalised. Post-norm needs none, and Figure 1 shows none. Tested by
`test_final_norm_exists_only_for_prenorm`.

The crisp discriminator between the two wirings: feed a sublayer that returns zeros.
Pre-norm returns `x` bit-for-bit; post-norm returns `LayerNorm(x)`.

### 5.4 Why normalisation is needed here at all

The residual stream accumulates: each sublayer adds its output to `x`. At `N = 6`
encoder plus 6 decoder layers that is 30 additions (two sublayers per encoder layer,
three per decoder layer). LayerNorm holds the scale fixed at every step.

---

## 6. Position-wise feed-forward (sec. 3.3)

    FFN(x) = max(0, x W_1 + b_1) W_2 + b_2,      d_ff = 4 * d_model

### 6.1 What "position-wise" means

`FFN(X)_i = f(x_i)`: output row `i` depends on input row `i` alone. Two consequences,
both tested, in increasing strength:

1. **Permutation equivariance.** `FFN(P X) = P FFN(X)`.
2. **Position independence.** Perturbing `x_j` changes output row `j` and nothing
   else.

The second is strictly sharper: any symmetric position-mixing map -- adding the mean
over positions, say -- is equivariant while mixing information freely. Only
independence rules that out, and with it established, attention is the *only*
operation in the architecture that moves information between positions. That division
of labour is the cleanest way to read Figure 1.

Equivalently this is a 1-D convolution of kernel width 1, which is how the paper
describes it. Applying `nn.Linear` to a `(B, L, d_model)` tensor already acts
row-wise, so no convolution is needed to get there.

### 6.2 Piecewise linearity, and a trap

Where every pre-activation is positive the layer is exactly affine:

    FFN(x) = x (W_1 W_2) + (b_1 W_2 + b_2)

The ReLU's entire contribution is choosing *which* units are clipped.

The trap: it is tempting to test for non-linearity with `FFN(2x) != 2 FFN(x)`. That
test FAILS on a correct implementation. ReLU is positively homogeneous of degree 1
(`relu(a z) = a relu(z)` for `a > 0`) and the biases initialise to zero, so a
zero-bias ReLU network satisfies `f(ax) = a f(x)` exactly. Non-linearity must instead
be shown by breaking a property exclusive to linear maps: `FFN(-x) != -FFN(x)`, or
failure of additivity. Both are tested, and the positive homogeneity is itself
asserted so the wrong test is not written again.

### 6.3 Parameter share

Per layer: `2*d_model*d_ff + d_ff + d_model`. At the base config that is 2,099,712
against 1,050,624 for the attention block beside it -- the feed-forward sublayer is
roughly two thirds of each layer's parameters.

---

## 7. Embeddings, the sqrt(d_model) scale, and tying (sec. 3.4)

### 7.1 Why the scale

The embedding output is added to a positional vector of fixed norm `sqrt(d_model/2)`
-- about 16 at `d_model = 512`. With per-entry variance `1/d_model`,

    E||e||^2 = d_model * (1/d_model) = 1

so an unscaled embedding row has norm ~1 and would be swamped by position roughly
16:1. Multiplying by `sqrt(d_model)` gives norm ~`sqrt(d_model)` = 22.6, and the two
addends are comparable (ratio `1/sqrt(2)`). Tested from both sides, in
`test_scaled_embedding_norm_is_comparable_to_the_positional_norm` and
`test_positional_norm_is_comparable_to_the_scaled_embedding_norm`, so changing one
module without the other fails a test.

### 7.2 Why the scale belongs in the lookup only

The tied matrix has two jobs with incompatible scale requirements:

| role | wants |
|---|---|
| lookup | rows of norm ~`sqrt(d_model)`, to match the positional encoding |
| pre-softmax projection, `logits = h W^T` | entries of variance `1/d_model`, to keep logits O(1) |

One matrix cannot be at both scales at once, so it is stored at the projection's
scale and boosted at the lookup. That asymmetry *is* the `* sqrt(d_model)`, and it is
why the constant belongs in the forward pass rather than in the initialiser. Applying
it on the output side as well would multiply every logit by 22.6 and saturate the
softmax at step zero. Tested by `test_tied_projection_does_not_apply_the_scale`.

### 7.3 Three-way tying

Source embedding, target embedding and pre-softmax projection are one
`nn.Parameter`. Legal only with a joint source/target vocabulary (sec. 5.1).

- **Cost.** At base, one matrix is `37000 * 512` = 18,944,000 parameters; untying all
  three uses would add 37.9M to a 63.1M model.
- **Representation.** `logit_v = <h, W_v>`, so tying forces "the direction that means
  token `v` on the way in" to equal "the direction that predicts `v` on the way out".
  A strong and sensible prior.
- **Gradients.** All three paths accumulate into one `.grad` by the ordinary rules of
  autograd, so the embedding receives signal from every output position and not only
  from positions where the token appears as input. Tested by
  `test_tied_gradients_sum_over_all_three_paths`, which compares the accumulated
  gradient against the sum of the three computed in isolation.

---

## 8. Parameter count of the base model

Exact count for the published architecture (37000 joint vocabulary, `d_model` 512,
`N` = 6, `d_ff` 2048, three-way tying, post-norm):

| Component | Count |
|---|---|
| tied embedding, `37000 * 512` | 18,944,000 |
| attention block, `4*512^2 + 4*512` | 1,050,624 |
| feed-forward, `2*512*2048 + 2048 + 512` | 2,099,712 |
| LayerNorm, `2*512` | 1,024 |
| encoder layer = attn + ff + 2 LN | 3,152,384 |
| decoder layer = 2 attn + ff + 3 LN | 4,204,032 |
| **total** = `18,944,000 + 6*3,152,384 + 6*4,204,032` | **63,082,496** |

The paper's Table 3 reports 65 x 10^6. The 1.92M residual is unexplained -- see
finding F1 in `docs/deviations.md`. `test_base_config_parameter_count_matches_the
_closed_form` asserts the exact figure above; a second, deliberately weaker test
asserts only that the count is within 5% of the published one.

---

## Pending (later milestones)

Derivations to be written as each component lands: label-smoothing KL form and its
effect on calibration (M4); the Noam schedule's closed form and its interaction with
post-LN (M4); length-penalized beam search (M7).
