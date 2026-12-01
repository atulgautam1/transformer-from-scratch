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

## Pending (later milestones)

Derivations to be written as each component lands: positional encoding rotation
property and constant norm (M2); LayerNorm and its `eps` sensitivity (M2);
`sqrt(d_model)` embedding scale and weight tying (M2); label-smoothing KL form and
its effect on calibration (M4); the Noam schedule's closed form and its interaction
with post-LN (M4); length-penalized beam search (M7).
