# Reading notes: "Attention Is All You Need"

Section-by-section notes on Vaswani et al. (2017), oriented toward what has to be
built. Derivations live in [`math_derivations.md`](math_derivations.md); this file
records *what the paper says*, what it leaves unspecified, and where each claim
lands in the implementation plan.

---

## 1–2. Introduction and background

The problem is **sequential computation**, not accuracy. An RNN computes
`h_t = f(h_{t−1}, x_t)`, which forces `O(L)` sequential steps per example and makes
within-example parallelism impossible. Prior work (ByteNet, ConvS2S) attacked this
with convolutions, reducing sequential ops to `O(1)` but leaving the path length
between distant positions at `O(log_k L)`.

The paper's claim is that recurrence is **unnecessary**: attention alone suffices for
mixing information across positions, giving `O(1)` sequential operations *and* `O(1)`
maximum path length.

Self-attention had already been used as a component (in reading comprehension,
entailment, summarization). The novelty is making it the *only* mechanism.

## 3.1 Encoder–decoder stacks

- Encoder: `N = 6` identical layers, each with two sublayers — multi-head
  self-attention, then a position-wise FFN.
- Decoder: `N = 6` identical layers, each with **three** sublayers — masked
  self-attention, encoder–decoder cross-attention, then the FFN.
- Every sublayer is wrapped as `LayerNorm(x + Sublayer(x))` — **post-LN**.
- All sublayers and embeddings output `d_model = 512`, so the residual stream has a
  uniform width throughout.

The decoder's self-attention is masked to prevent attending to subsequent positions.
This is what makes the model autoregressive, and it is what permits training on all
target positions in parallel.

> **Unspecified:** mask construction, shapes, and how padding interacts with
> causality. Entirely on us. → M1, `modules/masking.py`

> **Known issue:** post-LN leaves no normalization on the residual trunk and
> therefore *requires* LR warmup to train (Xiong et al. 2020). The paper's warmup is
> often read as an optimizer detail; it is really load-bearing for this choice of
> normalization placement. → deviation D6, ablation in M8

## 3.2 Attention

### 3.2.1 Scaled dot-product attention

```
Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V
```

Footnote 4 gives the justification for the scaling: dot products grow in magnitude
with `d_k`, pushing softmax into regions of vanishing gradient. Additive attention
outperforms unscaled dot-product attention at large `d_k` for exactly this reason;
with the scaling, dot-product wins on speed because it is two dense matmuls.

→ M1, derivation in `math_derivations.md` §1.2

### 3.2.2 Multi-head attention

```
MultiHead(Q,K,V) = Concat(head₁..head_h) W^O,   head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
```

`h = 8`, `d_k = d_v = d_model/h = 64`. The paper notes the total computational cost
is similar to single-head attention at full dimensionality — because `h·d_k = d_model`.

Motivation: a single head averages, which "inhibits" the ability to attend to
information from different representation subspaces at different positions.

→ M1

### 3.2.3 The three attention roles

Cross-attention takes queries from the decoder and keys/values from the encoder
output. Encoder self-attention is unrestricted. Decoder self-attention is causally
masked. One mechanism, three argument patterns.

Worth noting: the encoder output is computed **once** and reused by every decoder
layer at every decoding step — the basis for efficient inference. → M7

## 3.3 Position-wise feed-forward

```
FFN(x) = max(0, xW₁ + b₁)W₂ + b₂,    d_ff = 2048
```

Applied identically and independently at every position. Division of labour:
attention mixes *across* positions (a linear operation in `V`), the FFN transforms
*within* a position non-linearly. Without it, a stack of attention layers is close to
a composition of linear maps.

Parameter accounting per layer: FFN `2·512·2048 ≈ 2.1M` vs attention
`4·512·512 ≈ 1.05M`. **The FFN holds roughly two-thirds of the model's parameters** —
a fact easy to miss given how much attention gets the attention.

→ M2

## 3.4 Embeddings and softmax

Three matrices are tied: source embedding, target embedding, and the pre-softmax
linear projection. Legitimate for WMT14 EN-DE because the BPE vocabulary is shared
across both languages.

Embedding outputs are multiplied by `√d_model`.

> **Why the `√d_model` scale?** Not stated in the paper. The operative reason is that
> positional encodings are `O(1)` per component while a freshly initialized embedding
> is much smaller; without the scale-up, position would swamp token identity in the
> sum. Tying with the softmax projection, which prefers small weights, pushes in the
> same direction. → M2, to be verified by test

## 3.5 Positional encoding

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

Wavelengths form a geometric progression from `2π` to `10000·2π`. The paper's stated
reason for choosing this over learned embeddings: for any fixed offset `k`,
`PE(pos+k)` is a **linear function** of `PE(pos)` (a rotation per frequency pair), so
relative position is linearly accessible to the attention bilinear form. Also it
extrapolates to sequence lengths never seen in training.

Table 3 row E reports learned positional embeddings as producing nearly identical
results; sinusoidal was chosen for the extrapolation property.

→ M2

## 5.1 Training data and batching

WMT14 EN-DE: 4.5M sentence pairs, 37k shared BPE vocabulary. WMT14 EN-FR: 36M pairs,
32k word-piece. Batches contain ~25000 source and ~25000 target tokens — **token-based
batching, not sentence-based**, with sentences grouped by approximate length.

→ M5. Token-based batching is a real implementation task, not a detail: fixed
sentence counts waste compute on padding when lengths vary.

## 5.2 Hardware and schedule

8× P100. Base: 100k steps / 12 hours. Big: 300k steps / 3.5 days.

→ ≈96 GPU-hours for the base model. This single line is what forces deviations D1
and D2.

## 5.3 Optimizer

Adam with `β₁ = 0.9`, **`β₂ = 0.98`**, `ε = 1e-9`, and

```
lr = d_model^(−0.5) · min(step^(−0.5), step · warmup^(−1.5)),   warmup = 4000
```

Linear warmup then inverse-square-root decay. Peak LR is at `step = warmup`, where
both branches equal `d_model^(−0.5)·warmup^(−0.5) ≈ 7e-4`. At step 1 the LR is
`≈ 1.7e-7` — five orders of magnitude smaller.

> `β₂ = 0.98` is **not** PyTorch's default of `0.999`. Easy to miss and easy to get
> wrong silently. → M4

## 5.4 Regularization

- Dropout `P_drop = 0.1` on each sublayer output *before* the residual add, and on
  the sum of embeddings and positional encodings. (Also on attention weights, which
  the architecture section does not mention but implementations universally apply.)
- Label smoothing `ε_ls = 0.1`. The paper notes this **hurts perplexity** while
  **improving BLEU and accuracy** — the model is deliberately made less confident.

→ M4. The PPL-vs-BLEU trade-off is a planned M8 ablation.

## 6.1 Results and decoding

Base: 27.3 BLEU EN-DE, 38.1 EN-FR. Big: 28.4 EN-DE, 41.8 EN-FR.

Decoding: beam size 4, length penalty `α = 0.6`, output length capped at input + 50.
Checkpoint averaging over the last 5 (base) or 20 (big) checkpoints, written at
10-minute intervals.

> **Unspecified / not reproducible:** BLEU comes from a particular tokenization and
> `multi-bleu.perl`. Modern SacreBLEU gives different (usually lower) numbers for the
> same output. → deviation D4. Wall-clock checkpoint intervals are
> hardware-dependent → deviation D8.

## 6.2 Model variations (Table 3)

The ablation table, and the template for M8:

| Row | Varied | Finding |
|---|---|---|
| A | `h` at fixed compute | `h=1` clearly worse; too many heads also degrades (`d_k` shrinks) |
| B | `d_k` | reducing `d_k` hurts — the dot product needs enough dimensions |
| C/D | model size, dropout | bigger is better; dropout matters |
| E | learned vs sinusoidal PE | nearly identical |

---

## Summary: what the paper does not give us

1. No pseudocode. Mask construction and all tensor shapes are our responsibility.
2. No initialization scheme. → D10
3. Tokenizer described only by vocabulary size and method. → D5
4. Attention-weight dropout not mentioned in §3, though §5.4 implies regularization
   throughout.
5. The `√d_model` embedding scale is stated without justification.
6. BLEU pipeline not reproducible with modern tooling. → D4
7. Checkpoint averaging defined in wall-clock time. → D8
8. Compute requirements (~96 GPU-hours) far exceed a free Colab budget. → D1, D2
