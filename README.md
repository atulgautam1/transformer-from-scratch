# Transformer from Scratch

A from-scratch reproduction of **"Attention Is All You Need"** (Vaswani et al., 2017)
in PyTorch — [arXiv:1706.03762](https://arxiv.org/abs/1706.03762).

No `nn.Transformer`, no `nn.MultiheadAttention`, no
`F.scaled_dot_product_attention`. Every component is built from primitive tensor
operations so that each equation in the paper maps to visible code. That constraint
is [enforced by a test](tests/test_no_builtin_attention.py), not just promised here.

**Every component carries an independent mathematical validation test.** A shape
assertion is not evidence: `softmax(QKᵀ/d_k)V` — dividing by `d_k` instead of
`√d_k` — returns a tensor of the right shape, trains to a decreasing loss, and is
wrong. So each component is paired with a property derivable on paper: a closed
form, a conservation law, an invariance, or a gradient path. See
[`docs/testing_strategy.md`](docs/testing_strategy.md).

---

## Status

| Milestone | Scope | State |
|---|---|---|
| **M0** | Scaffold, typed config system, seeding, test harness | ✅ complete |
| **M1** | Scaled dot-product attention, multi-head attention, masking | ✅ complete |
| **M2** | Positional encoding, FFN, embeddings, hand-written LayerNorm | ✅ complete |
| **M3** | Encoder, decoder, full model assembly, parameter accounting | ✅ complete |
| M4 | Label-smoothing loss, Noam schedule, overfit smoke test | — |
| M5 | BPE tokenizer, dataset, token-based batching | — |
| M6 | Training loop: AMP, grad accumulation, checkpoint/resume | — |
| M7 | Greedy + beam search, KV cache, SacreBLEU | — |
| M8 | Colab training run, ablations, attention visualizations | — |

**345 tests passing.** No component advances until its property test is green.

The assembled model trains: `scripts/demo.py` overfits a synthetic copy task to 100%
token accuracy in ~600 steps on CPU, which exercises the full forward and backward
path end to end. It uses plain cross-entropy and plain Adam — the paper's label
smoothing and Noam schedule are M4.

---

## Quick start

```bash
# Windows (PowerShell or Git Bash)
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install -r requirements-dev.txt

# Run the full suite
.venv/Scripts/python.exe -m pytest

# Mathematical property tests only, verbosely
.venv/Scripts/python.exe -m pytest tests/test_attention.py -v

# Skip the seed-dependent statistical tests
.venv/Scripts/python.exe -m pytest -m "not statistical"

# Lint
.venv/Scripts/python.exe -m ruff check src tests

# Build the model, print its parameter accounting, overfit a copy task
.venv/Scripts/python.exe scripts/demo.py
.venv/Scripts/python.exe scripts/demo.py --config configs/base.yaml --skip-training
```

### Google Colab

Open [`notebooks/colab_bootstrap.ipynb`](https://colab.research.google.com/github/atulgautam1/transformer-from-scratch/blob/main/notebooks/colab_bootstrap.ipynb)
and run it top to bottom. It clones the repo, installs the dependencies, runs the
suite, and validates the attention kernels on the GPU.

Colab preinstalls a CUDA build of PyTorch, so the notebook installs with
`pip install -e . --no-deps` — that makes it impossible for pip to resolve the
`torch>=2.2` pin and replace the CUDA wheel. Do not run a bare
`pip install -r requirements.txt` there.

Note that the suite's `device` fixture is pinned to CPU by design (see
`tests/conftest.py`), so `pytest` on Colab exercises the same path as the dev machine;
section 5 of the notebook is what actually covers CUDA and fp16.

---

## Layout

```
configs/            every hyperparameter; an experiment is (git SHA, config file)
  base.yaml           exact paper "base": d=512 h=8 N=6 ff=2048, 65M params
  big.yaml            exact paper "big": d=1024 h=16 ff=4096
  tiny_debug.yaml     CPU-sized, for tests and the overfit smoke test
  multi30k_small.yaml the primary training run (see deviations D1/D2)

src/transformer/
  modules/          paper section 3, one file per component
    attention.py      scaled dot-product + multi-head attention (3.2)
    masking.py        padding and causal masks (3.1)
    positional.py     sinusoidal + learned positional encoding (3.5)
    feedforward.py    position-wise FFN (3.3)
    embeddings.py     sqrt(d_model) scaling, 3-way weight tying (3.4)
    normalization.py  hand-written LayerNorm, residual sublayer (3.1)
  model/            encoder, decoder, full assembly (3.1)
    encoder.py        EncoderLayer, Encoder
    decoder.py        DecoderLayer, Decoder
    transformer.py    the assembled model + parameter accounting
  data/             tokenizer, dataset, token-based batching        [M5]
  training/         loss, LR schedule, trainer                      [M4/M6]
  inference/        greedy, beam search, KV cache                   [M7]
  evaluation/       BLEU, perplexity                                [M7]
  utils/            typed config loader, seeding

scripts/
  demo.py           build + inspect + overfit a copy task (no deps on M4+)

notebooks/
  colab_bootstrap.ipynb   clone, install, test and GPU-check on Colab

tests/              one property suite per component
docs/
  math_derivations.md   all derivations, each linked to the test that checks it
  testing_strategy.md   the testing rule, tolerance policy, full property matrix
  deviations.md         every departure from the paper, with justification
  paper_notes.md        section-by-section reading notes
  experiments.md        results log
```

Design rule: **no magic numbers in code.** Architecture and training constants live
in YAML, so an ablation is a diff against a base config rather than a copied file.

---

## The mathematics, briefly

Full derivations in [`docs/math_derivations.md`](docs/math_derivations.md). The two
ideas worth stating up front:

**Attention output is a convex combination of value vectors.**

```
Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V
```

Each row of the weight matrix is non-negative and sums to 1, so `oᵢ` lies in the
convex hull of the rows of `V`. One head therefore computes *one* averaging
pattern — one relation — per layer. That limitation is exactly what multi-head
attention exists to lift, and because `h · d_k = d_model`, it lifts it **for free**:
the parameter count is independent of `h`.

**The `1/√d_k` factor is not cosmetic.** For unit-variance `q`, `k`:

```
Var(⟨q,k⟩) = Σᵢ Var(qᵢkᵢ) = d_k      ⟹   sd = √d_k = 8 for d_k = 64
```

Logits spanning ±24 drive softmax to one-hot, where the Jacobian
`∂Aᵢ/∂sⱼ = Aᵢ(δᵢⱼ − Aⱼ)` vanishes and no gradient reaches `Q` or `K`. Dividing by
`√d_k` restores unit variance. The project tests both the fix *and* the failure mode
it prevents.

---

## Deviations from the paper

Summary; full reasoning in [`docs/deviations.md`](docs/deviations.md).

The paper's base model is ~96 GPU-hours (8× P100 for 12 hours). This project targets
a free Colab T4, so the primary run is **Multi30k (29k pairs) with a reduced
architecture** rather than WMT14 (4.5M pairs). Reported BLEU is therefore **not
comparable to the paper's 27.3** — the reproduction validates architectural
correctness, not the headline number. The exact paper configuration is implemented
and verified structurally by its parameter count.

Other notable deviations: SacreBLEU instead of `multi-bleu.perl`; a ~10k BPE
vocabulary sized for the corpus; mixed precision with gradient accumulation;
pre-LN selectable behind a flag so the paper's post-LN warmup dependence can be
*measured* rather than asserted; a KV cache for decoding, tested for equivalence to
full recomputation.

---

## Environment

Developed on Windows 11, Python 3.12, PyTorch 2.15 **CPU-only** (the dev machine has
Intel Iris Xe graphics, no CUDA). All unit tests, the tiny config, and the overfit
smoke test run on CPU in seconds. GPU training happens on Colab, with
Drive-backed checkpointing so a dropped session resumes rather than restarts.

## Reference

```bibtex
@inproceedings{vaswani2017attention,
  title     = {Attention Is All You Need},
  author    = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and
               Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and
               Kaiser, {\L}ukasz and Polosukhin, Illia},
  booktitle = {Advances in Neural Information Processing Systems 30},
  year      = {2017}
}
```
