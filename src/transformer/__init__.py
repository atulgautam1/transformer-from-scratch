"""From-scratch reproduction of "Attention Is All You Need" (Vaswani et al., 2017).

arXiv: https://arxiv.org/abs/1706.03762

Constraint for this project: no ``torch.nn.Transformer``, ``torch.nn.TransformerEncoder``,
``torch.nn.MultiheadAttention`` or ``torch.nn.functional.scaled_dot_product_attention``.
Every architectural component is built from primitive tensor operations so that each
equation in the paper maps to visible code. See ``tests/test_no_builtin_attention.py``,
which enforces this mechanically.

Package layout (milestones in ``docs/`` / README):
    modules/     attention, positional encoding, feed-forward, embeddings, norm, masking
    model/       encoder, decoder, full Transformer assembly
    data/        tokenizer, dataset, token-based batching
    training/    loss, LR schedule, optimizer, trainer
    inference/   greedy, beam search, KV cache
    evaluation/  BLEU, perplexity
    utils/       config, seeding, logging
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
