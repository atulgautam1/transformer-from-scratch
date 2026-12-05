r"""Token embeddings, the sqrt(d_model) scale, and weight tying (paper sec. 3.4).

The paper's whole statement on the subject is short: "We also use the usual learned
linear transformation and softmax function to convert the decoder output to predicted
next-token probabilities. In our model, we share the same weight matrix between the
two embedding layers and the pre-softmax linear transformation. In the embedding
layers, we multiply those weights by sqrt(d_model)."

Both halves of that -- the sharing and the scale -- are load-bearing, and neither is
obvious. This module implements them and the tests pin them.

===============================================================================
1. Why multiply by sqrt(d_model)?
===============================================================================

The embedding output is immediately added to a positional encoding whose norm is
fixed at sqrt(d_model/2) (see ``positional.py``). So the two addends must be on
comparable scales, or one of them is noise.

Take an embedding matrix initialised with per-entry variance 1/d_model -- which is
what Xavier gives for this shape, and what tying to the output projection argues for,
since the pre-softmax logits are then O(1). An embedding row then has expected
squared norm

    E ||e||^2 = d_model * (1/d_model) = 1

so ||e|| ~ 1. Against a positional vector of norm sqrt(d_model/2) -- about 16 at the
base config -- the token identity would be swamped roughly 16:1 by position. Scaling
the embedding by sqrt(d_model) gives it norm ~sqrt(d_model) = 22.6, and the sum is
balanced.

The same constant has a second reading on the output side. The tied matrix is used
twice: once as a lookup (where its rows want norm ~sqrt(d_model) after scaling) and
once as the pre-softmax projection, ``logits = h W^T``, where entries of variance
1/d_model keep the logits O(1) and the softmax out of saturation. One matrix cannot
be at both scales at once, so the scale is applied at the lookup only, where it is
needed, and the projection uses the raw weights. That asymmetry IS the
``* sqrt(d_model)``, and it is why the scale belongs in the embedding rather than in
the initialiser.

``test_embedding_applies_sqrt_scale`` asserts the forward output equals
``weight[idx] * sqrt(d_model)`` exactly, and
``test_tied_projection_does_not_apply_the_scale`` asserts the projection does not.

===============================================================================
2. Why share the matrix three ways?
===============================================================================

The three uses are the source embedding, the target embedding and the pre-softmax
projection. With the base config's shared 37000-token BPE vocabulary, one matrix is
37000 * 512 = 18.9M parameters. Untied, the three copies would cost 56.9M -- on a
65M-parameter model, tying is the difference between the embeddings being most of the
model and being a third of it.

The representational argument is the better one though: the pre-softmax projection
scores a hidden state against every vocabulary item, ``logit_v = <h, W_v>``. Tying
forces "the direction that means token v on the way in" and "the direction that
predicts token v on the way out" to be the same vector. That is a strong, sensible
prior, and it means the embedding receives gradient from every output position rather
than only from positions where the token appears as input.

Sharing is only valid with a shared source/target vocabulary, which is why
``ModelConfig.share_embeddings`` and the data config's ``shared_vocab`` have to
agree. The mechanism is plain parameter aliasing -- the same ``nn.Parameter`` object
referenced from several modules -- so gradients from all three paths accumulate into
one ``.grad`` by the ordinary rules of autograd. ``test_tying_shares_storage`` checks
object identity, not just equal values, and
``test_tied_gradients_sum_over_all_three_paths`` checks that the accumulated gradient
equals the sum of the three computed separately.

===============================================================================
3. Padding
===============================================================================

``padding_idx`` makes the pad row exactly zero and keeps it there: ``nn.Embedding``
excludes that row from gradient updates. The scale leaves it alone (0 * c = 0), so a
padded position contributes a zero vector plus its positional encoding. This is
belt-and-braces rather than load-bearing -- the attention mask is what actually
prevents pad tokens from influencing anything -- but it keeps the pad row from
drifting into a meaningful direction and being picked up by the tied output
projection.
"""

import math

import torch
from torch import nn

__all__ = ["TiedOutputProjection", "TokenEmbedding"]


class TokenEmbedding(nn.Module):
    r"""Learned token embedding, scaled by sqrt(d_model) (paper sec. 3.4).

    Args:
        vocab_size: Number of tokens.
        d_model: Embedding width.
        padding_idx: Row held at zero and excluded from gradient updates.

    Attributes:
        weight: The ``(vocab_size, d_model)`` embedding matrix. Exposed directly
            because ``TiedOutputProjection`` aliases it.
        scale: The constant ``sqrt(d_model)``, stored so tests can reference the
            exact float the forward pass uses.
    """

    def __init__(self, vocab_size: int, d_model: int, padding_idx: int | None = None) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if padding_idx is not None and not 0 <= padding_idx < vocab_size:
            raise ValueError(
                f"padding_idx {padding_idx} is out of range for vocab_size {vocab_size}"
            )

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.padding_idx = padding_idx
        self.scale = math.sqrt(d_model)

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.reset_parameters()

    @property
    def weight(self) -> nn.Parameter:
        """The embedding matrix, for tying. Same object as ``self.embedding.weight``."""
        return self.embedding.weight

    def reset_parameters(self) -> None:
        """Normal(0, 1/sqrt(d_model)), i.e. per-entry variance ``1/d_model``.

        Not the ``N(0, 1)`` default of ``nn.Embedding``. The variance is chosen for
        the matrix's role as the pre-softmax projection: entries of variance
        1/d_model make ``<h, W_v>`` O(1) when ``h`` is O(1), keeping the softmax
        responsive. The lookup path then needs the sqrt(d_model) boost, which is
        exactly what ``forward`` applies. See docstring section 1.
        """
        nn.init.normal_(self.embedding.weight, mean=0.0, std=1.0 / math.sqrt(self.d_model))
        if self.padding_idx is not None:
            with torch.no_grad():
                self.embedding.weight[self.padding_idx].fill_(0.0)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Look up and scale.

        Args:
            tokens: Integer tensor of any shape, typically ``(B, L)``.

        Returns:
            ``(*tokens.shape, d_model)``, equal to ``weight[tokens] * sqrt(d_model)``.
        """
        if not torch.is_floating_point(tokens):
            out_of_range = (tokens < 0) | (tokens >= self.vocab_size)
            if bool(out_of_range.any()):
                bad = tokens[out_of_range].flatten()[:5].tolist()
                raise ValueError(
                    f"token ids out of range for vocab_size {self.vocab_size}: {bad}"
                )
        return self.embedding(tokens) * self.scale

    def extra_repr(self) -> str:
        return (
            f"vocab_size={self.vocab_size}, d_model={self.d_model}, "
            f"padding_idx={self.padding_idx}, scale={self.scale:.6g}"
        )


class TiedOutputProjection(nn.Module):
    r"""Pre-softmax projection, optionally sharing the embedding matrix.

    Computes ``logits = h W^T`` (+ bias). Deliberately applies NO sqrt(d_model)
    scale: the scale exists for the lookup path only, as argued in docstring section
    1. Returns raw logits, never log-probabilities, so the loss can fuse the softmax
    (M4).

    Args:
        d_model: Hidden width of the incoming decoder states.
        vocab_size: Number of output classes. Ignored when ``weight`` is given, which
            determines it.
        weight: An existing embedding matrix to alias. Pass
            ``token_embedding.weight`` to tie; pass ``None`` for an independent
            matrix.
        bias: Whether to add a learned per-token bias. The paper's "usual learned
            linear transformation" does not specify one; ``False`` matches the
            reference implementations.
    """

    def __init__(
        self,
        d_model: int,
        vocab_size: int | None = None,
        weight: nn.Parameter | None = None,
        bias: bool = False,
    ) -> None:
        super().__init__()

        if weight is None:
            if vocab_size is None:
                raise ValueError("pass either vocab_size (untied) or weight (tied)")
            self.weight = nn.Parameter(torch.empty(vocab_size, d_model))
            nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(d_model))
        else:
            if weight.shape[1] != d_model:
                raise ValueError(
                    f"tied weight has width {weight.shape[1]}, expected d_model {d_model}"
                )
            if vocab_size is not None and weight.shape[0] != vocab_size:
                raise ValueError(
                    f"tied weight has {weight.shape[0]} rows, but vocab_size={vocab_size}"
                )
            # Assigning the SAME Parameter object is the tying. Autograd then
            # accumulates gradients from every path into one .grad.
            self.weight = weight

        self.d_model = d_model
        self.vocab_size = self.weight.shape[0]
        self.tied = weight is not None

        self.bias = nn.Parameter(torch.zeros(self.vocab_size)) if bias else None

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project hidden states to vocabulary logits.

        Args:
            hidden: ``(..., d_model)``, typically ``(B, L, d_model)``.

        Returns:
            ``(..., vocab_size)`` raw logits.
        """
        if hidden.shape[-1] != self.d_model:
            raise ValueError(
                f"expected last dimension {self.d_model}, got {hidden.shape[-1]} "
                f"for input of shape {tuple(hidden.shape)}"
            )

        logits = hidden @ self.weight.transpose(0, 1)
        if self.bias is not None:
            logits = logits + self.bias
        return logits

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, vocab_size={self.vocab_size}, "
            f"tied={self.tied}, bias={self.bias is not None}"
        )
