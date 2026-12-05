r"""Layer normalisation and the residual sublayer wrapper.

Implements the ``LayerNorm`` and ``Add & Norm`` boxes of Figure 1, written out by
hand -- ``nn.LayerNorm`` is deliberately not used (see
``tests/test_no_builtin_attention.py``), because the point of this reproduction is
that the normalisation is understood rather than imported. ``nn.LayerNorm`` appears
only in the tests, as the reference to match.

===============================================================================
1. Layer normalisation (Ba et al. 2016, used throughout paper sec. 3)
===============================================================================

For one feature vector x in R^d (one token at one position):

    mu     = (1/d) sum_i x_i                        the mean over FEATURES
    var    = (1/d) sum_i (x_i - mu)^2               the biased variance
    x_hat  = (x - mu) / sqrt(var + eps)
    y      = gamma * x_hat + beta                   elementwise affine

Three details that are easy to get wrong, each pinned by a test:

    1. The statistics are taken over the FEATURE axis, independently for every
       (batch, position) pair. Nothing is shared across the batch -- that is the
       whole difference from BatchNorm, and it is why LayerNorm behaves identically
       at train and eval time and works with variable-length sequences.

    2. The variance is BIASED (divide by d, not d-1). ``torch.var`` defaults to the
       unbiased estimator, so it must be called with ``correction=0``, or the output
       silently disagrees with ``nn.LayerNorm`` by a factor sqrt(d/(d-1)). At the
       paper's d_model = 512 that is a 0.1% error -- small enough to slip past a
       loose tolerance, large enough to be wrong.

    3. ``eps`` is inside the square root, not added to the standard deviation.

-------------------------------------------------------------------------------
1.1 The two invariances
-------------------------------------------------------------------------------

With gamma = 1, beta = 0 and eps = 0, normalisation is invariant to shifting and to
positive scaling of its input:

    LN(x + c*1) = LN(x)         for any scalar c      (shift invariance)
    LN(a*x)     = LN(x)         for any a > 0         (scale invariance)

Proof of the first: adding c to every component moves mu to mu + c, so the numerator
x_i + c - (mu + c) is unchanged, and var is unchanged. Proof of the second: mu -> a*mu
and var -> a^2 var, so

    (a x_i - a mu) / sqrt(a^2 var) = a (x_i - mu) / (a sqrt(var)) = x_hat

using a > 0 to pull a out of the root as +a. For a < 0 the root still yields |a|, so
the normalised vector flips sign: the invariance is to POSITIVE scaling only.

Both invariances are exact only at eps = 0. With eps > 0 the scale invariance
degrades, because eps does not scale with a: shrinking x makes eps relatively larger
and pulls x_hat toward zero. The tests therefore use a small eps and a stated
tolerance rather than pretending the identity is exact.

-------------------------------------------------------------------------------
1.2 Why it is needed here (paper sec. 5.3, and deviation D6)
-------------------------------------------------------------------------------

The residual stream accumulates: each sublayer adds its output to x, so activation
magnitude grows with depth unless it is renormalised. At N = 6 encoder layers plus 6
decoder layers that is 30 additions (two sublayers per encoder layer, three per
decoder layer). LayerNorm holds the scale fixed at every step.

===============================================================================
2. The residual sublayer: post-norm vs pre-norm
===============================================================================

The paper (sec. 3.1) wraps every sublayer as

    POST-NORM (as published)     y = LayerNorm(x + Dropout(Sublayer(x)))

The now-standard alternative moves the norm inside the branch:

    PRE-NORM                     y = x + Dropout(Sublayer(LayerNorm(x)))

The difference is not cosmetic. Under pre-norm there is an unnormalised identity path
from input to output, so at initialisation the whole stack is close to the identity
and gradients reach the first layer undamped; such models train without a warmup
schedule. Under post-norm every residual sum passes through a normalisation, the
identity path is broken, and training is unstable without warmup -- which is
precisely why the paper needs 4000 warmup steps in the Noam schedule (M4).

This project implements post-norm as the default because that is what was published,
and offers pre-norm behind ``ModelConfig.norm_position`` as logged deviation D6.

A crisp way to tell the two apart, used by
``test_prenorm_with_zero_sublayer_is_exact_identity``: feed a sublayer that returns
zeros. Pre-norm must then return x bit-for-bit, because the branch contributes
nothing and the identity path is untouched. Post-norm returns LayerNorm(x), which is
not x. No shape test can confuse the two; this one cannot pass on the wrong wiring.
"""

from collections.abc import Callable

import torch
from torch import nn

__all__ = ["LayerNorm", "SublayerConnection"]


class LayerNorm(nn.Module):
    r"""Layer normalisation over the final (feature) dimension.

    Numerically equivalent to ``nn.LayerNorm(d_model, eps=eps)``, written from
    primitives. ``test_layernorm_matches_torch_forward`` and
    ``test_layernorm_matches_torch_backward`` assert that equivalence.

    Args:
        d_model: Size of the feature axis to normalise over.
        eps: Added to the variance before the square root, for numerical safety when
            a feature vector is constant (var = 0). Defaults to ``1e-5`` to match
            ``nn.LayerNorm``, so the two agree without tuning.
        elementwise_affine: Whether to learn ``gamma`` and ``beta``. ``False`` gives
            pure normalisation, which the invariance tests use.

    Attributes:
        gamma: Per-feature scale, initialised to ones. ``nn.LayerNorm`` calls this
            ``weight``; it is named for the paper's notation here.
        beta: Per-feature shift, initialised to zeros.
    """

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if eps < 0.0:
            raise ValueError(f"eps must be non-negative, got {eps}")

        self.d_model = d_model
        self.eps = eps
        self.elementwise_affine = elementwise_affine

        if elementwise_affine:
            self.gamma = nn.Parameter(torch.ones(d_model))
            self.beta = nn.Parameter(torch.zeros(d_model))
        else:
            # register_parameter(None) keeps the attribute present but absent from
            # .parameters(), so an affine-free LayerNorm contributes no parameters.
            self.register_parameter("gamma", None)
            self.register_parameter("beta", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalise ``x`` over its last dimension.

        Args:
            x: ``(..., d_model)``. Any number of leading dims; every feature vector
                is normalised independently of all the others.

        Returns:
            Tensor of the same shape as ``x``.
        """
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"expected last dimension {self.d_model}, got {x.shape[-1]} "
                f"for input of shape {tuple(x.shape)}"
            )

        mean = x.mean(dim=-1, keepdim=True)
        # correction=0 -> biased variance, matching nn.LayerNorm. See docstring 1(2).
        var = x.var(dim=-1, keepdim=True, correction=0)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)

        if self.elementwise_affine:
            return self.gamma * x_hat + self.beta
        return x_hat

    def extra_repr(self) -> str:
        return f"{self.d_model}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"


class SublayerConnection(nn.Module):
    r"""Residual connection around a sublayer, with normalisation (paper sec. 3.1).

    ``norm_position="post"`` reproduces the paper:

        y = LayerNorm(x + Dropout(sublayer(x)))

    ``norm_position="pre"`` is deviation D6:

        y = x + Dropout(sublayer(LayerNorm(x)))

    The sublayer is passed to ``forward`` as a callable rather than held as a child
    module, so one wrapper type serves attention and feed-forward alike and the caller
    keeps control of what the sublayer receives -- attention needs masks, the FFN does
    not.

    Args:
        d_model: Feature width, forwarded to the owned ``LayerNorm``.
        dropout: Dropout probability applied to the sublayer output before the
            residual add (paper sec. 5.4).
        norm_position: ``"post"`` (published) or ``"pre"`` (deviation D6).
        eps: ``LayerNorm`` epsilon.
    """

    def __init__(
        self,
        d_model: int,
        dropout: float = 0.0,
        norm_position: str = "post",
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if norm_position not in ("post", "pre"):
            raise ValueError(f"norm_position must be 'post' or 'pre', got {norm_position!r}")

        self.norm = LayerNorm(d_model, eps=eps)
        self.dropout = nn.Dropout(dropout)
        self.norm_position = norm_position

    def forward(
        self,
        x: torch.Tensor,
        sublayer: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Apply ``sublayer`` to ``x`` inside a normalised residual connection.

        Args:
            x: ``(B, L, d_model)`` residual stream.
            sublayer: Callable mapping a tensor of ``x``'s shape to the same shape.
                Typically ``lambda t: mha(t, t, t, mask)``, or the FFN module itself.

        Returns:
            ``(B, L, d_model)``.
        """
        if not callable(sublayer):
            raise TypeError(f"sublayer must be callable, got {type(sublayer).__name__}")

        if self.norm_position == "pre":
            return x + self.dropout(sublayer(self.norm(x)))
        return self.norm(x + self.dropout(sublayer(x)))

    def extra_repr(self) -> str:
        return f"norm_position={self.norm_position!r}"
