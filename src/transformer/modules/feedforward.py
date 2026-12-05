r"""Position-wise feed-forward network (paper sec. 3.3).

    FFN(x) = max(0, x W_1 + b_1) W_2 + b_2

with W_1 in R^{d_model x d_ff}, W_2 in R^{d_ff x d_model} and, in the paper's base
config, d_ff = 2048 = 4 * d_model.

===============================================================================
1. What "position-wise" means, exactly
===============================================================================

The same two-layer MLP is applied to every position independently. There is no
mixing across the sequence axis: output position i is a function of input position i
alone. Formally, with f the per-vector MLP and X a sequence of rows x_1..x_L,

    FFN(X)_i = f(x_i)                    for every i

Two consequences, and both are tested rather than asserted in prose:

    1. PERMUTATION EQUIVARIANCE. For any permutation P of the positions,
       FFN(P X) = P FFN(X). A layer that leaked information across positions (an
       accidental ``dim=1`` reduction, say) would break this.

    2. POSITION INDEPENDENCE. Perturbing x_j changes output row j and NOTHING else.
       This is the sharper of the two: equivariance alone is satisfied by some
       position-mixing maps (anything symmetric, e.g. adding the mean over
       positions), whereas independence is not. ``test_ffn_is_position_independent``
       perturbs a single row and asserts every other output row is bitwise
       unchanged.

So the FFN is where per-token, non-linear feature transformation happens, and
attention is the only mechanism in the architecture that moves information between
positions. That division of labour is the cleanest way to read Figure 1.

An equivalent view: this is a 1-D convolution with kernel width 1, which is exactly
how the paper describes it ("two convolutions with kernel size 1"). Nothing about
the implementation needs to use a convolution to get there -- ``nn.Linear`` applied
to a ``(B, L, d_model)`` tensor already acts row-wise.

===============================================================================
2. Why d_ff = 4 * d_model, and where the parameters are
===============================================================================

The inner width is where most of the model's parameters live. Per layer:

    W_1, b_1:   d_model * d_ff + d_ff
    W_2, b_2:   d_ff * d_model + d_model

At the base config that is 512*2048 + 2048 + 2048*512 + 512 = 2,099,712 parameters
per FFN, against 4 * 512 * 512 + 4 * 512 = 1,050,624 for the attention block beside
it. The feed-forward sublayer is therefore roughly two thirds of each layer's
parameters, and 12 of them (6 encoder + 6 decoder) account for ~25M of the model's
65M. ``test_ffn_parameter_count_matches_closed_form`` pins the arithmetic.

===============================================================================
3. ReLU, and the dropout position
===============================================================================

The paper specifies ``max(0, .)``. Two properties follow from the ReLU and are worth
holding onto:

    - On the region where every pre-activation is positive, the FFN is exactly
      affine: FFN(x) = x W_1 W_2 + (b_1 W_2 + b_2). ``test_ffn_is_affine_on_the
      _positive_orthant`` constructs such an input and matches the closed form. The
      non-linearity is entirely in WHICH units are clipped.
    - A unit with a negative pre-activation contributes nothing to the output and
      receives zero gradient (the dead-ReLU failure mode).

Dropout sits after the activation, inside the branch (paper sec. 5.4 applies dropout
to each sublayer output; the output dropout itself is applied by
``SublayerConnection``, so what lives here is the inner dropout on the hidden layer).
"""

import torch
from torch import nn

__all__ = ["PositionwiseFeedForward"]


class PositionwiseFeedForward(nn.Module):
    r"""Two linear layers with a ReLU between them, applied per position.

    Args:
        d_model: Input and output width.
        d_ff: Inner width. The paper uses ``4 * d_model``.
        dropout: Dropout probability on the hidden activation.
        bias: Whether both projections carry bias terms. The paper's formulation
            includes them explicitly.

    Attributes:
        w_1: ``(d_model -> d_ff)`` projection.
        w_2: ``(d_ff -> d_model)`` projection.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {d_ff}")

        self.d_model = d_model
        self.d_ff = d_ff

        self.w_1 = nn.Linear(d_model, d_ff, bias=bias)
        self.w_2 = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Xavier-uniform, consistent with ``MultiHeadAttention``.

        The paper does not state an initialisation scheme; this is logged as a
        deviation. Xavier keeps the forward variance roughly stable across a
        projection, which matters more here than elsewhere because the 4x width
        change would otherwise scale activations by 2.
        """
        for projection in (self.w_1, self.w_2):
            nn.init.xavier_uniform_(projection.weight)
            if projection.bias is not None:
                nn.init.zeros_(projection.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the feed-forward network position-wise.

        Args:
            x: ``(..., d_model)``. Leading dims are untouched; in the model this is
                ``(B, L, d_model)``.

        Returns:
            Tensor of the same shape as ``x``.
        """
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"expected last dimension {self.d_model}, got {x.shape[-1]} "
                f"for input of shape {tuple(x.shape)}"
            )

        hidden = torch.relu(self.w_1(x))
        return self.w_2(self.dropout(hidden))

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, d_ff={self.d_ff}"
