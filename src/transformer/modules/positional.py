r"""Positional encoding (paper sec. 3.5).

Self-attention is permutation-equivariant: ``softmax(QK^T/sqrt(d_k))V`` contains no
reference to position, so permuting the input rows permutes the output rows and
nothing else. Without positional information the model literally cannot distinguish
"the cat sat on the mat" from "the mat sat on the cat". Position must therefore be
injected into the representation itself, and the paper does so by ADDING a
position-dependent vector to the token embedding.

===============================================================================
1. The sinusoidal encoding
===============================================================================

    PE(pos, 2i)     = sin( pos / 10000^(2i/d_model) )
    PE(pos, 2i+1)   = cos( pos / 10000^(2i/d_model) )

for pos = 0, 1, 2, ... and i = 0 .. d_model/2 - 1. Write the i-th angular frequency
as

    omega_i = 1 / 10000^(2i/d_model)

so dimension pair i is the 2-vector ``(sin(pos * omega_i), cos(pos * omega_i))``. The
encoding is thus d_model/2 independent clocks read in parallel, with wavelengths
2*pi/omega_i forming a geometric progression from 2*pi (i = 0, the fastest) to
2*pi*10000 (i = d_model/2 - 1, the slowest). The fast clocks distinguish adjacent
positions; the slow ones carry absolute position across a long sequence.

-------------------------------------------------------------------------------
1.1 Computed in log space
-------------------------------------------------------------------------------

``10000^(2i/d_model)`` overflows the naive way for large exponents, so the divisor is
built as

    omega_i = exp( -(2i/d_model) * log(10000) )

which is the same number computed stably. ``test_sinusoidal_matches_closed_form``
checks the result against the literal formula evaluated in float64.

-------------------------------------------------------------------------------
1.2 Property: the norm is constant
-------------------------------------------------------------------------------

    ||PE(pos)||^2 = sum_i [ sin^2(pos*omega_i) + cos^2(pos*omega_i) ]
                  = sum_i 1
                  = d_model / 2

by the Pythagorean identity, once per dimension pair. So every positional vector
lies on a sphere of radius sqrt(d_model/2), independent of pos -- the encoding adds
no magnitude information, only direction. This is the first thing to test, because a
mis-indexed ``sin``/``cos`` interleaving (writing both halves with ``sin``, a common
slip) breaks it immediately: the norm then wobbles with pos instead of being
constant.

Note the consequence for the embedding scale: at d_model = 512 the positional vector
has norm sqrt(256) = 16, while an ``nn.Embedding`` row initialised from N(0, 1) has
expected norm sqrt(512) ~ 22.6. Comparable -- but only because the embeddings are
multiplied by sqrt(d_model); see ``embeddings.py``.

-------------------------------------------------------------------------------
1.3 Property: relative position is a linear map (the paper's actual claim)
-------------------------------------------------------------------------------

The paper's stated motivation is that "for any fixed offset k, PE(pos+k) can be
represented as a linear function of PE(pos)". Concretely, for dimension pair i, the
angle-addition formulae give

    sin(theta + phi) = sin(theta) cos(phi) + cos(theta) sin(phi)
    cos(theta + phi) = cos(theta) cos(phi) - sin(theta) sin(phi)

With theta = pos*omega_i and phi = k*omega_i this is exactly a 2-D rotation:

    [ PE(pos+k, 2i)   ]   [ cos(k w_i)   sin(k w_i) ] [ PE(pos, 2i)   ]
    [ PE(pos+k, 2i+1) ] = [ -sin(k w_i)  cos(k w_i) ] [ PE(pos, 2i+1) ]

So PE(pos+k) = R(k) PE(pos) where R(k) is block-diagonal with d_model/2 rotation
blocks, and crucially R(k) DOES NOT DEPEND ON pos. A linear projection inside
attention can therefore learn to attend "three tokens back" uniformly, at any
absolute position. ``test_relative_position_is_a_pos_independent_rotation`` builds
R(k) from k alone and asserts it maps PE(pos) to PE(pos+k) for every pos.

A corollary that is cheaper to test and nearly as sharp:

    <PE(pos), PE(pos+k)> = sum_i [ sin(a)sin(a + k w_i) + cos(a)cos(a + k w_i) ]
                         = sum_i cos(k w_i)                    (a = pos*omega_i)

using cos(x - y) = cos x cos y + sin x sin y. The dot product depends only on the
offset k, never on pos -- the encoding's geometry is translation-invariant.
``test_dot_product_depends_only_on_offset`` asserts this across many (pos, k) pairs.

-------------------------------------------------------------------------------
1.4 Why sinusoids rather than learned vectors
-------------------------------------------------------------------------------

The paper tried both (Table 3, row E) and reports "nearly identical results". It
keeps the sinusoids for one reason: they extrapolate. The table is a closed form, so
a position never seen in training still gets a sensible encoding, whereas a learned
table has no row for it at all. ``LearnedPositionalEncoding`` is provided here so the
ablation is reproducible, and it raises rather than reading out of bounds.

===============================================================================
2. Where dropout goes
===============================================================================

Paper sec. 5.4: "we apply dropout to the sums of the embeddings and the positional
encodings in both the encoder and decoder stacks." The dropout therefore belongs
HERE, after the addition, and not inside the embedding module -- it is applied once
to the sum, not twice to the parts.
"""

import math

import torch
from torch import nn

__all__ = ["LearnedPositionalEncoding", "SinusoidalPositionalEncoding", "sinusoidal_table"]


def sinusoidal_table(max_seq_len: int, d_model: int, *, base: float = 10000.0) -> torch.Tensor:
    r"""Build the sinusoidal positional encoding table.

    Separated from the module so the tests can obtain the raw table without
    constructing an ``nn.Module``, and so the closed-form comparison has something
    to compare against.

    Args:
        max_seq_len: Number of positions to tabulate.
        d_model: Feature width. Must be even: the encoding pairs each ``sin`` with a
            ``cos`` at the same frequency, so an odd width has no consistent reading.
        base: The ``10000`` of the paper. Exposed because the frequency geometry is
            the one hyperparameter of the scheme worth ablating.

    Returns:
        ``(max_seq_len, d_model)`` float32 tensor; row ``pos`` is ``PE(pos)``.
    """
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
    if d_model <= 0:
        raise ValueError(f"d_model must be positive, got {d_model}")
    if d_model % 2 != 0:
        raise ValueError(
            f"d_model must be even, got {d_model}: the sinusoidal encoding assigns "
            "each frequency a (sin, cos) pair of dimensions, so an odd width would "
            "leave one dimension without its partner."
        )
    if base <= 1.0:
        raise ValueError(f"base must be greater than 1, got {base}")

    position = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)  # (L, 1)
    even_index = torch.arange(0, d_model, 2, dtype=torch.float32)  # (d_model/2,)

    # omega_i = exp(-(2i/d_model) * log(base)), i.e. 1 / base^(2i/d_model) in log
    # space. See docstring 1.1.
    omega = torch.exp(-(even_index / d_model) * math.log(base))  # (d_model/2,)

    angles = position * omega  # (L, d_model/2), angles[pos, i] = pos * omega_i
    table = torch.zeros(max_seq_len, d_model, dtype=torch.float32)
    table[:, 0::2] = torch.sin(angles)
    table[:, 1::2] = torch.cos(angles)
    return table


class SinusoidalPositionalEncoding(nn.Module):
    r"""Fixed sinusoidal positional encoding (paper sec. 3.5).

    Adds ``PE[:L]`` to its input and applies dropout to the sum.

    The table is a non-persistent buffer: it carries no learnable state and is fully
    determined by ``(max_seq_len, d_model, base)``, so writing it into every
    checkpoint would waste space and, worse, would let a stale table survive a change
    to those constants. It still moves with ``.to(device)``, which is the reason to
    register it as a buffer rather than keep a bare tensor attribute.

    Args:
        d_model: Feature width. Must be even.
        max_seq_len: Largest position to tabulate. Inputs longer than this raise.
        dropout: Dropout probability on the (embedding + positional) sum.
        base: The ``10000`` of the paper.
    """

    def __init__(
        self,
        d_model: int,
        max_seq_len: int = 512,
        dropout: float = 0.0,
        base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.base = base

        table = sinusoidal_table(max_seq_len, d_model, base=base)
        self.register_buffer("pe", table, persistent=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encodings to ``x``.

        Args:
            x: ``(B, L, d_model)`` scaled token embeddings.

        Returns:
            ``(B, L, d_model)``.
        """
        if x.dim() != 3:
            raise ValueError(f"expected a 3-D (B, L, d_model) input, got shape {tuple(x.shape)}")
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"expected last dimension {self.d_model}, got {x.shape[-1]} "
                f"for input of shape {tuple(x.shape)}"
            )

        seq_len = x.shape[1]
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}: "
                "the positional table has no row for those positions. Raise "
                "ModelConfig.max_seq_len."
            )

        # pe is (max_seq_len, d_model); the leading batch axis broadcasts.
        return self.dropout(x + self.pe[:seq_len])

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, max_seq_len={self.max_seq_len}, base={self.base}"


class LearnedPositionalEncoding(nn.Module):
    r"""Learned positional embeddings (paper Table 3, row E).

    The ablation arm: an ``nn.Embedding`` over positions instead of a closed form.
    Reported in the paper as "nearly identical" in quality, and kept here so that
    claim is reproducible rather than taken on trust. Unlike the sinusoidal version
    it cannot extrapolate past ``max_seq_len`` -- there is no row to read -- which is
    the paper's stated reason for preferring sinusoids.

    Args:
        d_model: Feature width. Need not be even: there are no ``sin``/``cos`` pairs.
        max_seq_len: Number of position rows.
        dropout: Dropout probability on the (embedding + positional) sum.
    """

    def __init__(self, d_model: int, max_seq_len: int = 512, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.pe = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Normal(0, 0.02), the convention for learned position tables.

        Deliberately smaller than the ``N(0, 1)`` of a default ``nn.Embedding``: this
        vector is added to an embedding already scaled by sqrt(d_model), and the
        sinusoidal arm it replaces has per-entry magnitude at most 1.
        """
        nn.init.normal_(self.pe.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add learned positional embeddings to ``x``.

        Args:
            x: ``(B, L, d_model)`` scaled token embeddings.

        Returns:
            ``(B, L, d_model)``.
        """
        if x.dim() != 3:
            raise ValueError(f"expected a 3-D (B, L, d_model) input, got shape {tuple(x.shape)}")
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"expected last dimension {self.d_model}, got {x.shape[-1]} "
                f"for input of shape {tuple(x.shape)}"
            )

        seq_len = x.shape[1]
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}: a "
                "learned position table cannot extrapolate (paper sec. 3.5)."
            )

        positions = torch.arange(seq_len, device=x.device)
        return self.dropout(x + self.pe(positions))

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, max_seq_len={self.max_seq_len}"
