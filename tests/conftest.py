"""Shared test fixtures and the project's numerical tolerance policy.

Tolerance policy
----------------
Floating-point results are compared with explicit tolerances, never with ``==``.
Even an algebraically exact identity is only reproduced to within rounding once it
passes through a BLAS matmul, whose summation order is unspecified and varies with
shape, thread count and backend. Asserting bitwise equality on such a result
produces a test that passes on one machine and fails on another, which is worse than
no test at all.

Three categories are distinguished, and every test states which it belongs to:

``assert_close``
    Algebraic identities computed in floating point. Compared with dtype-appropriate
    rtol/atol.

``assert_structurally_zero`` / exact comparisons
    Values that are exactly representable and guaranteed by construction rather than
    by arithmetic -- a softmax weight on a masked position underflows to exactly
    ``0.0``, and ``masked_fill`` blocks the gradient at that position to exactly
    ``0.0``. These may be compared exactly, and doing so is stronger than a
    tolerance: "no leakage at all" rather than "not much leakage".

``@pytest.mark.statistical``
    Properties that hold in distribution, e.g. the variance of attention logits.
    These require a fixed seed and a sample size large enough that the stated
    tolerance is comfortable. Marked so they can be excluded or re-run with
    different seeds.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from transformer.utils import load_config, seed_everything

# --- Tolerances -------------------------------------------------------------
# float32 carries ~7 decimal digits; a matmul over d_k=64 terms loses a couple.
RTOL_FP32 = 1.0e-5
ATOL_FP32 = 1.0e-6

# float64 carries ~16 digits. Used for gradcheck and for exact-algebra tests.
RTOL_FP64 = 1.0e-10
ATOL_FP64 = 1.0e-12

_TOLERANCES: dict[torch.dtype, tuple[float, float]] = {
    torch.float16: (1.0e-2, 1.0e-3),
    torch.bfloat16: (5.0e-2, 5.0e-3),
    torch.float32: (RTOL_FP32, ATOL_FP32),
    torch.float64: (RTOL_FP64, ATOL_FP64),
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"


def tolerances_for(dtype: torch.dtype) -> tuple[float, float]:
    """Return ``(rtol, atol)`` appropriate for ``dtype``."""
    try:
        return _TOLERANCES[dtype]
    except KeyError as exc:
        raise AssertionError(f"no tolerance policy defined for dtype {dtype}") from exc


def assert_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    msg: str = "",
    *,
    rtol: float | None = None,
    atol: float | None = None,
) -> None:
    """Assert two tensors agree to the tolerance for their dtype.

    Prefer this over ``torch.equal`` for anything that passed through arithmetic.
    """
    default_rtol, default_atol = tolerances_for(actual.dtype)
    torch.testing.assert_close(
        actual,
        expected,
        rtol=default_rtol if rtol is None else rtol,
        atol=default_atol if atol is None else atol,
        msg=lambda generated: f"{msg}\n{generated}" if msg else generated,
    )


def assert_structurally_zero(tensor: torch.Tensor, msg: str = "") -> None:
    """Assert every entry is exactly ``0.0``.

    Only for values that are zero by construction rather than by cancellation:
    softmax weights on masked logits (which underflow to exactly zero) and
    gradients blocked by ``masked_fill``. For these, "exactly zero" is the property
    under test -- any nonzero value, however small, is real information leakage.
    """
    if not torch.all(tensor == 0):
        worst = tensor.abs().max().item()
        raise AssertionError(
            f"{msg}\nexpected all entries to be exactly 0.0; "
            f"largest magnitude present was {worst!r}"
        )


# --- Fixtures ---------------------------------------------------------------


@pytest.fixture(autouse=True)
def _deterministic_rng() -> None:
    """Seed every RNG before each test.

    Autouse, so that no test can accidentally depend on the order in which earlier
    tests consumed random numbers.
    """
    seed_everything(1234, deterministic=False)


@pytest.fixture
def device() -> torch.device:
    """Test device. Always CPU: the test suite must run on the dev machine, which
    has no NVIDIA GPU, and property tests do not need a GPU to be meaningful."""
    return torch.device("cpu")


@pytest.fixture
def tiny_config():
    """The ``configs/tiny_debug.yaml`` configuration."""
    return load_config(CONFIG_DIR / "tiny_debug.yaml")
