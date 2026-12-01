"""Milestone M0: reproducibility primitives.

Why these matter: milestone M6 requires that resuming from a checkpoint reproduces
the loss curve, and ``docs/experiments.md`` claims each logged run is repeatable.
Both claims rest on ``seed_everything`` actually covering every RNG the training
loop touches -- Python's, NumPy's and PyTorch's. A seeding function that misses one
of them yields runs that are *almost* reproducible, which is the hardest kind of
irreproducibility to notice.
"""

from __future__ import annotations

import random

import numpy as np
import torch

from transformer.utils import resolve_device, seed_everything


def test_same_seed_reproduces_torch_tensors() -> None:
    seed_everything(7)
    first = torch.randn(32, 16)
    seed_everything(7)
    second = torch.randn(32, 16)
    assert torch.equal(first, second), "identical seeds must give identical tensors"


def test_different_seeds_give_different_tensors() -> None:
    """Guards against a seeding function that accidentally fixes the stream."""
    seed_everything(7)
    first = torch.randn(32, 16)
    seed_everything(8)
    second = torch.randn(32, 16)
    assert not torch.equal(first, second)


def test_seeding_covers_python_and_numpy_rngs() -> None:
    """All three RNGs must be seeded, not just torch's.

    Why it matters: the data pipeline (M5) shuffles with Python's ``random`` and may
    sample with NumPy. Seeding only torch would leave batch order unreproducible.
    """
    seed_everything(99)
    py_first, np_first = random.random(), np.random.rand()
    seed_everything(99)
    assert random.random() == py_first
    assert np.random.rand() == np_first


def test_module_initialisation_is_reproducible() -> None:
    """Two models built under the same seed must have identical initial weights.

    Why it matters: comparing two ablations is only valid if they start from the
    same initialisation.
    """
    seed_everything(5)
    a = torch.nn.Linear(16, 16)
    seed_everything(5)
    b = torch.nn.Linear(16, 16)
    assert torch.equal(a.weight, b.weight)
    assert torch.equal(a.bias, b.bias)


def test_resolve_device_falls_back_to_cpu() -> None:
    """``auto`` must never fail on a machine without CUDA.

    Why it matters: this project is developed on an Intel Iris Xe laptop and trained
    on Colab. The same script must run on both without a code change.
    """
    device = resolve_device("auto")
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert device.type == expected


def test_resolve_device_explicit_cpu() -> None:
    assert resolve_device("cpu").type == "cpu"


def test_deterministic_mode_is_settable() -> None:
    """``deterministic=True`` must not raise on CPU, and must be reversible."""
    seed_everything(1, deterministic=True)
    assert torch.backends.cudnn.deterministic is True
    seed_everything(1, deterministic=False)
    assert torch.backends.cudnn.benchmark is True
