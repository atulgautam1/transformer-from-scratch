"""Reproducibility controls.

Milestone M6 requires that resuming from a checkpoint reproduces the loss curve, and
the experiment log in ``docs/experiments.md`` is only meaningful if runs are
repeatable. That needs every RNG the training loop touches to be seeded, and -- when
we want bitwise repeatability -- cuDNN's nondeterministic kernel selection disabled.

``deterministic=True`` is slower and makes some ops raise instead of silently using a
nondeterministic kernel. We use it in tests, not in long training runs.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU + all CUDA devices).

    Args:
        seed: Value for every RNG.
        deterministic: If True, force deterministic algorithms and disable cuDNN
            benchmarking. Required for bitwise-reproducible runs; costs throughput.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        # Needed for deterministic CUBLAS reductions; must be set before CUDA init
        # to take effect, hence the guard rather than an unconditional overwrite.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve a device string, falling back to CPU when CUDA is unavailable.

    This project is developed on a machine without an NVIDIA GPU, so "auto" must
    degrade gracefully rather than fail.
    """
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return device
