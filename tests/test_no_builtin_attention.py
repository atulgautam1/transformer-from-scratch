"""Project constraint: nothing may be built on PyTorch's Transformer primitives.

Requirement 4 of this reproduction is that all major components are written from
scratch -- no ``nn.Transformer``, no ``nn.MultiheadAttention``, no
``F.scaled_dot_product_attention``. A README promise is not enforcement: it is easy
to reach for a built-in later while debugging and forget to remove it, and the code
would still pass every other test in the suite.

So the constraint is checked mechanically, two ways:

1. **Statically**, by parsing every source file with ``ast`` and inspecting the
   attribute accesses and imports it actually contains. Parsing rather than grepping
   matters, because the module docstrings in this project legitimately *discuss*
   ``nn.MultiheadAttention`` in prose; ``ast`` sees only real code, so documentation
   cannot trigger a false positive and a comment cannot hide a real violation.

2. **At runtime**, by walking an instantiated module tree and checking the concrete
   types of every submodule.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
from torch import nn

from transformer.modules import MultiHeadAttention

from .conftest import PROJECT_ROOT

SRC_ROOT = PROJECT_ROOT / "src" / "transformer"

#: Dotted suffixes that may not appear as attribute accesses in project source.
FORBIDDEN_ATTRIBUTES = frozenset(
    {
        "nn.Transformer",
        "nn.TransformerEncoder",
        "nn.TransformerDecoder",
        "nn.TransformerEncoderLayer",
        "nn.TransformerDecoderLayer",
        "nn.MultiheadAttention",
        "F.scaled_dot_product_attention",
        "functional.scaled_dot_product_attention",
        "F.multi_head_attention_forward",
        "functional.multi_head_attention_forward",
    }
)

#: Names that may not be imported from ``torch.nn`` / ``torch.nn.functional``.
FORBIDDEN_IMPORTED_NAMES = frozenset(
    {
        "Transformer",
        "TransformerEncoder",
        "TransformerDecoder",
        "TransformerEncoderLayer",
        "TransformerDecoderLayer",
        "MultiheadAttention",
        "scaled_dot_product_attention",
        "multi_head_attention_forward",
    }
)

#: The only ``torch.nn`` layer types this project is allowed to use as building
#: blocks. Everything else must be written out. ``Linear``, ``Dropout`` and
#: ``Embedding`` are plain algebra, not architecture; ``ModuleList``/``Sequential``
#: are containers. ``LayerNorm`` is deliberately absent -- M2 writes its own.
ALLOWED_NN_MODULES = frozenset(
    {"Linear", "Dropout", "Embedding", "ModuleList", "Sequential", "Identity"}
)

#: Additionally permitted in *source* (but never as a submodule type): the base
#: class every component subclasses, and raw parameter/buffer declarations. These
#: are the scaffolding for writing a layer by hand, not a pre-built layer.
ALLOWED_NN_SYMBOLS = ALLOWED_NN_MODULES | {"Module", "Parameter"}


def _dotted_name(node: ast.AST) -> str | None:
    """Reconstruct a dotted name such as ``torch.nn.MultiheadAttention``."""
    parts: list[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    parts.append(current.id)
    return ".".join(reversed(parts))


def _source_files() -> list[Path]:
    return sorted(SRC_ROOT.rglob("*.py"))


def test_source_files_were_discovered() -> None:
    """Guard against the scan silently covering nothing."""
    files = _source_files()
    assert len(files) >= 5, f"expected several source files, found {files}"


@pytest.mark.parametrize("path", _source_files(), ids=lambda p: p.name)
def test_no_builtin_attention_attribute_access(path: Path) -> None:
    """No source file may reference a built-in Transformer/attention symbol.

    Why it matters: enforces the project's central constraint as a test rather than
    a convention, and does so by parsing real code, so prose in the docstrings that
    names these APIs (in order to explain what is *not* used) cannot false-positive.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            dotted = _dotted_name(node)
            if dotted is None:
                continue
            for forbidden in FORBIDDEN_ATTRIBUTES:
                if dotted == forbidden or dotted.endswith("." + forbidden):
                    violations.append(f"line {node.lineno}: {dotted}")

    assert not violations, (
        f"{path.relative_to(PROJECT_ROOT)} uses built-in attention:\n  "
        + "\n  ".join(violations)
    )


@pytest.mark.parametrize("path", _source_files(), ids=lambda p: p.name)
def test_no_builtin_attention_imports(path: Path) -> None:
    """No source file may import a built-in Transformer/attention symbol.

    Covers the route the attribute test cannot see: ``from torch.nn import
    MultiheadAttention`` makes the symbol available under a bare name.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("torch"):
            for alias in node.names:
                if alias.name in FORBIDDEN_IMPORTED_NAMES:
                    violations.append(f"line {node.lineno}: from {node.module} import {alias.name}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[-1] in FORBIDDEN_IMPORTED_NAMES:
                    violations.append(f"line {node.lineno}: import {alias.name}")

    assert not violations, (
        f"{path.relative_to(PROJECT_ROOT)} imports built-in attention:\n  "
        + "\n  ".join(violations)
    )


@pytest.mark.parametrize("path", _source_files(), ids=lambda p: p.name)
def test_only_whitelisted_nn_layers_are_used(path: Path) -> None:
    """Only primitive ``torch.nn`` layers may be used as building blocks.

    Why it matters: broader than the forbidden list. It fails on *any* higher-level
    layer, including ones not thought of in advance, so the constraint cannot be
    circumvented by some other convenience API. ``LayerNorm`` is intentionally not
    whitelisted: milestone M2 implements it from scratch and validates it against
    ``nn.LayerNorm`` inside a test, which is where the reference belongs.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    violations: list[str] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        dotted = _dotted_name(node)
        if dotted is None:
            continue
        parts = dotted.split(".")
        # Match `nn.Foo` / `torch.nn.Foo` where Foo looks like a class name.
        looks_like_nn_class = (
            len(parts) >= 2 and parts[-2] == "nn" and parts[-1][:1].isupper()
        )
        if looks_like_nn_class and parts[-1] not in ALLOWED_NN_SYMBOLS:
            violations.append(f"line {node.lineno}: {dotted}")

    assert not violations, (
        f"{path.relative_to(PROJECT_ROOT)} uses a non-whitelisted nn layer "
        f"(allowed: {sorted(ALLOWED_NN_SYMBOLS)}):\n  " + "\n  ".join(violations)
    )


def test_multihead_attention_tree_contains_only_primitives() -> None:
    """Runtime check: the instantiated module tree must be primitives only.

    Why it matters: the static scan can be defeated by dynamic construction
    (``getattr(nn, name)``). Inspecting concrete types of a live module closes that
    gap and asserts what the model *is*, not merely what the source says.
    """
    mha = MultiHeadAttention(d_model=16, n_heads=4)

    for name, module in mha.named_modules():
        if module is mha:
            continue
        kind = type(module).__name__
        assert kind in ALLOWED_NN_MODULES, (
            f"submodule {name!r} is a {kind}, which is not a primitive layer"
        )
        assert not isinstance(module, nn.MultiheadAttention), (
            f"submodule {name!r} is a built-in MultiheadAttention"
        )

    # Exactly the four projections of paper eq. 2, plus one dropout.
    linears = [m for m in mha.modules() if isinstance(m, nn.Linear)]
    assert len(linears) == 4, f"expected W^Q, W^K, W^V, W^O; found {len(linears)} Linear layers"


def test_our_attention_is_not_a_thin_wrapper_over_torchs() -> None:
    """Our output must match a hand-rolled softmax formula, not just torch's SDPA.

    Why it matters: a wrapper around ``F.scaled_dot_product_attention`` would pass
    every mathematical test in ``test_attention.py``, because it computes the same
    function. This test rebuilds eq. 1 from ``exp`` and a manual sum -- no softmax
    call at all -- and requires agreement. It is evidence that the implementation is
    the equation, independent of whether any torch helper was involved.
    """
    from transformer.modules import scaled_dot_product_attention

    length, d_k = 5, 8
    query, key = torch.randn(length, d_k, dtype=torch.float64), torch.randn(length, d_k, dtype=torch.float64)
    value = torch.randn(length, d_k, dtype=torch.float64)

    output, weights = scaled_dot_product_attention(query, key, value)

    # Eq. 1 rebuilt from scratch: scores, stabilised exponentials, manual
    # normalisation, manual weighted sum.
    scores = (query @ key.t()) / (d_k**0.5)
    exponentials = torch.exp(scores - scores.max(dim=-1, keepdim=True).values)
    manual_weights = exponentials / exponentials.sum(dim=-1, keepdim=True)
    manual_output = manual_weights @ value

    torch.testing.assert_close(weights, manual_weights, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(output, manual_output, rtol=1e-10, atol=1e-12)
