"""Typed, validated configuration loaded from YAML.

Design rule for this project: **no magic numbers in code**. Every architectural or
training hyperparameter lives in a YAML file under ``configs/``, so an experiment is
fully described by the pair (git SHA, config file). The dataclasses below mirror the
YAML structure and validate the invariants the paper's architecture requires -- most
importantly ``d_model % n_heads == 0``, because multi-head attention *splits* the model
dimension across heads rather than adding capacity (Vaswani et al. 2017, sec. 3.2.2).

A config may inherit from another via a top-level ``extends:`` key, so an ablation is
expressed as a diff against a base config instead of a copied file.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a configuration file is structurally or semantically invalid."""


@dataclass
class ModelConfig:
    """Architecture hyperparameters.

    Paper reference values (sec. 3, Table 3 "base" row):
        d_model=512, n_heads=8, n_layers=6, d_ff=2048, dropout=0.1
    """

    vocab_size: int = 32000
    d_model: int = 512
    n_heads: int = 8
    n_encoder_layers: int = 6
    n_decoder_layers: int = 6
    d_ff: int = 2048
    max_seq_len: int = 512

    dropout: float = 0.1
    """Dropout on each sublayer output and on the (embedding + positional) sum."""

    attention_dropout: float = 0.1
    """Dropout applied to the attention weight matrix after softmax."""

    norm_position: str = "post"
    """"post" = LayerNorm(x + Sublayer(x)), exactly as published. "pre" =
    x + Sublayer(LayerNorm(x)), which trains without warmup (deviation D6)."""

    pos_encoding: str = "sinusoidal"
    """"sinusoidal" (paper default) or "learned" (paper Table 3, row E)."""

    share_embeddings: bool = True
    """Tie source embedding, target embedding and the pre-softmax projection
    (sec. 3.4). Valid only with a shared source/target vocabulary."""

    bias: bool = True
    """Whether attention/FFN projections carry bias terms. The paper's FFN
    formulation includes biases; attention biases are left unspecified."""

    @property
    def d_k(self) -> int:
        """Per-head query/key dimension: ``d_model / h``. The paper sets d_k = d_v."""
        return self.d_model // self.n_heads

    @property
    def d_v(self) -> int:
        """Per-head value dimension. Equal to ``d_k`` in the paper."""
        return self.d_model // self.n_heads

    def validate(self) -> None:
        if self.d_model <= 0:
            raise ConfigError(f"d_model must be positive, got {self.d_model}")
        if self.n_heads <= 0:
            raise ConfigError(f"n_heads must be positive, got {self.n_heads}")
        if self.d_model % self.n_heads != 0:
            raise ConfigError(
                f"d_model ({self.d_model}) must be divisible by n_heads "
                f"({self.n_heads}): multi-head attention splits d_model into h "
                f"subspaces of size d_model/h, so the division must be exact."
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ConfigError(f"dropout must be in [0, 1), got {self.dropout}")
        if not 0.0 <= self.attention_dropout < 1.0:
            raise ConfigError(
                f"attention_dropout must be in [0, 1), got {self.attention_dropout}"
            )
        if self.norm_position not in ("post", "pre"):
            raise ConfigError(
                f"norm_position must be 'post' or 'pre', got {self.norm_position!r}"
            )
        if self.pos_encoding not in ("sinusoidal", "learned"):
            raise ConfigError(
                f"pos_encoding must be 'sinusoidal' or 'learned', got {self.pos_encoding!r}"
            )


@dataclass
class DataConfig:
    """Corpus and tokenizer settings. Consumed from M5 onward."""

    dataset: str = "multi30k"
    src_lang: str = "en"
    tgt_lang: str = "de"
    data_dir: str = "data"
    tokenizer_path: str = "data/tokenizer"
    vocab_size: int = 10000
    shared_vocab: bool = True

    max_tokens_per_batch: int = 4096
    """Token-based batching. Paper sec. 5.1 uses ~25000 source + 25000 target tokens."""

    max_seq_len: int = 128

    pad_token: str = "<pad>"
    bos_token: str = "<bos>"
    eos_token: str = "<eos>"
    unk_token: str = "<unk>"

    def validate(self) -> None:
        if self.max_tokens_per_batch <= 0:
            raise ConfigError("max_tokens_per_batch must be positive")
        if self.max_seq_len <= 0:
            raise ConfigError("max_seq_len must be positive")


@dataclass
class TrainingConfig:
    """Optimizer, schedule and loop settings (paper sec. 5.3, 5.4)."""

    max_steps: int = 100000
    warmup_steps: int = 4000
    """Paper value. The Noam schedule peaks exactly at this step."""

    label_smoothing: float = 0.1

    adam_beta1: float = 0.9
    adam_beta2: float = 0.98
    """Paper value. Note this is NOT the PyTorch default of 0.999."""
    adam_eps: float = 1e-9

    grad_accum_steps: int = 1
    grad_clip: float | None = None
    """Not in the paper; available as a stability aid (logged as a deviation)."""

    use_amp: bool = False
    """Mixed precision (deviation D3). Off by default for faithful fp32 behaviour."""

    log_every: int = 50
    eval_every: int = 1000
    save_every: int = 1000
    keep_last_n_checkpoints: int = 5
    output_dir: str = "experiments"

    def validate(self) -> None:
        if self.warmup_steps <= 0:
            raise ConfigError("warmup_steps must be positive: the Noam schedule divides by it")
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ConfigError("label_smoothing must be in [0, 1)")
        if self.grad_accum_steps < 1:
            raise ConfigError("grad_accum_steps must be >= 1")


@dataclass
class InferenceConfig:
    """Decoding settings (paper sec. 6.1)."""

    beam_size: int = 4
    length_penalty: float = 0.6
    """Alpha in the GNMT length penalty ((5+L)/6)^alpha. Paper uses 0.6."""

    max_decode_len_offset: int = 50
    """Paper caps output length at input length + 50."""

    use_kv_cache: bool = True
    """Not in the paper (deviation D7); tested for equivalence to full recompute."""

    def validate(self) -> None:
        if self.beam_size < 1:
            raise ConfigError("beam_size must be >= 1 (beam_size=1 is greedy decoding)")
        if self.length_penalty < 0.0:
            raise ConfigError("length_penalty must be non-negative")


@dataclass
class Config:
    """Root configuration object."""

    name: str = "unnamed"
    seed: int = 42
    deterministic: bool = False
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    def validate(self) -> Config:
        for f in fields(self):
            value = getattr(self, f.name)
            if is_dataclass(value):
                value.validate()
        return self


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

_SECTIONS: dict[str, type] = {
    "model": ModelConfig,
    "data": DataConfig,
    "training": TrainingConfig,
    "inference": InferenceConfig,
}

_TOP_LEVEL_KEYS = {"name", "seed", "deterministic"}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base``, returning a new dict."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _build_section(cls: type, raw: dict[str, Any], section: str) -> Any:
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ConfigError(
            f"unknown key(s) in section {section!r}: {sorted(unknown)}. "
            f"Valid keys: {sorted(known)}"
        )
    return cls(**raw)


def load_config_dict(path: str | Path, _seen: frozenset[Path] = frozenset()) -> dict[str, Any]:
    """Load a YAML config into a plain dict, resolving any ``extends:`` chain."""
    path = Path(path).resolve()
    if path in _seen:
        raise ConfigError(f"circular 'extends' chain involving {path}")
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"config must be a YAML mapping, got {type(raw).__name__}")

    parent_ref = raw.pop("extends", None)
    if parent_ref is None:
        return raw

    parent_path = (path.parent / parent_ref).resolve()
    parent = load_config_dict(parent_path, _seen | {path})
    return _deep_merge(parent, raw)


def load_config(path: str | Path) -> Config:
    """Load, merge, type-check and validate a configuration file."""
    raw = load_config_dict(path)

    unknown_top = set(raw) - set(_SECTIONS) - _TOP_LEVEL_KEYS
    if unknown_top:
        raise ConfigError(f"unknown top-level key(s): {sorted(unknown_top)}")

    sections = {
        key: _build_section(cls, raw.get(key) or {}, key) for key, cls in _SECTIONS.items()
    }
    config = Config(
        name=raw.get("name", Path(path).stem),
        seed=raw.get("seed", 42),
        deterministic=raw.get("deterministic", False),
        **sections,
    )
    return config.validate()
