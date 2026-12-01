"""Milestone M0: configuration loading and validation.

These are not property tests about mathematics -- they guard the claim that an
experiment is fully described by (git SHA, config file). If a config can silently
carry a typo'd key, or if ``extends`` merges wrongly, then the experiment log in
``docs/experiments.md`` records something other than what actually ran.
"""

from __future__ import annotations

import pytest

from transformer.utils import (
    ConfigError,
    DataConfig,
    InferenceConfig,
    ModelConfig,
    TrainingConfig,
    load_config,
)

from .conftest import CONFIG_DIR

ALL_CONFIGS = ["base.yaml", "big.yaml", "tiny_debug.yaml", "multi30k_small.yaml"]


@pytest.mark.parametrize("filename", ALL_CONFIGS)
def test_every_shipped_config_loads_and_validates(filename: str) -> None:
    """Every config in the repository must load and pass validation.

    Why it matters: a broken config is only discovered at training time otherwise,
    potentially after a Colab session has been spent.
    """
    config = load_config(CONFIG_DIR / filename)
    assert config.name
    assert config.model.d_model > 0


@pytest.mark.parametrize("filename", ALL_CONFIGS)
def test_d_model_divisible_by_n_heads_in_every_config(filename: str) -> None:
    """``d_model % n_heads == 0`` for every shipped config.

    Why it matters: this is the structural invariant of multi-head attention. The
    heads partition d_model; a remainder would mean dropped dimensions.
    """
    model = load_config(CONFIG_DIR / filename).model
    assert model.d_model % model.n_heads == 0
    assert model.d_k * model.n_heads == model.d_model
    assert model.d_v == model.d_k, "the paper sets d_v = d_k"


def test_paper_base_config_matches_published_hyperparameters() -> None:
    """``configs/base.yaml`` reproduces Table 3 "base" exactly.

    Why it matters: this is the reference point for the whole reproduction. If these
    numbers drift, every later comparison against the paper is meaningless.
    """
    config = load_config(CONFIG_DIR / "base.yaml")
    model, training, inference = config.model, config.training, config.inference

    assert model.d_model == 512
    assert model.n_heads == 8
    assert model.d_k == 64, "paper sets d_k = d_v = d_model / h = 64"
    assert model.n_encoder_layers == 6
    assert model.n_decoder_layers == 6
    assert model.d_ff == 2048
    assert model.dropout == pytest.approx(0.1)
    assert model.norm_position == "post", "the published architecture is post-LN"

    assert training.max_steps == 100_000
    assert training.warmup_steps == 4000
    assert training.label_smoothing == pytest.approx(0.1)
    assert training.adam_beta1 == pytest.approx(0.9)
    assert training.adam_beta2 == pytest.approx(0.98), "paper value, not torch's 0.999"
    assert training.adam_eps == pytest.approx(1e-9)

    assert inference.beam_size == 4
    assert inference.length_penalty == pytest.approx(0.6)


def test_paper_big_config_matches_published_hyperparameters() -> None:
    """``configs/big.yaml`` reproduces Table 3 "big", including d_k staying at 64."""
    model = load_config(CONFIG_DIR / "big.yaml").model
    assert model.d_model == 1024
    assert model.n_heads == 16
    assert model.d_k == 64, "big model widens d_model and h together, holding d_k fixed"
    assert model.d_ff == 4096
    assert model.dropout == pytest.approx(0.3)


def test_extends_inherits_unspecified_values() -> None:
    """A child config inherits keys it does not override.

    Why it matters: ablations are expressed as diffs. If inheritance silently
    dropped values, an ablation would differ from its baseline in more than the one
    dimension under study, invalidating the comparison.
    """
    base = load_config(CONFIG_DIR / "base.yaml")
    child = load_config(CONFIG_DIR / "multi30k_small.yaml")

    # Overridden in the child.
    assert child.model.d_model == 256 != base.model.d_model
    # Not mentioned in the child, so inherited from base.
    assert child.training.adam_beta2 == base.training.adam_beta2
    assert child.inference.beam_size == base.inference.beam_size
    assert child.model.norm_position == base.model.norm_position


def test_extends_does_not_mutate_the_parent() -> None:
    """Loading a child must not leave the parent's values changed on reload."""
    first = load_config(CONFIG_DIR / "base.yaml")
    load_config(CONFIG_DIR / "multi30k_small.yaml")
    second = load_config(CONFIG_DIR / "base.yaml")
    assert first.model.d_model == second.model.d_model == 512


def test_unknown_key_is_rejected() -> None:
    """A misspelled key must fail loudly, not be ignored.

    Why it matters: silently ignoring ``d_modell: 1024`` would run the wrong
    experiment and record the right config. This is the single most valuable
    validation in the loader.
    """
    bad = CONFIG_DIR / "_tmp_bad_key.yaml"
    bad.write_text("model:\n  d_modell: 1024\n", encoding="utf-8")
    try:
        with pytest.raises(ConfigError, match="unknown key"):
            load_config(bad)
    finally:
        bad.unlink()


def test_missing_file_is_rejected() -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(CONFIG_DIR / "does_not_exist.yaml")


def test_indivisible_d_model_is_rejected() -> None:
    """``d_model=10, n_heads=3`` must raise, with an explanatory message."""
    with pytest.raises(ConfigError, match="divisible"):
        ModelConfig(d_model=10, n_heads=3).validate()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"dropout": 1.0}, "dropout"),
        ({"attention_dropout": -0.1}, "attention_dropout"),
        ({"norm_position": "middle"}, "norm_position"),
        ({"pos_encoding": "rotary"}, "pos_encoding"),
        ({"n_heads": 0}, "n_heads"),
        ({"d_model": 0}, "d_model"),
    ],
)
def test_out_of_range_model_values_are_rejected(kwargs: dict, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        ModelConfig(**kwargs).validate()


@pytest.mark.parametrize(
    ("section", "kwargs", "match"),
    [
        ("data", {"max_tokens_per_batch": 0}, "max_tokens_per_batch"),
        ("data", {"max_seq_len": 0}, "max_seq_len"),
        ("training", {"warmup_steps": 0}, "warmup_steps"),
        ("training", {"label_smoothing": 1.0}, "label_smoothing"),
        ("training", {"grad_accum_steps": 0}, "grad_accum_steps"),
        ("inference", {"beam_size": 0}, "beam_size"),
        ("inference", {"length_penalty": -1.0}, "length_penalty"),
    ],
)
def test_out_of_range_section_values_are_rejected(
    section: str, kwargs: dict, match: str
) -> None:
    """Each config section must validate its own invariants.

    Why it matters: ``warmup_steps=0`` divides by zero inside the Noam schedule and
    ``beam_size=0`` returns no hypotheses -- both would surface as a crash deep in a
    training run rather than at load time. Validating at the boundary turns a
    mid-Colab-session failure into an immediate error message.
    """
    classes = {
        "data": DataConfig,
        "training": TrainingConfig,
        "inference": InferenceConfig,
    }
    with pytest.raises(ConfigError, match=match):
        classes[section](**kwargs).validate()


def test_circular_extends_is_detected() -> None:
    """A cycle in ``extends`` must raise rather than recurse forever."""
    first = CONFIG_DIR / "_tmp_cycle_a.yaml"
    second = CONFIG_DIR / "_tmp_cycle_b.yaml"
    first.write_text("extends: _tmp_cycle_b.yaml\n", encoding="utf-8")
    second.write_text("extends: _tmp_cycle_a.yaml\n", encoding="utf-8")
    try:
        with pytest.raises(ConfigError, match="circular"):
            load_config(first)
    finally:
        first.unlink()
        second.unlink()


def test_non_mapping_yaml_is_rejected() -> None:
    """A YAML list or scalar is not a valid config."""
    bad = CONFIG_DIR / "_tmp_not_mapping.yaml"
    bad.write_text("- one\n- two\n", encoding="utf-8")
    try:
        with pytest.raises(ConfigError, match="mapping"):
            load_config(bad)
    finally:
        bad.unlink()


def test_unknown_top_level_key_is_rejected() -> None:
    bad = CONFIG_DIR / "_tmp_bad_top.yaml"
    bad.write_text("learning_rate: 0.1\n", encoding="utf-8")
    try:
        with pytest.raises(ConfigError, match="top-level"):
            load_config(bad)
    finally:
        bad.unlink()


def test_empty_config_falls_back_to_defaults() -> None:
    """An empty file must yield the default configuration, named after the file."""
    empty = CONFIG_DIR / "_tmp_empty.yaml"
    empty.write_text("", encoding="utf-8")
    try:
        config = load_config(empty)
        assert config.name == "_tmp_empty"
        assert config.model.d_model == 512
    finally:
        empty.unlink()
