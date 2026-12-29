"""YAML config loading for controlled SFT experiments."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from src.config.schema import ExperimentConfig


def _deep_merge(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], Mapping)
            and isinstance(value, Mapping)
        ):
            merged[key] = _deep_merge(merged[key], value)
            continue
        merged[key] = value
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    if path.is_dir():
        raise IsADirectoryError(f"Expected YAML file but got directory: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping YAML at {path}")
    return data


def load_experiment_config(
    config_path: str | Path,
    shared_config_path: str | Path | None = None,
) -> ExperimentConfig:
    """Load shared config and merge an experiment-specific override."""

    path = Path(config_path)
    shared_path = (
        Path(shared_config_path)
        if shared_config_path is not None
        else path.parent / "shared.yaml"
    )
    if not shared_path.exists():
        raise FileNotFoundError(f"Shared config not found: {shared_path}")
    if not path.exists():
        raise FileNotFoundError(f"Experiment config not found: {path}")

    payload = _deep_merge(_read_yaml(shared_path), _read_yaml(path))
    config = ExperimentConfig.from_dict(payload)
    config.config_path = path
    return config
