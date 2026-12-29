"""Helpers for selecting model loader families."""

from __future__ import annotations

import json
from pathlib import Path

_VISION_MODEL_MARKERS = ("vl", "vision", "visual")


def has_vision_marker(model_path: str | Path) -> bool:
    normalized = str(model_path).lower()
    return any(marker in normalized for marker in _VISION_MODEL_MARKERS)


def local_config_loads_as_language_model(model_path: str | Path) -> bool | None:
    config_path = Path(model_path) / "config.json"
    if not config_path.exists():
        return None
    with config_path.open("r", encoding="utf-8") as handle:
        model_config = json.load(handle)

    architectures = [
        str(architecture).lower()
        for architecture in model_config.get("architectures", [])
    ]
    model_type = str(model_config.get("model_type", "")).lower()
    model_identifiers = [model_type, *architectures]
    if any(
        marker in identifier
        for identifier in model_identifiers
        for marker in _VISION_MODEL_MARKERS
    ):
        return False
    return model_type in {"qwen2", "qwen3"} or any(
        architecture in {"qwen2forcausallm", "qwen3forcausallm"}
        for architecture in architectures
    )


def loads_as_language_model(
    model_path: str | Path,
    *,
    text_only: bool,
) -> bool:
    """Resolve the Unsloth loader family for a checkpoint or model path."""

    local_resolution = local_config_loads_as_language_model(model_path)
    if local_resolution is not None:
        return local_resolution
    if has_vision_marker(model_path):
        return False
    return text_only
