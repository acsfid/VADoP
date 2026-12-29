"""Collator factories for SFT training."""

from __future__ import annotations

import inspect
from typing import Any

from src.config.schema import ExperimentConfig


def _supports_kwarg(callable_obj: Any, name: str) -> bool:
    try:
        signature = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return False
    return (
        any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
        or name in signature.parameters
    )


def build_unsloth_vision_collator(
    model: Any,
    processor: Any,
    config: ExperimentConfig,
) -> Any:
    """Build Unsloth's vision collator with response-only labels when supported."""

    from unsloth.trainer import UnslothVisionDataCollator

    kwargs: dict[str, Any] = {}
    for key, value in {
        "max_seq_length": config.model.max_seq_length,
        "resize": config.model.image_size,
        "train_on_responses_only": True,
    }.items():
        if _supports_kwarg(UnslothVisionDataCollator, key):
            kwargs[key] = value

    tokenizer = getattr(processor, "tokenizer", processor)
    if not hasattr(tokenizer, "_unsloth_input_part") or not hasattr(
        tokenizer,
        "_unsloth_output_part",
    ):
        for key, value in {
            "instruction_part": "<|im_start|>user\n",
            "response_part": "<|im_start|>assistant\n",
        }.items():
            if _supports_kwarg(UnslothVisionDataCollator, key):
                kwargs[key] = value
    return UnslothVisionDataCollator(model, processor, **kwargs)
