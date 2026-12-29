"""Shared masking-token helpers for SFT and evaluation."""

from __future__ import annotations

import re
from typing import Any

MASK_TOKEN_COUNT = 300
MASK_TOKEN_PREFIX = "<|extra_"
_MASK_TOKEN_PATTERN = re.compile(r"<\|extra_\d+\|>")


def build_mask_tokens(count: int = MASK_TOKEN_COUNT) -> list[str]:
    return [f"{MASK_TOKEN_PREFIX}{index}|>" for index in range(count)]


def count_masked_positions(text: str) -> int:
    return len(_MASK_TOKEN_PATTERN.findall(str(text)))


def add_masking_tokens(tokenizer: Any, count: int = MASK_TOKEN_COUNT) -> int:
    tokens = build_mask_tokens(count)
    added = tokenizer.add_special_tokens({"additional_special_tokens": tokens})
    return int(added or 0)
