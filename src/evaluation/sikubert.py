"""Shared utilities for SikuBERT contextual semantic evaluation."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from tqdm import tqdm

MASK_TOKEN_PATTERN = re.compile(r"<\|extra_\d+\|>")


@dataclass(frozen=True)
class CharacterCompatibility:
    character: str
    compatible: bool
    reason: str
    token_ids: tuple[int, ...]
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class RestoredPage:
    text: str
    character_offsets: dict[str, int]


@dataclass(frozen=True)
class FocalWindow:
    input_ids: tuple[int, ...]
    focal_token_index: int
    content_start: int
    content_end: int


@dataclass(frozen=True)
class TokenizedPage:
    input_ids: tuple[int, ...]
    offsets: tuple[tuple[int, int], ...]


def parse_target_characters(target_text: str) -> list[tuple[str, str]]:
    """Parse ordered, unique ``(mask marker, following character)`` pairs."""

    text = str(target_text)
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for match in MASK_TOKEN_PATTERN.finditer(text):
        marker = match.group(0)
        if marker in seen:
            raise ValueError(f"Duplicate target marker {marker!r}.")
        if match.end() >= len(text):
            raise ValueError(f"Target marker {marker!r} has no following character.")
        character = text[match.end()]
        if character == "<" and MASK_TOKEN_PATTERN.match(text, match.end()):
            raise ValueError(f"Target marker {marker!r} has no following character.")
        pairs.append((marker, character))
        seen.add(marker)
    return pairs


def restore_input_text(
    input_text: str,
    target_pairs: Sequence[tuple[str, str]],
) -> RestoredPage:
    """Replace every input marker with ground truth and record its offset."""

    targets = dict(target_pairs)
    marker_counts: dict[str, int] = {}
    pieces: list[str] = []
    offsets: dict[str, int] = {}
    output_length = 0
    cursor = 0
    for match in MASK_TOKEN_PATTERN.finditer(str(input_text)):
        marker = match.group(0)
        marker_counts[marker] = marker_counts.get(marker, 0) + 1
        if marker not in targets:
            raise ValueError(f"Input marker {marker!r} is absent from target_text.")
        prefix = str(input_text)[cursor : match.start()]
        pieces.extend((prefix, targets[marker]))
        output_length += len(prefix)
        offsets[marker] = output_length
        output_length += 1
        cursor = match.end()
    pieces.append(str(input_text)[cursor:])

    duplicates = sorted(marker for marker, count in marker_counts.items() if count != 1)
    if duplicates:
        raise ValueError(f"Input markers must be unique; found {duplicates[0]!r}.")
    missing = [marker for marker, _ in target_pairs if marker not in marker_counts]
    if missing:
        raise ValueError(f"Target marker {missing[0]!r} is absent from input_text.")
    return RestoredPage("".join(pieces), offsets)


def _token_strings(tokenizer: Any, token_ids: Sequence[int]) -> tuple[str, ...]:
    tokens = tokenizer.convert_ids_to_tokens(list(token_ids))
    if isinstance(tokens, str):
        return (tokens,)
    return tuple(str(token) for token in tokens)


def validate_character(tokenizer: Any, character: object) -> CharacterCompatibility:
    """Check that a character has one stable, non-special SikuBERT token."""

    if not isinstance(character, str) or len(character) != 1:
        value = character if isinstance(character, str) else str(character)
        return CharacterCompatibility(value, False, "not_one_character", (), ())

    encoded = tokenizer(character, add_special_tokens=False)
    token_ids = tuple(int(value) for value in encoded["input_ids"])
    tokens = _token_strings(tokenizer, token_ids)
    if not token_ids:
        return CharacterCompatibility(character, False, "zero_tokens", token_ids, tokens)
    if len(token_ids) != 1:
        return CharacterCompatibility(character, False, "multiple_tokens", token_ids, tokens)
    token_id = token_ids[0]
    if token_id == getattr(tokenizer, "unk_token_id", None):
        return CharacterCompatibility(character, False, "unknown_token", token_ids, tokens)
    if token_id in set(getattr(tokenizer, "all_special_ids", ())):
        return CharacterCompatibility(character, False, "special_token", token_ids, tokens)
    decoded = tokenizer.decode(
        [token_id],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    if decoded != character:
        return CharacterCompatibility(
            character,
            False,
            "round_trip_mismatch",
            token_ids,
            tokens,
        )
    return CharacterCompatibility(character, True, "compatible", token_ids, tokens)


def load_character_vocabulary(path: str | Path) -> tuple[str, dict[str, Any]]:
    """Load and structurally validate the FPHDR character-vocabulary JSONL."""

    vocab_path = Path(path)
    nonempty = [
        line
        for line in vocab_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(nonempty) != 1:
        raise ValueError(f"{vocab_path} must contain exactly one JSON object line.")
    try:
        payload = json.loads(nonempty[0])
    except json.JSONDecodeError as exc:
        raise ValueError(f"{vocab_path} is not valid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{vocab_path} must contain a JSON object.")
    characters = payload.get("characters")
    declared = payload.get("total_unique_characters")
    if not isinstance(characters, str):
        raise ValueError("Vocabulary field 'characters' must be a string.")
    if not isinstance(declared, int):
        raise ValueError("Vocabulary field 'total_unique_characters' must be an integer.")
    if declared != len(characters):
        raise ValueError(
            "Vocabulary declared count does not match the character-string length: "
            f"{declared} != {len(characters)}."
        )
    if len(set(characters)) != len(characters):
        raise ValueError("Vocabulary contains duplicate characters.")
    return characters, payload


def validate_vocabulary(
    tokenizer: Any,
    characters: Iterable[str],
    *,
    show_progress: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    """Return compatible characters and a serializable validation report."""

    compatible: list[str] = []
    reason_counts: dict[str, int] = {}
    incompatible: list[dict[str, Any]] = []
    total = 0
    iterator = tqdm(
        characters,
        desc="Validating SikuBERT vocabulary",
        unit="character",
        disable=not show_progress,
    )
    for character in iterator:
        total += 1
        result = validate_character(tokenizer, character)
        reason_counts[result.reason] = reason_counts.get(result.reason, 0) + 1
        if result.compatible:
            compatible.append(character)
        else:
            incompatible.append(asdict(result))
    return compatible, {
        "total_characters": total,
        "compatible_characters": len(compatible),
        "incompatible_characters": total - len(compatible),
        "reason_counts": reason_counts,
        "incompatible": incompatible,
    }


def build_focal_window(
    tokenizer: Any,
    restored_text: str,
    focal_character_offset: int,
    *,
    max_position_embeddings: int = 512,
) -> FocalWindow:
    """Build a centered BERT window and locate the focal character token."""

    if max_position_embeddings < 3:
        raise ValueError("max_position_embeddings must be at least 3.")
    tokenized = tokenize_restored_page(tokenizer, restored_text)
    return build_focal_window_from_tokens(
        tokenizer,
        tokenized,
        focal_character_offset,
        max_position_embeddings=max_position_embeddings,
    )


def tokenize_restored_page(tokenizer: Any, restored_text: str) -> TokenizedPage:
    """Tokenize a restored page once while retaining character offsets."""

    encoded = tokenizer(
        restored_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    return TokenizedPage(
        tuple(int(value) for value in encoded["input_ids"]),
        tuple(tuple(int(part) for part in value) for value in encoded["offset_mapping"]),
    )


def build_focal_window_from_tokens(
    tokenizer: Any,
    tokenized_page: TokenizedPage,
    focal_character_offset: int,
    *,
    max_position_embeddings: int = 512,
) -> FocalWindow:
    """Build a centered focal window from a pre-tokenized restored page."""

    if max_position_embeddings < 3:
        raise ValueError("max_position_embeddings must be at least 3.")
    content_ids = tokenized_page.input_ids
    offsets = tokenized_page.offsets
    focal_matches = [
        index
        for index, (start, end) in enumerate(offsets)
        if start == focal_character_offset and end == focal_character_offset + 1
    ]
    if len(focal_matches) != 1:
        raise ValueError(
            "Could not align restored character at offset "
            f"{focal_character_offset} to exactly one tokenizer token."
        )
    focal_content_index = focal_matches[0]
    content_limit = max_position_embeddings - 2
    window_size = min(content_limit, len(content_ids))
    start = focal_content_index - (window_size - 1) // 2
    start = max(0, min(start, len(content_ids) - window_size))
    end = start + window_size
    cls_id = getattr(tokenizer, "cls_token_id", None)
    sep_id = getattr(tokenizer, "sep_token_id", None)
    if cls_id is None or sep_id is None:
        raise ValueError("Tokenizer must define CLS and SEP token ids.")
    input_ids = (int(cls_id), *content_ids[start:end], int(sep_id))
    focal_token_index = 1 + focal_content_index - start
    return FocalWindow(input_ids, focal_token_index, start, end)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")
    return device


def load_sikubert(
    model_name: str,
    *,
    revision: str | None = None,
    device: str = "auto",
    dtype: str = "auto",
) -> tuple[Any, Any, torch.device]:
    """Load tokenizer and base encoder in deterministic inference mode."""

    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    # The repository currently publishes PyTorch weights but no main-branch
    # safetensors file. Explicitly selecting them avoids Transformers starting
    # a background conversion/download thread after inference completes.
    model = AutoModel.from_pretrained(
        model_name,
        revision=revision,
        use_safetensors=False,
    )
    resolved_device = resolve_device(device)
    if dtype != "auto":
        dtype_value = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }.get(dtype)
        if dtype_value is None:
            raise ValueError(f"Unsupported dtype {dtype!r}.")
        model = model.to(dtype=dtype_value)
    model = model.to(resolved_device)
    model.eval()
    return tokenizer, model, resolved_device


def encode_focal_hidden_states(
    model: Any,
    sequences: Sequence[Sequence[int]],
    focal_indices: Sequence[int],
    *,
    pad_token_id: int,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    """Encode sequences and return CPU float32 focal hidden states."""

    if len(sequences) != len(focal_indices):
        raise ValueError("sequences and focal_indices must have equal lengths.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    outputs: list[torch.Tensor] = []
    for start in range(0, len(sequences), batch_size):
        batch_sequences = sequences[start : start + batch_size]
        batch_focal = focal_indices[start : start + batch_size]
        max_length = max(len(sequence) for sequence in batch_sequences)
        input_ids = torch.full(
            (len(batch_sequences), max_length),
            int(pad_token_id),
            dtype=torch.long,
            device=device,
        )
        attention_mask = torch.zeros_like(input_ids)
        for row_index, sequence in enumerate(batch_sequences):
            length = len(sequence)
            input_ids[row_index, :length] = torch.tensor(
                sequence,
                dtype=torch.long,
                device=device,
            )
            attention_mask[row_index, :length] = 1
        with torch.inference_mode():
            hidden = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).last_hidden_state
        row_indices = torch.arange(len(batch_sequences), device=device)
        focal_tensor = torch.tensor(batch_focal, dtype=torch.long, device=device)
        outputs.append(hidden[row_indices, focal_tensor].float().cpu())
    if not outputs:
        return torch.empty((0, 0), dtype=torch.float32)
    return torch.cat(outputs, dim=0)
