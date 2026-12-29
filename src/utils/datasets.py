"""Dataset helpers for SFT records."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config.schema import ExperimentConfig
from src.utils.logging import get_logger
from src.utils.masking import count_masked_positions

IMAGE_PREP_MESSAGE = (
    "Expected dataset images under data_root/images/<split>/ with JSONL "
    "image values relative to data_root, such as images/train/sample.jpg."
)

logger = get_logger(__name__)

TRAIN_SOURCES = {"origin", "synthetic", "synthetic_aug2", "synthetic_aug4"}
SAMPLE_ORDERS = {"ordered", "shuffle"}


@dataclass(frozen=True)
class SftRecord:
    sample_name: str
    input_text: str
    target_text: str
    image: str | None = None
    mask_damage_grades: list[dict[str, Any]] | None = None


def resolve_jsonl_path(config: ExperimentConfig, split: str) -> Path:
    root = Path(config.data.root)
    if split == config.data.train_split:
        train_source = config.data.train_source
        if train_source not in TRAIN_SOURCES:
            raise ValueError(
                "Unsupported data.train_source "
                f"{train_source!r}; expected one of "
                f"{', '.join(sorted(TRAIN_SOURCES))}."
            )
        return root / "train" / f"{train_source}.jsonl"
    if split == config.data.val_split:
        return root / "val.jsonl"
    if split == "test":
        return root / "test.jsonl"
    raise ValueError(
        f"Unsupported SFT split {split!r}; expected "
        f"{config.data.train_split!r}, {config.data.val_split!r}, or 'test'."
    )


def load_sft_records(config: ExperimentConfig, split: str) -> list[SftRecord]:
    path = resolve_jsonl_path(config, split)
    if not path.exists():
        raise FileNotFoundError(f"SFT split file not found: {path}")
    sample_order = config.data.sample_order
    if sample_order not in SAMPLE_ORDERS:
        raise ValueError(
            "Unsupported data.sample_order "
            f"{sample_order!r}; expected one of "
            f"{', '.join(sorted(SAMPLE_ORDERS))}."
        )

    records: list[SftRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            try:
                sample_name = str(row["sample_name"])
                input_text = str(row["input_text"])
                target_text = str(row["target_text"])
            except KeyError as exc:
                raise ValueError(
                    f"Missing required key {exc!s} in {path}:{line_number}"
                ) from exc
            image = None if config.data.text_only else str(row.get("image", ""))
            records.append(
                SftRecord(
                    sample_name=sample_name,
                    input_text=input_text,
                    target_text=target_text,
                    image=image or None,
                    mask_damage_grades=(
                        row["mask_damage_grades"]
                        if isinstance(row.get("mask_damage_grades"), list)
                        else None
                    ),
                )
            )
            masked_positions = count_masked_positions(input_text)
            if masked_positions > 300:
                logger.warning(
                    "Sample %s has %s masked positions, which exceeds the "
                    "300-token masking budget.",
                    sample_name,
                    masked_positions,
                )
    if sample_order == "shuffle" and split == config.data.train_split:
        random.Random(config.runtime.seed).shuffle(records)
        logger.info(
            "Shuffled SFT samples before training | mode=%s split=%s "
            "source=%s seed=%s records=%s",
            sample_order,
            split,
            config.data.train_source,
            config.runtime.seed,
            len(records),
        )
    return records


def resolve_image_path(
    config: ExperimentConfig,
    record: SftRecord,
    *,
    image_base_path: str | Path | None = None,
    allow_absolute: bool = False,
) -> Path:
    if not record.image:
        raise ValueError(f"Record has no image path: {record.sample_name}")
    image_path = Path(record.image)
    if image_path.is_absolute():
        if allow_absolute:
            return image_path
        raise ValueError(
            f"Record image path must be relative to data.root: {record.image}"
        )
    root = (
        Path(image_base_path)
        if image_base_path is not None
        else Path(config.data.root)
    )
    return root / image_path


def preflight_sft_images(config: ExperimentConfig, records: list[SftRecord]) -> None:
    if config.data.text_only:
        return
    for record in records:
        image_path = resolve_image_path(config, record)
        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found for sample {record.sample_name}: "
                f"{image_path}. {IMAGE_PREP_MESSAGE}"
            )


def record_to_messages(
    config: ExperimentConfig,
    record: SftRecord,
) -> dict[str, Any]:
    user_content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": record.input_text,
        }
    ]
    if not config.data.text_only:
        user_content.insert(
            0,
            {
                "type": "image",
                "image": str(resolve_image_path(config, record)),
            },
        )

    return {
        "sample_name": record.sample_name,
        "messages": [
            {
                "role": "system",
                "content": [{"type": "text", "text": config.data.instruction}],
            },
            {"role": "user", "content": user_content},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": record.target_text}],
            },
        ],
    }


def build_sft_dataset(config: ExperimentConfig, split: str) -> list[dict[str, Any]]:
    records = load_sft_records(config, split)
    preflight_sft_images(config, records)
    return [record_to_messages(config, record) for record in records]
