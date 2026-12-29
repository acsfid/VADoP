from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

DEFAULT_DATASET_ID = "ZihCiLin/traditional-chinese-ocr-synthetic"
DEFAULT_PROMPT = "请识别这页古籍图像中的文字。"


def _require_hf_datasets():
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - exercised in real usage
        raise RuntimeError(
            "This script requires the 'datasets' package to be installed."
        ) from exc
    return load_dataset


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download and materialize "
            "ZihCiLin/traditional-chinese-ocr-synthetic into offline JSONL "
            "datasets for align and overfit runs."
        )
    )
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--overfit-output-root", required=True)
    parser.add_argument("--train-samples", type=int, default=0)
    parser.add_argument("--overfit-samples", type=int, default=100)
    parser.add_argument("--dataset-id", default=DEFAULT_DATASET_ID)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="test_random")
    parser.add_argument("--test-split", default="test_semantic")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _coerce_image(image_value: object):
    from PIL import Image

    if isinstance(image_value, Image.Image):
        return image_value
    if isinstance(image_value, dict):
        path = image_value.get("path")
        if isinstance(path, str) and path:
            return Image.open(path)
    if isinstance(image_value, (str, Path)):
        return Image.open(image_value)
    raise TypeError(
        "Expected dataset records to expose a PIL image or an image path."
    )


def _select_records(dataset, *, sample_limit: int | None, seed: int):
    if hasattr(dataset, "shuffle"):
        dataset = dataset.shuffle(seed=seed)
    if (
        sample_limit is not None
        and sample_limit > 0
        and hasattr(dataset, "select")
    ):
        upper = min(int(sample_limit), len(dataset))
        dataset = dataset.select(range(upper))
    return list(dataset)


def _record_image_name(record: dict[str, Any], *, index: int) -> str:
    raw_id = str(record.get("id") or f"sample-{index:06d}").strip()
    safe_id = "".join(
        char if char.isalnum() or char in {"-", "_", "."} else "-"
        for char in raw_id
    ).strip("-")
    safe_id = safe_id or f"sample-{index:06d}"
    return f"{index:06d}-{safe_id}.png"


def _materialize_split(
    *,
    root: Path,
    target_split: str,
    records: list[dict[str, Any]],
    prompt: str,
) -> int:
    image_root = root / "images" / target_split
    image_root.mkdir(parents=True, exist_ok=True)
    annotation_path = root / f"{target_split}.jsonl"

    jsonl_records: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        image = _coerce_image(record.get("image")).copy().convert("RGB")
        image_name = _record_image_name(record, index=index)
        image.save(image_root / image_name, format="PNG")
        sample_id = str(record.get("id") or f"{target_split}-{index:08d}")
        jsonl_records.append(
            {
                "id": sample_id,
                "image": image_name,
                "prompt": prompt,
                "target": str(record.get("text") or "").strip(),
                "task": "ocr",
                "source_text": prompt,
                "restored_text": None,
                "source_split": (
                    str(record.get("source_split")).strip()
                    if record.get("source_split") not in (None, "")
                    else None
                ),
            }
        )

    payload = "\n".join(
        json.dumps(record, ensure_ascii=False) for record in jsonl_records
    )
    if payload:
        payload += "\n"
    annotation_path.write_text(payload, encoding="utf-8")
    return len(jsonl_records)


def _write_manifest(root: Path, *, dataset_name: str) -> None:
    manifest = {
        "dataset": {
            "name": dataset_name,
            "task": "vision_language_alignment",
            "description": (
                "Offline JSONL snapshot of traditional Chinese OCR synthetic "
                "data for Stage-2 and Stage-2.5 training."
            ),
        },
        "splits": {},
    }
    for split in ("train", "val"):
        manifest["splits"][split] = {
            "annotation": f"{split}.jsonl",
            "image_root": f"images/{split}",
            "image_field": "image",
            "input_field": "prompt",
            "target_field": "target",
            "restored_field": "restored_text",
        }
    manifest["splits"]["test"] = {
        "annotation": "val.jsonl",
        "image_root": "images/val",
        "image_field": "image",
        "input_field": "prompt",
        "target_field": "target",
        "restored_field": "restored_text",
    }
    (root / "manifest.yaml").write_text(
        yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def _write_metadata(
    root: Path,
    *,
    dataset_id: str,
    seed: int,
    split_mapping: dict[str, str],
    sample_counts: dict[str, int],
) -> None:
    metadata = {
        "dataset_id": dataset_id,
        "seed": seed,
        "split_mapping": split_mapping,
        "sample_counts": sample_counts,
    }
    (root / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _build_snapshot_root(
    *,
    root: Path,
    dataset_id: str,
    split_to_records: dict[str, list[dict[str, Any]]],
    split_mapping: dict[str, str],
    seed: int,
    prompt: str,
    dataset_name: str,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    sample_counts = {
        split: _materialize_split(
            root=root,
            target_split=split,
            records=records,
            prompt=prompt,
        )
        for split, records in split_to_records.items()
    }
    _write_manifest(root, dataset_name=dataset_name)
    _write_metadata(
        root,
        dataset_id=dataset_id,
        seed=seed,
        split_mapping=split_mapping,
        sample_counts=sample_counts,
    )


def _with_source_split(
    records: list[dict[str, Any]], *, source_split: str
) -> list[dict[str, Any]]:
    tagged_records: list[dict[str, Any]] = []
    for record in records:
        enriched = dict(record)
        enriched["source_split"] = source_split
        tagged_records.append(enriched)
    return tagged_records


def build_offline_roots(args: argparse.Namespace) -> None:
    load_dataset = _require_hf_datasets()
    train_sample_limit = args.train_samples if args.train_samples > 0 else None
    train_records = _select_records(
        load_dataset(args.dataset_id, split=args.train_split, streaming=False),
        sample_limit=train_sample_limit,
        seed=args.seed,
    )
    val_random_records = _with_source_split(
        _select_records(
            load_dataset(
                args.dataset_id, split=args.val_split, streaming=False
            ),
            sample_limit=train_sample_limit,
            seed=args.seed,
        ),
        source_split=args.val_split,
    )
    val_semantic_records = _with_source_split(
        _select_records(
            load_dataset(
                args.dataset_id, split=args.test_split, streaming=False
            ),
            sample_limit=train_sample_limit,
            seed=args.seed,
        ),
        source_split=args.test_split,
    )
    merged_val_records = [*val_random_records, *val_semantic_records]
    _build_snapshot_root(
        root=Path(args.output_root),
        dataset_id=args.dataset_id,
        split_to_records={
            "train": train_records,
            "val": merged_val_records,
        },
        split_mapping={
            "train": args.train_split,
            "val": [args.val_split, args.test_split],
            "test": [args.val_split, args.test_split],
        },
        seed=args.seed,
        prompt=DEFAULT_PROMPT,
        dataset_name="traditional-chinese-ocr-synthetic-offline",
    )

    overfit_train_records = _select_records(
        load_dataset(args.dataset_id, split=args.train_split, streaming=False),
        sample_limit=args.overfit_samples,
        seed=args.seed,
    )
    overfit_val_random_records = _with_source_split(
        _select_records(
            load_dataset(
                args.dataset_id, split=args.val_split, streaming=False
            ),
            sample_limit=args.overfit_samples,
            seed=args.seed,
        ),
        source_split=args.val_split,
    )
    overfit_val_semantic_records = _with_source_split(
        _select_records(
            load_dataset(
                args.dataset_id, split=args.test_split, streaming=False
            ),
            sample_limit=args.overfit_samples,
            seed=args.seed,
        ),
        source_split=args.test_split,
    )
    _build_snapshot_root(
        root=Path(args.overfit_output_root),
        dataset_id=args.dataset_id,
        split_to_records={
            "train": overfit_train_records,
            "val": [
                *overfit_val_random_records,
                *overfit_val_semantic_records,
            ],
        },
        split_mapping={
            "train": args.train_split,
            "val": [args.val_split, args.test_split],
            "test": [args.val_split, args.test_split],
        },
        seed=args.seed,
        prompt=DEFAULT_PROMPT,
        dataset_name="traditional-chinese-ocr-synthetic-overfit",
    )


def main() -> None:
    build_offline_roots(_parse_args())


if __name__ == "__main__":
    main()
