"""Predicted-vs-groundtruth Grad-CAM comparison CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from src.config import load_experiment_config
from src.config.schema import ExperimentConfig
from src.inference.core import (
    InferenceSample,
    build_inference_sample,
    resolve_generation_config,
)
from src.inference.visualize import (
    compute_placeholder_gradcam,
    configure_backend_for_visualization,
    extract_placeholder_fills,
    find_default_merger_module_name,
    find_default_visual_layer_module_names,
    load_backend,
    load_target_box_for_placeholder,
    normalize_prediction_text,
    placeholder_fill_by_index,
    placeholder_indices,
    safe_module_name,
)
from src.utils.datasets import SftRecord, load_sft_records

_PRED_LABEL_COLOR = (0, 220, 255)
_GT_LABEL_COLOR = (255, 225, 64)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Experiment YAML path")
    parser.add_argument(
        "--shared-config",
        default=None,
        help="Shared YAML path merged before --config.",
    )
    parser.add_argument(
        "--adapter",
        default=None,
        help="SFT adapter directory. Defaults to the base model.",
    )
    parser.add_argument(
        "--sample-name",
        default=None,
        help="Dataset sample name to load from the configured split.",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="Dataset split. Defaults to config.inference.test_split.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--placeholder-indices",
        default=None,
        help='Comma-separated placeholder indices, e.g. "0,24,48".',
    )
    parser.add_argument("--middle-placeholder-index", type=int, default=None)
    parser.add_argument(
        "--run-scope",
        choices=("both", "all-mask-merger", "middle-mask-all-layers"),
        default="both",
    )
    parser.add_argument("--merger-module", default=None)
    parser.add_argument(
        "--layer-modules",
        default=None,
        help="Comma-separated exact visual layer module names.",
    )
    parser.add_argument("--target-boxes-json", default=None)
    parser.add_argument("--predicted-text", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Override config inference loading to use 4-bit weights.",
    )
    parser.add_argument(
        "--load-in-8bit",
        action="store_true",
        help="Override config inference loading to use 8-bit weights.",
    )
    parser.add_argument(
        "--dtype",
        choices=("bf16", "bfloat16", "fp16", "float16", "fp32", "float32"),
        default=None,
        help="Override config inference dtype for visualization.",
    )
    parser.add_argument(
        "--colormap",
        choices=("red", "jet"),
        default="jet",
    )

    parser.add_argument("--image", default=None)
    parser.add_argument("--label-jsonl", default=None)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--groundtruth-text", default=None)
    parser.add_argument(
        "--damage-bbox",
        default=None,
        help="Optional x1,y1,x2,y2 box used for every requested placeholder.",
    )
    args = parser.parse_args(argv)
    _validate_args(args)
    return args


def _validate_args(args: argparse.Namespace) -> None:
    if args.load_in_4bit and args.load_in_8bit:
        raise ValueError("Use at most one of --load-in-4bit/--load-in-8bit.")
    manual_args = (
        args.image,
        args.label_jsonl,
        args.prompt,
        args.groundtruth_text,
    )
    if args.sample_name and any(value is not None for value in manual_args):
        raise ValueError(
            "Use dataset mode with --sample-name or manual mode with "
            "--image/--label-jsonl/--prompt/--groundtruth-text, not both."
        )
    if args.sample_name:
        return
    if not args.image:
        raise ValueError("Visualization requires --sample-name or --image.")
    if args.label_jsonl:
        return
    if args.prompt is not None and args.groundtruth_text is not None:
        return
    raise ValueError(
        "Manual mode requires --image plus either --label-jsonl or both "
        "--prompt and --groundtruth-text."
    )


def _parse_int_list(value: str | None) -> list[int] | None:
    if value is None or not value.strip():
        return None
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _parse_module_list(value: str | None) -> list[str] | None:
    if value is None or not value.strip():
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def _parse_damage_bbox(value: str | None) -> list[float] | None:
    if value is None or not value.strip():
        return None
    parts = [float(item.strip()) for item in value.split(",") if item.strip()]
    if len(parts) != 4:
        raise ValueError(
            "--damage-bbox must contain four comma-separated values."
        )
    return parts


def _find_record_by_sample_name(
    config: ExperimentConfig,
    *,
    split: str,
    sample_name: str,
) -> SftRecord:
    matches = [
        record
        for record in load_sft_records(config, split)
        if record.sample_name == sample_name
    ]
    if not matches:
        raise ValueError(
            f"Sample {sample_name!r} not found in split {split!r}."
        )
    if len(matches) > 1:
        raise ValueError(
            f"Sample {sample_name!r} appears {len(matches)} times in "
            f"split {split!r}; expected exactly one match."
        )
    return matches[0]


def _load_jsonl_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _manual_record_from_label_jsonl(
    *,
    image_path: Path,
    label_jsonl: str | Path,
) -> SftRecord:
    rows = _load_jsonl_rows(label_jsonl)
    image_keys = {
        str(image_path),
        image_path.name,
        image_path.stem,
    }
    matches = [
        row
        for row in rows
        if str(row.get("image", "")) in image_keys
        or str(row.get("sample_name", "")) in image_keys
    ]
    if not matches and len(rows) == 1:
        matches = rows
    if len(matches) != 1:
        raise ValueError(
            f"Could not resolve exactly one manual row from {label_jsonl}."
        )
    row = matches[0]
    input_text = row.get("input_text", row.get("prompt"))
    target_text = row.get("target_text", row.get("groundtruth_text"))
    if input_text is None or target_text is None:
        raise ValueError(
            f"Manual label row in {label_jsonl} must contain input_text/prompt "
            "and target_text/groundtruth_text."
        )
    return SftRecord(
        sample_name=str(row.get("sample_name", image_path.stem)),
        input_text=str(input_text),
        target_text=str(target_text),
        image=str(image_path),
        mask_damage_grades=(
            row["mask_damage_grades"]
            if isinstance(row.get("mask_damage_grades"), list)
            else None
        ),
    )


def _load_sample(
    config: ExperimentConfig,
    args: argparse.Namespace,
    *,
    split: str,
) -> tuple[SftRecord, InferenceSample]:
    if args.sample_name:
        record = _find_record_by_sample_name(
            config,
            split=split,
            sample_name=args.sample_name,
        )
        return record, build_inference_sample(config, record, split=split)

    image_path = Path(args.image).expanduser().resolve()
    if args.label_jsonl:
        record = _manual_record_from_label_jsonl(
            image_path=image_path,
            label_jsonl=args.label_jsonl,
        )
    else:
        record = SftRecord(
            sample_name=image_path.stem,
            input_text=str(args.prompt),
            target_text=str(args.groundtruth_text),
            image=str(image_path),
        )
    return record, build_inference_sample(
        config,
        record,
        split=split,
        allow_absolute_images=True,
    )


def _placeholder_label(prefix: str, placeholder_index: int, text: str) -> str:
    fill = placeholder_fill_by_index(text, placeholder_index)
    return (
        f"{prefix} extra_{placeholder_index:03d} "
        f"U+{ord(fill.value):04X}"
    )


def _combine_overlays(
    *,
    predicted_overlay: str | Path,
    groundtruth_overlay: str | Path,
    output_path: str | Path,
) -> str:
    with Image.open(predicted_overlay) as pred_image:
        predicted = pred_image.convert("RGB")
    with Image.open(groundtruth_overlay) as gt_image:
        groundtruth = gt_image.convert("RGB")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if predicted.width >= predicted.height:
        width = max(predicted.width, groundtruth.width)
        height = predicted.height + groundtruth.height
        combined = Image.new("RGB", (width, height), "white")
        combined.paste(predicted, (0, 0))
        combined.paste(groundtruth, (0, predicted.height))
    else:
        width = predicted.width + groundtruth.width
        height = max(predicted.height, groundtruth.height)
        combined = Image.new("RGB", (width, height), "white")
        combined.paste(predicted, (0, 0))
        combined.paste(groundtruth, (predicted.width, 0))
    combined.save(output)
    return str(output)


def _record_failure(
    failures: list[dict[str, Any]],
    *,
    scope: str,
    placeholder_index: int,
    module_name: str,
    kind: str,
    error: Exception,
) -> None:
    failures.append(
        {
            "scope": scope,
            "placeholder_index": placeholder_index,
            "placeholder": f"extra_{placeholder_index:03d}",
            "module_name": module_name,
            "kind": kind,
            "error": str(error),
        }
    )


def _empty_cuda_cache() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _target_box_for_placeholder(
    *,
    args: argparse.Namespace,
    sample_name: str,
    placeholder_index: int,
    explicit_box: list[float] | None,
) -> tuple[list[float] | None, dict[str, Any] | None]:
    if explicit_box is not None:
        return explicit_box, None
    return load_target_box_for_placeholder(
        args.target_boxes_json,
        sample_name=sample_name,
        placeholder_index=placeholder_index,
    )


def _run_pair(
    *,
    backend: Any,
    sample: InferenceSample,
    args: argparse.Namespace,
    scope: str,
    placeholder_index: int,
    module_name: str,
    predicted_text: str,
    groundtruth_text: str,
    output_root: Path,
    failures: list[dict[str, Any]],
    explicit_box: list[float] | None,
) -> dict[str, Any]:
    target_box, target_box_record = _target_box_for_placeholder(
        args=args,
        sample_name=sample.sample_name,
        placeholder_index=placeholder_index,
        explicit_box=explicit_box,
    )
    record: dict[str, Any] = {
        "placeholder_index": placeholder_index,
        "placeholder": f"extra_{placeholder_index:03d}",
        "module_name": module_name,
        "target_bbox": target_box,
        "target_box_record": target_box_record,
        "predicted": None,
        "groundtruth": None,
        "compare_path": None,
    }

    for kind, text, label_prefix, label_color in (
        ("predicted", predicted_text, "PRED", _PRED_LABEL_COLOR),
        ("groundtruth", groundtruth_text, "GT", _GT_LABEL_COLOR),
    ):
        try:
            label = _placeholder_label(label_prefix, placeholder_index, text)
            result = compute_placeholder_gradcam(
                backend=backend,
                sample=sample,
                text=text,
                placeholder_index=placeholder_index,
                target_module_name=module_name,
                output_dir=output_root / kind,
                colormap=args.colormap,
                alpha=args.alpha,
                target_box=target_box,
                label=label,
                label_color=label_color,
            )
            record[kind] = result
        except Exception as exc:
            _record_failure(
                failures,
                scope=scope,
                placeholder_index=placeholder_index,
                module_name=module_name,
                kind=kind,
                error=exc,
            )
        finally:
            _empty_cuda_cache()

    predicted = record.get("predicted")
    groundtruth = record.get("groundtruth")
    if predicted and groundtruth:
        predicted_compare = (
            predicted.get("attention_map_path")
            or predicted.get("overlay_path")
        )
        groundtruth_compare = (
            groundtruth.get("attention_map_path")
            or groundtruth.get("overlay_path")
        )

        if predicted_compare is None or groundtruth_compare is None:
            raise ValueError(
                "Missing comparison image path. Expected attention_map_path "
                "or overlay_path in Grad-CAM output metadata."
            )

        record["compare_path"] = _combine_overlays(
            predicted_overlay=predicted_compare,
            groundtruth_overlay=groundtruth_compare,
            output_path=output_root.parent
            / "combines"
            / f"{output_root.name}.png",
        )
    return record


def _selected_placeholder_indices(
    *,
    args: argparse.Namespace,
    groundtruth_text: str,
) -> list[int]:
    selected = _parse_int_list(args.placeholder_indices)
    if selected is not None:
        return selected
    return placeholder_indices(groundtruth_text)


def _middle_placeholder_index(
    *,
    args: argparse.Namespace,
    selected: list[int],
) -> int:
    if args.middle_placeholder_index is not None:
        return int(args.middle_placeholder_index)
    if not selected:
        raise ValueError(
            "No placeholders are available for middle-layer scope."
        )
    return selected[len(selected) // 2]


def _prediction_text(
    *,
    backend: Any,
    sample: InferenceSample,
    generation_config: dict[str, Any],
    predicted_text: str | None,
) -> str:
    if predicted_text is not None:
        return predicted_text
    return normalize_prediction_text(backend.predict(sample, generation_config))


def run_comparison(args: argparse.Namespace) -> dict[str, Any]:
    config = load_experiment_config(args.config, args.shared_config)
    if args.load_in_4bit:
        config.inference.load_in_4bit = True
        config.inference.load_in_8bit = False
    if args.load_in_8bit:
        config.inference.load_in_8bit = True
        config.inference.load_in_4bit = False
    if args.dtype is not None:
        config.inference.dtype = args.dtype
    split = args.split or config.inference.test_split
    record, sample = _load_sample(config, args, split=split)
    backend = load_backend(config, adapter_path=args.adapter)
    configure_backend_for_visualization(backend)
    generation_config = resolve_generation_config(config)
    if args.max_new_tokens is not None:
        generation_config["max_new_tokens"] = int(args.max_new_tokens)

    predicted_text = _prediction_text(
        backend=backend,
        sample=sample,
        generation_config=generation_config,
        predicted_text=args.predicted_text,
    )
    if args.predicted_text is None and not extract_placeholder_fills(
        predicted_text
    ):
        raise ValueError(
            "Predicted text did not contain placeholder fills. Pass "
            "--predicted-text to compare a supplied output explicitly."
        )

    groundtruth_text = record.target_text
    selected = _selected_placeholder_indices(
        args=args,
        groundtruth_text=groundtruth_text,
    )
    merger_name = args.merger_module or find_default_merger_module_name(
        backend.model
    )
    layer_names = _parse_module_list(args.layer_modules)
    if layer_names is None:
        layer_names = find_default_visual_layer_module_names(
            backend.model,
            merger_module_name=merger_name,
        )
    explicit_box = _parse_damage_bbox(args.damage_bbox)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    failures: list[dict[str, Any]] = []
    all_mask_records: list[dict[str, Any]] = []
    layer_records: list[dict[str, Any]] = []

    if args.run_scope in {"both", "all-mask-merger"}:
        for placeholder_index in selected:
            root = (
                output_dir
                / "all_mask_merger"
                / f"extra_{placeholder_index:03d}"
            )
            all_mask_records.append(
                _run_pair(
                    backend=backend,
                    sample=sample,
                    args=args,
                    scope="all_mask_merger",
                    placeholder_index=placeholder_index,
                    module_name=merger_name,
                    predicted_text=predicted_text,
                    groundtruth_text=groundtruth_text,
                    output_root=root,
                    failures=failures,
                    explicit_box=explicit_box,
                )
            )

    middle_index = None
    if args.run_scope in {"both", "middle-mask-all-layers"}:
        middle_index = _middle_placeholder_index(args=args, selected=selected)
        for module_name in layer_names:
            safe_name = safe_module_name(module_name)
            root = output_dir / "mask_all_layer" / safe_name
            layer_records.append(
                _run_pair(
                    backend=backend,
                    sample=sample,
                    args=args,
                    scope="mask_all_layer",
                    placeholder_index=middle_index,
                    module_name=module_name,
                    predicted_text=predicted_text,
                    groundtruth_text=groundtruth_text,
                    output_root=root,
                    failures=failures,
                    explicit_box=explicit_box,
                )
            )

    metadata = {
        "prediction_text": predicted_text,
        "groundtruth_text": groundtruth_text,
        "output_dir": str(output_dir),
        "sample_name": sample.sample_name,
        "split": split,
        "image_path": sample.image_path,
        "generation_config": generation_config,
        "load_overrides": {
            "load_in_4bit": config.inference.load_in_4bit,
            "load_in_8bit": config.inference.load_in_8bit,
            "dtype": config.inference.dtype,
        },
        "target_module_names": {
            "merger": merger_name,
            "layers": layer_names,
        },
        "selected_placeholder_indices": selected,
        "middle_placeholder_index": middle_index,
        "all_mask_merger": all_mask_records,
        "mask_all_layer": layer_records,
        "records": {
            "all_mask_merger": all_mask_records,
            "mask_all_layer": layer_records,
        },
        "failures": failures,
    }
    metadata_path = output_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    metadata["metadata_path"] = str(metadata_path)
    return metadata


def main(argv: Sequence[str] | None = None) -> None:
    metadata = run_comparison(parse_args(argv))
    print(
        "Grad-CAM comparison metadata written to "
        f"{metadata['metadata_path']}"
    )


if __name__ == "__main__":
    main()
