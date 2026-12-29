"""Single-sample inference CLI for SFT adapters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.config import ExperimentConfig, load_experiment_config
from src.inference.core import (
    build_inference_sample,
    run_single_record_inference,
)
from src.utils.datasets import SftRecord, load_sft_records
from src.utils.logging import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Experiment YAML path")
    parser.add_argument(
        "--shared-config",
        default=None,
        help=(
            "Shared YAML path to merge before the experiment config. "
            "Defaults to shared.yaml next to --config."
        ),
    )
    parser.add_argument(
        "--adapter",
        default=None,
        help=(
            "SFT run directory containing the best adapter at its root. "
            "Defaults to the base model path."
        ),
    )
    parser.add_argument(
        "--input",
        default=None,
        help="JSON file containing one dataset-row-shaped object.",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Image path to use for this sample, replacing the JSON image.",
    )
    parser.add_argument(
        "--sample-name",
        default=None,
        help=(
            "Sample name to load from the configured dataset split. This "
            "matches split inference sample construction exactly."
        ),
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Output JSONL path. Defaults to "
            "<adapter>/inference/<sample_name>_prediction.jsonl."
        ),
    )
    parser.add_argument(
        "--split",
        default=None,
        help="Dataset split label to record. Defaults to config.inference.test_split.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Raise immediately on a failed sample instead of recording an error.",
    )
    parser.add_argument(
        "--debug-output",
        default=None,
        help=(
            "Optional debug JSON path. When the prediction is empty, writes "
            "prompt and generation debug details to this sidecar file."
        ),
    )
    args = parser.parse_args()
    _validate_args(args)
    return args


def _validate_args(args: argparse.Namespace) -> None:
    manual_args = [args.input, args.image]
    has_manual_args = any(value is not None for value in manual_args)
    has_complete_manual_args = all(value is not None for value in manual_args)
    if args.sample_name and has_manual_args:
        raise ValueError(
            "Use either --sample-name or both --input/--image, not both."
        )
    if args.sample_name:
        return
    if has_complete_manual_args:
        return
    raise ValueError(
        "Single prediction requires --sample-name, or both --input and --image."
    )


def _load_backend(
    config: ExperimentConfig,
    *,
    adapter: str | None,
):
    from src.inference.qwen_unsloth import QwenUnslothInferenceBackend

    return QwenUnslothInferenceBackend.from_pretrained(
        config,
        adapter_path=adapter,
    )


def _resolve_cli_image_path(image: str) -> Path:
    path = Path(image).expanduser()
    if path.is_absolute():
        return path
    return Path.cwd() / path


def _load_input_row(input_path: str | Path) -> dict[str, Any]:
    path = Path(input_path)
    with path.open("r", encoding="utf-8") as handle:
        row = json.load(handle)
    if not isinstance(row, dict):
        raise ValueError(
            f"Single prediction input must be a JSON object: {path}"
        )
    return row


def _record_from_input(
    input_path: str | Path,
    *,
    image_path: str | Path,
) -> SftRecord:
    row = _load_input_row(input_path)
    try:
        sample_name = str(row["sample_name"])
        input_text = str(row["input_text"])
        target_text = str(row["target_text"])
    except KeyError as exc:
        raise ValueError(
            f"Missing required key {exc!s} in single prediction input: "
            f"{input_path}"
        ) from exc
    return SftRecord(
        sample_name=sample_name,
        input_text=input_text,
        target_text=target_text,
        image=str(image_path),
    )


def _record_from_sample_name(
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


def _default_output_path(adapter: str | None, sample_name: str) -> Path:
    root = Path(adapter) if adapter else Path(".outputs/inference")
    return root / "inference" / f"{sample_name}_prediction.jsonl"


def _maybe_write_empty_prediction_debug(
    *,
    config: ExperimentConfig,
    record: SftRecord,
    split: str,
    output_path: str | Path,
    backend: Any,
    debug_output: str | Path | None,
    image_base_path: str | Path | None = None,
    allow_absolute_images: bool = False,
) -> None:
    generation_debug = getattr(backend, "last_generation_debug", None)
    logger.warning(
        "Single inference generated an empty prediction for sample %s. "
        "Generation debug: %s",
        record.sample_name,
        generation_debug,
    )
    if debug_output is None:
        return

    sample = build_inference_sample(
        config,
        record,
        split=split,
        image_base_path=image_base_path,
        allow_absolute_images=allow_absolute_images,
    )
    rendered_prompt = None
    render_prompt = getattr(backend, "_render_prompt", None)
    if callable(render_prompt):
        rendered_prompt = render_prompt(sample)

    debug_path = Path(debug_output)
    debug_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sample_name": record.sample_name,
        "split": split,
        "image": sample.image,
        "image_path": sample.image_path,
        "output_path": str(output_path),
        "prompt_length_chars": (
            len(rendered_prompt) if rendered_prompt is not None else None
        ),
        "prompt_first_chars": (
            rendered_prompt[:1000] if rendered_prompt is not None else None
        ),
        "prompt_last_chars": (
            rendered_prompt[-1000:] if rendered_prompt is not None else None
        ),
        "generation_debug": generation_debug,
    }
    with debug_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main() -> None:
    args = parse_args()
    config = load_experiment_config(args.config, args.shared_config)
    # # Force `use_cache=False` for single-sample inference to avoid
    # # inconsistent behavior when reusing past key/value cache across runs.
    # # Warn the user if the original config enabled caching.
    # if getattr(config, "inference", None) is not None:
    #     if getattr(config.inference, "use_cache", True):
    #         logger.warning(
    #             "For single-sample inference forcing `use_cache=False` to avoid inconsistent behavior."
    #         )
    #     config.inference.use_cache = False
    split = args.split or config.inference.test_split
    image_base_path = None
    allow_absolute_images = False
    if args.sample_name:
        record = _record_from_sample_name(
            config,
            split=split,
            sample_name=args.sample_name,
        )
    else:
        image_path = _resolve_cli_image_path(args.image)
        record = _record_from_input(
            args.input,
            image_path=image_path,
        )
        allow_absolute_images = True
    backend = _load_backend(
        config,
        adapter=args.adapter,
    )
    output_path = (
        Path(args.output)
        if args.output
        else _default_output_path(args.adapter, record.sample_name)
    )
    print(f"Use cache: {config.inference.use_cache}")
    prediction = run_single_record_inference(
        config,
        record,
        split=split,
        output_path=output_path,
        backend=backend,
        continue_on_error=not args.fail_fast,
        image_base_path=image_base_path,
        allow_absolute_images=allow_absolute_images,
    )
    if not prediction.prediction_text:
        _maybe_write_empty_prediction_debug(
            config=config,
            record=record,
            split=split,
            output_path=output_path,
            backend=backend,
            debug_output=args.debug_output,
            image_base_path=image_base_path,
            allow_absolute_images=allow_absolute_images,
        )

    print(f"Output written to {output_path}")
    print("Metrics for sample %s:" % (record.sample_name))
    print(f"  Top-1 Accuracy: {prediction.sample_eval_top1_accuracy}")
    print(f"  Top-5 Accuracy: {prediction.sample_eval_top5_accuracy}")
    print(f"  CER: {prediction.sample_eval_cer}")
    print(f"  Mask Token F1: {prediction.sample_eval_mask_token_f1}")


if __name__ == "__main__":
    main()
