"""Batch inference CLI for SFT adapters."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import ExperimentConfig, load_experiment_config
from src.evaluation.jsonl_eval import evaluate_jsonl
from src.inference.core import (
    PredictionRecord,
    run_split_inference,
)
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
        "--split",
        default=None,
        help="Dataset split to run. Defaults to config.inference.test_split.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Output JSONL path. Defaults to "
            "<adapter>/inference/<split>_predictions.jsonl."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of samples to predict. Negative means no limit.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Prediction chunk size. Defaults to config.inference.batch_size.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Raise immediately on a failed sample instead of recording an error.",
    )
    parser.add_argument(
        "--training-run-id",
        default=None,
        help=(
            "W&B training run id used for automatic evaluation metadata. "
            "Required when predictions contain target_text."
        ),
    )
    return parser.parse_args()


def _default_output_path(adapter: str | None, split: str) -> Path:
    root = Path(adapter) if adapter else Path(".outputs/inference")
    return root / "inference" / f"{split}_predictions.jsonl"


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


def _has_annotations(predictions: list[PredictionRecord]) -> bool:
    return any(prediction.target_text.strip() for prediction in predictions)


def _auto_eval_run_name(
    *,
    exp_id: str,
    training_run_id: str,
    split: str,
) -> str:
    return f"{exp_id}-{training_run_id}-{split}"


def _run_automatic_eval(
    *,
    config_path: str,
    output_path: Path,
    split: str,
    training_run_id: str,
) -> None:
    exp_id = Path(config_path).stem
    evaluate_jsonl(
        input_path=output_path,
        training_run_id=training_run_id,
        exp_id=exp_id,
        run_name=_auto_eval_run_name(
            exp_id=exp_id,
            training_run_id=training_run_id,
            split=split,
        ),
        split=split,
    )


def main() -> None:
    args = parse_args()
    config = load_experiment_config(args.config, args.shared_config)
    backend = _load_backend(
        config,
        adapter=args.adapter,
    )
    split = args.split or config.inference.test_split
    output_path = (
        Path(args.output)
        if args.output
        else _default_output_path(
            args.adapter,
            split,
        )
    )
    predictions = run_split_inference(
        config,
        split=split,
        output_path=output_path,
        backend=backend,
        limit=args.limit,
        batch_size=args.batch_size,
        continue_on_error=not args.fail_fast,
    )
    if not _has_annotations(predictions):
        return
    if not args.training_run_id:
        raise ValueError(
            "Annotated inference requires --training-run-id so automatic "
            "evaluation can log W&B metadata."
        )
    _run_automatic_eval(
        config_path=args.config,
        output_path=output_path,
        split=split,
        training_run_id=args.training_run_id,
    )


if __name__ == "__main__":
    main()
