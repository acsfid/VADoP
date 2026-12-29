"""Evaluate inference JSONL output and log metrics to W&B."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.evaluation.metrics import (
    EvaluationSummary,
    SampleMetrics,
    evaluate_sample,
    summarize_samples,
)

DEFAULT_WANDB_PROJECT = "hdr-eval"
REQUIRED_FIELDS = ("input_text", "target_text", "prediction_text")
SAMPLE_INTERNAL_FIELDS = ("_top1_grade_counts", "_top5_grade_counts")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        help=(
            "Inference prediction JSONL containing input_text, target_text, "
            "and prediction_text."
        ),
    )
    parser.add_argument(
        "--training-run-id",
        required=True,
        help="W&B training run id to store as reference metadata.",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Evaluation log file. Defaults to <input_stem>_eval.log beside the JSONL.",
    )
    parser.add_argument(
        "--exp-id",
        default=None,
        help="Experiment id",
    )
    parser.add_argument(
        "--project",
        default=DEFAULT_WANDB_PROJECT,
        help=f"W&B evaluation project. Defaults to {DEFAULT_WANDB_PROJECT}.",
    )
    return parser.parse_args()


def default_log_file(input_path: str | Path) -> Path:
    path = Path(input_path)
    return path.with_name(f"{path.stem}_eval.log")


def default_sample_metrics_file(input_path: str | Path) -> Path:
    path = Path(input_path)
    return path.with_name(f"{path.stem}_eval_samples.jsonl")


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{line_number} is not valid JSON: {exc.msg}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} must be a JSON object.")
            missing = [field for field in REQUIRED_FIELDS if field not in row]
            if missing:
                joined = ", ".join(missing)
                raise ValueError(
                    f"{path}:{line_number} missing fields: {joined}"
                )
            rows.append(row)
    return rows


def _configure_file_logger(log_file: str | Path) -> logging.Logger:
    logger = logging.getLogger("src.evaluation.jsonl_eval")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def write_sample_metrics(
    samples: list[SampleMetrics],
    output_path: str | Path,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            payload = asdict(sample)
            for field_name in SAMPLE_INTERNAL_FIELDS:
                payload.pop(field_name, None)
            handle.write(
                json.dumps(payload, ensure_ascii=False, sort_keys=True)
                + "\n"
            )
    return path


def _summary_payload(summary: EvaluationSummary) -> dict[str, Any]:
    payload = asdict(summary)
    return {
        (
            f"eval/{key[:-5]}-full"
            if key.endswith("_full")
            else f"eval/{key}"
        ): value
        for key, value in payload.items()
    }


def _log_to_wandb(
    *,
    project: str,
    training_run_id: str,
    exp_id: str,
    run_name: str | None,
    split: str | None,
    input_path: Path,
    sample_metrics_path: Path,
    summary: EvaluationSummary,
    samples: list[SampleMetrics],
) -> None:
    import wandb

    resolved_run_name = run_name or f"{exp_id}-{training_run_id}"
    tags = ["evaluate", "jsonl", training_run_id]
    config: dict[str, Any] = {
        "training_run_id": training_run_id,
        "exp_id": exp_id,
        "input_jsonl": str(input_path),
        "sample_metrics_jsonl": str(sample_metrics_path),
        "sample_count": summary.sample_count,
    }
    if split is not None:
        tags.append(split)
        config["split"] = split

    run = wandb.init(
        project=project,
        name=resolved_run_name,
        job_type="jsonl-eval",
        tags=tags,
        config=config,
        reinit=True,
    )
    try:
        payload = _summary_payload(summary)
        run.log(payload)
        for key, value in payload.items():
            run.summary[key] = value
        table = wandb.Table(
            columns=[
                "sample_name",
                "mask_token_precision",
                "mask_token_recall",
                "mask_token_f1",
                "mask_token_precision_full",
                "mask_token_recall_full",
                "mask_token_f1_full",
                "top1_accuracy",
                "top1_correct",
                "top1_total",
                "top5_accuracy",
                "top5_correct",
                "top5_total",
                "cer",
                "cer_distance",
                "cer_target_units",
                "cer_full",
                "cer_full_distance",
                "cer_full_target_units",
            ]
        )
        for sample in samples:
            table.add_data(
                sample.sample_name,
                sample.mask_token_precision,
                sample.mask_token_recall,
                sample.mask_token_f1,
                sample.mask_token_precision_full,
                sample.mask_token_recall_full,
                sample.mask_token_f1_full,
                sample.top1_accuracy,
                sample.top1_correct,
                sample.top1_total,
                sample.top5_accuracy,
                sample.top5_correct,
                sample.top5_total,
                sample.cer,
                sample.cer_distance,
                sample.cer_target_units,
                sample.cer_full,
                sample.cer_full_distance,
                sample.cer_full_target_units,
            )
        run.log({"eval/per_sample": table})
    finally:
        run.finish()


def evaluate_jsonl(
    *,
    input_path: str | Path,
    training_run_id: str,
    project: str = DEFAULT_WANDB_PROJECT,
    exp_id: str,
    log_file: str | Path | None = None,
    run_name: str | None = None,
    split: str | None = None,
) -> tuple[EvaluationSummary, list[SampleMetrics], Path, Path]:
    input_jsonl = Path(input_path)
    resolved_log_file = (
        Path(log_file) if log_file else default_log_file(input_jsonl)
    )
    logger = _configure_file_logger(resolved_log_file)
    sample_metrics_path = default_sample_metrics_file(input_jsonl)

    logger.info("Loading predictions from %s", input_jsonl)
    rows = _read_jsonl(input_jsonl)
    samples = [
        evaluate_sample(row, fallback_sample_name=f"row-{index}")
        for index, row in enumerate(rows, start=1)
    ]
    summary = summarize_samples(samples)
    write_sample_metrics(samples, sample_metrics_path)

    logger.info("Wrote per-sample metrics to %s", sample_metrics_path)
    logger.info(
        "Evaluation summary: %s", json.dumps(asdict(summary), sort_keys=True)
    )
    logger.info(
        "Logging evaluation to W&B project=%s training_run_id=%s",
        project,
        training_run_id,
    )
    _log_to_wandb(
        project=project,
        training_run_id=training_run_id,
        exp_id=exp_id,
        run_name=run_name,
        split=split,
        input_path=input_jsonl,
        sample_metrics_path=sample_metrics_path,
        summary=summary,
        samples=samples,
    )
    logger.info("Evaluation complete")
    return summary, samples, resolved_log_file, sample_metrics_path


def main() -> None:
    args = parse_args()
    evaluate_jsonl(
        input_path=args.input,
        training_run_id=args.training_run_id,
        exp_id=args.exp_id,
        project=args.project,
        log_file=args.log_file,
    )


if __name__ == "__main__":
    main()
