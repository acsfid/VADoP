"""Shared inference data model and batch runner."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from tqdm.auto import tqdm

from src.config.schema import ExperimentConfig
from src.evaluation.metrics import (
    SampleMetrics,
    evaluate_sample,
    summarize_samples,
)
from src.utils.logging import get_logger
from src.utils.datasets import (
    SftRecord,
    load_sft_records,
    preflight_sft_images,
    resolve_image_path,
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class InferenceSample:
    sample_name: str
    split: str
    input_text: str
    target_text: str
    image: str | None
    image_path: str | None
    messages: list[dict[str, Any]]
    mask_damage_grades: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class PredictionRecord:
    sample_name: str
    split: str
    input_text: str
    target_text: str
    prediction_text: str
    candidates: list[str]
    image: str | None
    model_path: str
    adapter_path: str | None
    generation_config: dict[str, Any]
    top5_predictions: dict[str, list[str]] = field(default_factory=dict)
    mask_damage_grades: list[dict[str, Any]] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    error: str | None = None
    sample_eval_top1_accuracy: float | None = None
    sample_eval_top5_accuracy: float | None = None
    sample_eval_cer: float | None = None
    sample_eval_mask_token_f1: float | None = None
    sample_eval_cer_full: float | None = None
    sample_eval_mask_token_f1_full: float | None = None
    running_eval_sample_count: int | None = None
    running_eval_top1_micro_accuracy: float | None = None
    running_eval_top5_micro_accuracy: float | None = None
    running_eval_cer: float | None = None
    running_eval_mask_token_f1: float | None = None
    running_eval_cer_full: float | None = None
    running_eval_mask_token_f1_full: float | None = None


@dataclass(frozen=True)
class InferenceResult:
    candidates: list[str]
    top5_predictions: dict[str, list[str]]


class InferenceBackend(Protocol):
    model_path: str
    adapter_path: str | None

    def predict(
        self,
        sample: InferenceSample,
        generation_config: dict[str, Any],
    ) -> list[str] | InferenceResult:
        """Return decoded candidates and optional top-5 predictions."""

    def predict_batch(
        self,
        samples: list[InferenceSample],
        generation_config: dict[str, Any],
    ) -> list[list[str] | InferenceResult]:
        """Return decoded candidates and optional top-5 predictions."""


def build_inference_messages(
    config: ExperimentConfig,
    record: SftRecord,
    *,
    image_base_path: str | Path | None = None,
    allow_absolute_images: bool = False,
) -> list[dict[str, Any]]:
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
                "image": str(
                    resolve_image_path(
                        config,
                        record,
                        image_base_path=image_base_path,
                        allow_absolute=allow_absolute_images,
                    )
                ),
            },
        )

    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": config.data.instruction}],
        },
        {"role": "user", "content": user_content},
    ]


def build_inference_sample(
    config: ExperimentConfig,
    record: SftRecord,
    *,
    split: str,
    image_base_path: str | Path | None = None,
    allow_absolute_images: bool = False,
) -> InferenceSample:
    image_path = None
    if not config.data.text_only and record.image:
        image_path = str(
            resolve_image_path(
                config,
                record,
                image_base_path=image_base_path,
                allow_absolute=allow_absolute_images,
            )
        )
    return InferenceSample(
        sample_name=record.sample_name,
        split=split,
        input_text=record.input_text,
        target_text=record.target_text,
        image=record.image,
        image_path=image_path,
        messages=build_inference_messages(
            config,
            record,
            image_base_path=image_base_path,
            allow_absolute_images=allow_absolute_images,
        ),
        mask_damage_grades=record.mask_damage_grades,
    )


def resolve_generation_config(
    config: ExperimentConfig,
    *,
    validation: bool = False,
) -> dict[str, Any]:
    max_new_tokens = config.inference.max_new_tokens
    if validation and config.inference.validation_max_new_tokens is not None:
        max_new_tokens = config.inference.validation_max_new_tokens
    generation = {
        "max_new_tokens": max_new_tokens,
        "num_beams": config.inference.num_beams,
        "num_return_sequences": config.inference.num_return_sequences,
        "do_sample": config.inference.do_sample,
        "use_cache": config.inference.use_cache,
    }
    if config.inference.min_new_tokens is not None:
        generation["min_new_tokens"] = config.inference.min_new_tokens
    if config.inference.temperature is not None:
        generation["temperature"] = config.inference.temperature
    if config.inference.top_p is not None:
        generation["top_p"] = config.inference.top_p
    if config.inference.top_k is not None:
        generation["top_k"] = config.inference.top_k
    if config.inference.repetition_penalty is not None:
        generation["repetition_penalty"] = config.inference.repetition_penalty
    if config.inference.presence_penalty is not None:
        generation["presence_penalty"] = config.inference.presence_penalty
    return generation


def prediction_record_from_candidates(
    sample: InferenceSample,
    *,
    candidates: list[str],
    top5_predictions: dict[str, list[str]] | None = None,
    backend: InferenceBackend,
    generation_config: dict[str, Any],
    error: str | None = None,
) -> PredictionRecord:
    return PredictionRecord(
        sample_name=sample.sample_name,
        split=sample.split,
        input_text=sample.input_text,
        target_text=sample.target_text,
        prediction_text=candidates[0] if candidates else "",
        candidates=candidates,
        top5_predictions=top5_predictions or {},
        image=sample.image,
        model_path=backend.model_path,
        adapter_path=backend.adapter_path,
        generation_config=generation_config,
        mask_damage_grades=sample.mask_damage_grades,
        error=error,
    )


def write_prediction_records(
    records: list[PredictionRecord],
    output_path: str | Path,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(_prediction_record_json(record) + "\n")
    return path


def prediction_record_json(record: PredictionRecord) -> str:
    return _prediction_record_json(record)


def _prediction_record_json(record: PredictionRecord) -> str:
    payload = asdict(record)
    payload.pop("candidates", None)
    payload.pop("mask_damage_grades", None)
    optional_fields = (
        "error",
        "sample_eval_top1_accuracy",
        "sample_eval_top5_accuracy",
        "sample_eval_cer",
        "sample_eval_mask_token_f1",
        "sample_eval_cer_full",
        "sample_eval_mask_token_f1_full",
        "running_eval_sample_count",
        "running_eval_top1_micro_accuracy",
        "running_eval_top5_micro_accuracy",
        "running_eval_cer",
        "running_eval_mask_token_f1",
        "running_eval_cer_full",
        "running_eval_mask_token_f1_full",
    )
    for field_name in optional_fields:
        if payload.get(field_name) is None:
            payload.pop(field_name, None)
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _append_prediction_record(
    handle: Any,
    record: PredictionRecord,
) -> None:
    handle.write(_prediction_record_json(record) + "\n")
    handle.flush()


def load_prediction_records(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _limited_records(
    records: list[SftRecord],
    limit: int | None,
) -> list[SftRecord]:
    if limit is None or limit < 0:
        return records
    return records[:limit]


def _record_batches(
    records: list[SftRecord],
    batch_size: int,
) -> list[list[SftRecord]]:
    size = max(int(batch_size), 1)
    return [
        records[index : index + size] for index in range(0, len(records), size)
    ]


def _predict_batch(
    backend: InferenceBackend,
    samples: list[InferenceSample],
    generation_config: dict[str, Any],
) -> list[InferenceResult]:
    predict_batch = getattr(backend, "predict_batch", None)
    if callable(predict_batch):
        return [
            _normalize_inference_result(result)
            for result in predict_batch(samples, generation_config)
        ]
    return [
        _normalize_inference_result(backend.predict(sample, generation_config))
        for sample in samples
    ]


def _normalize_inference_result(
    result: list[str] | InferenceResult,
) -> InferenceResult:
    if isinstance(result, InferenceResult):
        return result
    return InferenceResult(candidates=result, top5_predictions={})


def _is_cuda_out_of_memory(exc: Exception) -> bool:
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a runtime dependency
        torch = None

    if torch is not None and isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    message = str(exc).lower()
    return "out of memory" in message and (
        "cuda" in message or "cudnn" in message or "gpu" in message
    )


def _empty_cuda_cache() -> None:
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a runtime dependency
        return

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _record_with_streaming_eval(
    record: PredictionRecord,
    sample_metrics: list[SampleMetrics],
) -> PredictionRecord:
    if not record.target_text.strip():
        return record

    sample = evaluate_sample(
        asdict(record),
        fallback_sample_name=record.sample_name,
    )
    sample_metrics.append(sample)
    summary = summarize_samples(sample_metrics)
    return replace(
        record,
        sample_eval_top1_accuracy=sample.top1_accuracy,
        sample_eval_top5_accuracy=sample.top5_accuracy,
        sample_eval_cer=sample.cer,
        sample_eval_mask_token_f1=sample.mask_token_f1,
        sample_eval_cer_full=sample.cer_full,
        sample_eval_mask_token_f1_full=sample.mask_token_f1_full,
        running_eval_sample_count=summary.sample_count,
        running_eval_top1_micro_accuracy=summary.top1_micro_accuracy,
        running_eval_top5_micro_accuracy=summary.top5_micro_accuracy,
        running_eval_cer=summary.cer,
        running_eval_mask_token_f1=summary.mask_token_f1,
        running_eval_cer_full=summary.cer_full,
        running_eval_mask_token_f1_full=summary.mask_token_f1_full,
    )


def _update_progress_eval_postfix(
    progress: Any,
    record: PredictionRecord,
) -> None:
    if record.running_eval_sample_count is None:
        return
    set_postfix = getattr(progress, "set_postfix", None)
    if not callable(set_postfix):
        return
    set_postfix(
        top1=f"{record.running_eval_top1_micro_accuracy:.4f}",
        top5=f"{record.running_eval_top5_micro_accuracy:.4f}",
        cer=f"{record.running_eval_cer:.4f}",
        mask_f1=f"{record.running_eval_mask_token_f1:.4f}",
    )


def run_records_inference(
    config: ExperimentConfig,
    records: list[SftRecord],
    *,
    split: str,
    output_path: str | Path,
    backend: InferenceBackend,
    limit: int | None = None,
    batch_size: int | None = None,
    continue_on_error: bool = True,
    validation: bool = False,
) -> list[PredictionRecord]:
    generation_config = resolve_generation_config(config, validation=validation)
    predictions: list[PredictionRecord] = []
    sample_metrics: list[SampleMetrics] = []
    inference_records = _limited_records(records, limit)
    effective_batch_size = max(
        int(batch_size or config.inference.batch_size),
        1,
    )
    logger.info(
        "Running inference on %s records with batch size %s",
        len(inference_records),
        effective_batch_size,
    )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        progress = tqdm(
            total=len(inference_records),
            desc=f"Inference {split}",
            unit="record",
        )
        try:
            record_index = 0
            current_batch_size = effective_batch_size
            while record_index < len(inference_records):
                batch = inference_records[
                    record_index : record_index + current_batch_size
                ]
                samples = [
                    build_inference_sample(
                        config,
                        record,
                        split=split,
                    )
                    for record in batch
                ]
                try:
                    batch_results = _predict_batch(
                        backend,
                        samples,
                        generation_config,
                    )
                    if len(batch_results) != len(samples):
                        raise ValueError(
                            "Inference backend returned "
                            f"{len(batch_results)} predictions for "
                            f"{len(samples)} samples"
                        )
                    for sample, result in zip(samples, batch_results):
                        record = prediction_record_from_candidates(
                            sample,
                            candidates=result.candidates,
                            top5_predictions=result.top5_predictions,
                            backend=backend,
                            generation_config=generation_config,
                        )
                        record = _record_with_streaming_eval(
                            record,
                            sample_metrics,
                        )
                        predictions.append(record)
                        _append_prediction_record(handle, record)
                        _update_progress_eval_postfix(progress, record)
                    progress.update(len(samples))
                    record_index += len(batch)
                except Exception as exc:
                    if _is_cuda_out_of_memory(exc):
                        _empty_cuda_cache()
                        if len(batch) > 1:
                            reduced_batch_size = max(
                                current_batch_size // 2,
                                1,
                            )
                            logger.warning(
                                "CUDA out of memory during inference with "
                                "batch size %s; retrying from sample %s with "
                                "batch size %s",
                                len(batch),
                                record_index,
                                reduced_batch_size,
                            )
                            current_batch_size = reduced_batch_size
                            continue
                    if not continue_on_error:
                        raise
                    for sample in samples:
                        record = prediction_record_from_candidates(
                            sample,
                            candidates=[],
                            backend=backend,
                            generation_config=generation_config,
                            error=str(exc),
                        )
                        record = _record_with_streaming_eval(
                            record,
                            sample_metrics,
                        )
                        predictions.append(record)
                        _append_prediction_record(handle, record)
                        _update_progress_eval_postfix(progress, record)
                    progress.update(len(samples))
                    record_index += len(batch)
        finally:
            progress.close()
    return predictions


def run_single_record_inference(
    config: ExperimentConfig,
    record: SftRecord,
    *,
    split: str,
    output_path: str | Path,
    backend: InferenceBackend,
    continue_on_error: bool = True,
    image_base_path: str | Path | None = None,
    allow_absolute_images: bool = False,
) -> PredictionRecord:
    generation_config = resolve_generation_config(config)
    sample = build_inference_sample(
        config,
        record,
        split=split,
        image_base_path=image_base_path,
        allow_absolute_images=allow_absolute_images,
    )
    try:
        results = _predict_batch(backend, [sample], generation_config)
        if len(results) != 1:
            raise ValueError(
                "Inference backend returned "
                f"{len(results)} predictions for 1 sample"
            )
        result = results[0]
        prediction = prediction_record_from_candidates(
            sample,
            candidates=result.candidates,
            top5_predictions=result.top5_predictions,
            backend=backend,
            generation_config=generation_config,
        )
    except Exception as exc:
        if not continue_on_error:
            raise
        prediction = prediction_record_from_candidates(
            sample,
            candidates=[],
            backend=backend,
            generation_config=generation_config,
            error=str(exc),
        )

    prediction = _record_with_streaming_eval(prediction, [])
    write_prediction_records([prediction], output_path)
    return prediction


def run_split_inference(
    config: ExperimentConfig,
    *,
    split: str,
    output_path: str | Path,
    backend: InferenceBackend,
    limit: int | None = None,
    batch_size: int | None = None,
    continue_on_error: bool = True,
) -> list[PredictionRecord]:
    records = load_sft_records(config, split)
    preflight_sft_images(config, records)
    return run_records_inference(
        config,
        records,
        split=split,
        output_path=output_path,
        backend=backend,
        limit=limit,
        batch_size=batch_size,
        continue_on_error=continue_on_error,
    )
