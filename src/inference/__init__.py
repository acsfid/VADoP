"""Reusable inference helpers for SFT adapters."""

from src.inference.core import (
    InferenceResult,
    InferenceSample,
    PredictionRecord,
    build_inference_sample,
    load_prediction_records,
    prediction_record_json,
    run_records_inference,
    run_single_record_inference,
    run_split_inference,
    write_prediction_records,
)


def __getattr__(name: str):
    if name != "QwenUnslothInferenceBackend":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from src.inference.qwen_unsloth import QwenUnslothInferenceBackend

    return QwenUnslothInferenceBackend

__all__ = [
    "InferenceSample",
    "InferenceResult",
    "PredictionRecord",
    "QwenUnslothInferenceBackend",
    "build_inference_sample",
    "load_prediction_records",
    "prediction_record_json",
    "run_records_inference",
    "run_single_record_inference",
    "run_split_inference",
    "write_prediction_records",
]
