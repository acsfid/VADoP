"""Backward-compatible batch inference CLI wrapper."""

from __future__ import annotations

from src.inference import batch_predict

_auto_eval_run_name = batch_predict._auto_eval_run_name
_default_output_path = batch_predict._default_output_path
_has_annotations = batch_predict._has_annotations
_load_backend = batch_predict._load_backend
_run_automatic_eval = batch_predict._run_automatic_eval
parse_args = batch_predict.parse_args


def main() -> None:
    batch_predict.main()

__all__ = [
    "_auto_eval_run_name",
    "_default_output_path",
    "_has_annotations",
    "_load_backend",
    "_run_automatic_eval",
    "main",
    "parse_args",
]


if __name__ == "__main__":
    main()
