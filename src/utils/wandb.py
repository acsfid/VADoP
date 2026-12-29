"""Optional Weights & Biases helpers."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from src.config.schema import ExperimentConfig

_EVAL_WANDB_SUFFIX = "-eval"


def _to_serializable(value: Any) -> Any:
    if is_dataclass(value):
        return {
            key: _to_serializable(item) for key, item in asdict(value).items()
        }
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _to_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serializable(item) for item in value]
    return value


def serialize_config(config: ExperimentConfig) -> dict[str, Any]:
    """Convert the typed config into a wandb-safe payload."""

    payload = _to_serializable(config)
    payload["config_path"] = str(getattr(config, "config_path", ""))
    return payload


def serialize_config_yaml(config: ExperimentConfig) -> str:
    """Render the resolved experiment config as YAML for artifact-style inspection."""

    return yaml.safe_dump(
        serialize_config(config),
        sort_keys=False,
        allow_unicode=False,
    )


def build_wandb_config_payload(config: ExperimentConfig) -> dict[str, Any]:
    """Build the canonical W&B config payload shared by all runtimes."""

    payload = serialize_config(config)
    payload["full_yaml_config"] = serialize_config_yaml(config)
    return payload


class WandbRun:
    """Tiny wrapper around an optional wandb run."""

    def __init__(self, run: Any | None = None) -> None:
        self._run = run

    @property
    def enabled(self) -> bool:
        return self._run is not None

    def log(
        self,
        metrics: dict[str, Any],
        *,
        step: int | None = None,
        commit: bool | None = None,
    ) -> None:
        if self._run is None:
            return
        log_kwargs: dict[str, Any] = {}
        if step is not None:
            log_kwargs["step"] = step
        if commit is not None:
            log_kwargs["commit"] = commit
        if log_kwargs:
            self._run.log(metrics, **log_kwargs)
            return
        self._run.log(metrics)

    def finish(self) -> None:
        if self._run is None:
            return
        self._run.finish()


def _configure_run_metrics(run: Any) -> None:
    if not hasattr(run, "define_metric"):
        return
    run.define_metric("epoch")
    run.define_metric("global_step")
    for metric_pattern in ("train/*", "val/*", "eval/*"):
        run.define_metric(metric_pattern, step_metric="global_step")


def _append_eval_suffix(value: str) -> str:
    normalized = str(value).strip()
    if not normalized:
        return normalized
    if normalized.endswith(_EVAL_WANDB_SUFFIX):
        return normalized
    return f"{normalized}{_EVAL_WANDB_SUFFIX}"


def resolve_wandb_project_name(
    config: ExperimentConfig, *, job_type: str
) -> str:
    """Resolve the W&B project name for the current job type."""

    project_name = str(config.logging.wandb.project).strip()
    if job_type == "evaluate":
        return _append_eval_suffix(project_name)
    return project_name


def resolve_wandb_run_name(config: ExperimentConfig, *, job_type: str) -> str:
    """Resolve the W&B display name for the current job type."""

    run_name = str(
        config.logging.wandb.run_name or config.experiment_name
    ).strip()
    if job_type == "evaluate":
        return _append_eval_suffix(run_name)
    return run_name


def init_wandb_run(
    config: ExperimentConfig,
    *,
    job_type: str,
    tags: list[str] | None = None,
) -> WandbRun:
    """Initialize wandb when enabled in config."""

    if not config.logging.wandb.enabled:
        return WandbRun()

    import wandb

    run = wandb.init(
        project=resolve_wandb_project_name(config, job_type=job_type),
        name=resolve_wandb_run_name(config, job_type=job_type),
        config=build_wandb_config_payload(config),
        job_type=job_type,
        dir=config.runtime.output_dir,
        tags=tags or [config.stage],
        reinit=True,
    )
    _configure_run_metrics(run)
    return WandbRun(run)
