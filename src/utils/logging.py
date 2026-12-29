"""Shared Loguru helpers for CLI and training entrypoints."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from loguru import logger

_LOG_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | {extra[name]} | {message}"
)
_LOGGER_NAME = "sinovisionencoder"

logger.configure(extra={"name": _LOGGER_NAME})


class RepositoryLogger:
    """Small Loguru facade that accepts existing %-style call sites."""

    def __init__(self, name: str = _LOGGER_NAME):
        self.name = name
        self._logger = logger.bind(name=name)

    def bind(self, **kwargs):
        bound = RepositoryLogger(self.name)
        bound._logger = self._logger.bind(**kwargs)
        return bound

    def _format(self, message: str, args: tuple[object, ...]) -> str:
        if not args:
            return str(message)
        try:
            return str(message) % args
        except (TypeError, ValueError):
            return str(message).format(*args)

    def debug(self, message: str, *args, **kwargs) -> None:
        self._logger.debug(self._format(message, args), **kwargs)

    def info(self, message: str, *args, **kwargs) -> None:
        self._logger.info(self._format(message, args), **kwargs)

    def warning(self, message: str, *args, **kwargs) -> None:
        self._logger.warning(self._format(message, args), **kwargs)

    def error(self, message: str, *args, **kwargs) -> None:
        self._logger.error(self._format(message, args), **kwargs)


def resolve_run_name(
    run_name: str | None = None,
    *,
    experiment_name: str | None = None,
) -> str:
    """Resolve the user-facing run name used across log sinks."""

    candidate = (run_name or "").strip() or (experiment_name or "").strip()
    return candidate or "run"


def sanitize_run_name(run_name: str) -> str:
    """Convert a run name into a filesystem-safe basename."""

    normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", run_name.strip())
    normalized = normalized.strip(".-")
    return normalized or "run"


def resolve_run_output_dir(
    output_dir: str | Path,
    *,
    run_name: str | None = None,
    experiment_name: str | None = None,
) -> Path:
    """Resolve the run-scoped output directory."""

    base_dir = Path(output_dir)
    resolved_run_name = resolve_run_name(
        run_name,
        experiment_name=experiment_name,
    )
    sanitized_run_name = sanitize_run_name(resolved_run_name)
    if sanitize_run_name(base_dir.name) == sanitized_run_name:
        return base_dir
    return base_dir / sanitized_run_name


def configure_logging(
    level: str = "INFO",
    *,
    output_dir: str | Path | None = None,
    run_name: str | None = None,
    experiment_name: str | None = None,
):
    """Configure and return the shared repository Loguru logger."""

    del output_dir, run_name, experiment_name
    logger.remove()
    logger.add(
        sys.stdout,
        level=str(level).upper(),
        format=_LOG_FORMAT,
        enqueue=False,
        backtrace=False,
        diagnose=False,
    )
    return RepositoryLogger(_LOGGER_NAME)


def get_logger(name: str = _LOGGER_NAME):
    """Return a named Loguru logger without changing configured sinks."""

    return RepositoryLogger(name)
