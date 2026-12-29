"""Validation-loss entrypoint for full SFT checkpoints."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from src.config import ExperimentConfig, load_experiment_config
from src.finetune.sft_unsloth import _build_sft_config, _build_trainer
from src.utils.collators import build_unsloth_vision_collator
from src.utils.datasets import build_sft_dataset
from src.utils.logging import configure_logging, resolve_run_output_dir
from src.utils.masking import add_masking_tokens
from src.utils.messages import flatten_messages_for_language_model
from src.utils.model_loading import loads_as_language_model
from src.utils.seed import seed_everything
from src.utils.wandb import init_wandb_run

_VAL_LOSS_RUN_SUFFIX = "-val-loss"


def _default_shared_config_path(config_path: str | Path) -> Path | None:
    path = Path(config_path)
    default_path = path.parent / "shared.yaml"
    if default_path.exists():
        return default_path

    stem_prefix = path.stem[:1]
    use_v3 = stem_prefix.isdigit() and int(stem_prefix) >= 3
    preferred_name = "shared_v3.yaml" if use_v3 else "shared_v2.yaml"
    preferred_path = path.parent / preferred_name
    if preferred_path.exists():
        return preferred_path

    fallback_path = path.parent / "shared_v2.yaml"
    if fallback_path.exists():
        return fallback_path
    return None


def load_val_loss_config(
    config_path: str | Path,
    shared_config_path: str | Path | None = None,
) -> ExperimentConfig:
    resolved_shared_config_path = (
        Path(shared_config_path)
        if shared_config_path is not None
        else _default_shared_config_path(config_path)
    )
    return load_experiment_config(config_path, resolved_shared_config_path)


def _with_val_loss_suffix(run_name: str | None, *, experiment_name: str) -> str:
    resolved = (run_name or "").strip() or experiment_name
    if resolved.endswith(_VAL_LOSS_RUN_SUFFIX):
        return resolved
    return f"{resolved}{_VAL_LOSS_RUN_SUFFIX}"


def _resolve_load_quantization(config: ExperimentConfig) -> tuple[bool, bool]:
    load_in_4bit = (
        config.inference.load_in_4bit
        if config.inference.load_in_4bit is not None
        else config.model.load_in_4bit
    )
    load_in_8bit = (
        config.inference.load_in_8bit
        if config.inference.load_in_8bit is not None
        else config.model.load_in_8bit
    )
    return bool(load_in_4bit), bool(load_in_8bit)


def load_full_checkpoint(
    config: ExperimentConfig,
    *,
    language_model: bool,
    logger: Any,
) -> tuple[Any, Any]:
    """Load a complete checkpoint directly, without attaching a PEFT adapter."""

    from unsloth import FastLanguageModel, FastVisionModel

    from src.inference.qwen_unsloth import _resolve_torch_dtype

    model_loader = FastLanguageModel if language_model else FastVisionModel
    load_in_4bit, load_in_8bit = _resolve_load_quantization(config)
    load_kwargs = {
        "model_name": config.model.path,
        "max_seq_length": config.model.max_seq_length,
        "load_in_4bit": load_in_4bit,
        "load_in_8bit": load_in_8bit,
        "full_finetuning": config.model.full_finetuning,
    }
    dtype = _resolve_torch_dtype(config.inference.dtype)
    if dtype is not None:
        load_kwargs["dtype"] = dtype

    logger.info(
        "Loading full checkpoint | path=%s language_model=%s",
        config.model.path,
        language_model,
    )
    model, processor = model_loader.from_pretrained(**load_kwargs)
    tokenizer = getattr(processor, "tokenizer", processor)
    added_tokens = add_masking_tokens(tokenizer)
    if added_tokens:
        resize_embeddings = getattr(model, "resize_token_embeddings", None)
        if callable(resize_embeddings):
            resize_embeddings(len(tokenizer))
        logger.info(
            "Added %d masking tokens to the tokenizer and resized model embeddings.",
            added_tokens,
        )
    model_loader.for_training(model)
    return model, processor


def _flatten_language_dataset(
    dataset: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            **sample,
            "messages": flatten_messages_for_language_model(sample["messages"]),
        }
        for sample in dataset
    ]


def _build_eval_sft_config(config: ExperimentConfig, output_dir: Path) -> Any:
    config.training.report_to = []
    config.training.do_train = False  # type: ignore[attr-defined]
    return _build_sft_config(config, output_dir)


def _build_eval_trainer(
    *,
    config: ExperimentConfig,
    model: Any,
    processor: Any,
    eval_dataset: list[dict[str, Any]],
    language_model: bool,
    output_dir: Path,
) -> Any:
    args = _build_eval_sft_config(config, output_dir)
    train_dataset: list[dict[str, Any]] = []
    data_collator = None
    if language_model:
        eval_dataset = _flatten_language_dataset(eval_dataset)
    else:
        data_collator = build_unsloth_vision_collator(model, processor, config)

    return _build_trainer(
        model=model,
        processor=processor,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        args=args,
    )


def _wandb_payload(
    *,
    config: ExperimentConfig,
    eval_metrics: dict[str, Any],
    sample_count: int,
) -> dict[str, Any]:
    loss = eval_metrics.get("eval_loss")
    if loss is None:
        loss = eval_metrics.get("loss")
    if loss is None:
        raise RuntimeError(
            "Trainer evaluation did not return eval_loss or loss: "
            f"{sorted(eval_metrics)}"
        )
    return {
        "val/loss": float(loss),
        "val/sample_count": sample_count,
        "val/text_only": config.data.text_only,
        "val/checkpoint": config.model.path,
    }


def run(config: ExperimentConfig) -> dict[str, Any]:
    config.logging.wandb.run_name = _with_val_loss_suffix(
        config.model.path,
        experiment_name=config.experiment_name,
    )

    os.environ.setdefault("WANDB_CONSOLE", "wrap")
    os.environ.setdefault("WANDB_PROJECT", config.logging.wandb.project)
    seed_everything(config.runtime.seed)
    output_dir = resolve_run_output_dir(
        config.runtime.output_dir,
        run_name=config.logging.wandb.run_name,
        experiment_name=config.experiment_name,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(
        config.runtime.log_level,
        output_dir=output_dir,
        run_name=config.logging.wandb.run_name,
        experiment_name=config.experiment_name,
    )

    language_model = loads_as_language_model(
        config.model.path,
        text_only=config.data.text_only,
    )
    if language_model and not config.data.text_only:
        raise ValueError(
            "Language-model checkpoints require text-only validation; set "
            "data.text_only: true in the validation config or use a VLM "
            "checkpoint for image+text validation."
        )

    logger.info(
        "Loading validation split | split=%s text_only=%s",
        config.data.val_split,
        config.data.text_only,
    )
    eval_dataset = build_sft_dataset(config, config.data.val_split)
    model, processor = load_full_checkpoint(
        config,
        language_model=language_model,
        logger=logger,
    )
    trainer = _build_eval_trainer(
        config=config,
        model=model,
        processor=processor,
        eval_dataset=eval_dataset,
        language_model=language_model,
        output_dir=output_dir,
    )
    eval_metrics = trainer.evaluate()
    payload = _wandb_payload(
        config=config,
        eval_metrics=eval_metrics,
        sample_count=len(eval_dataset),
    )

    wandb_run = init_wandb_run(
        config, job_type="val-loss", tags=[config.stage, "val-loss"]
    )
    try:
        wandb_run.log(payload)
    finally:
        wandb_run.finish()

    logger.info(
        "Validation loss complete | checkpoint=%s split=%s samples=%s val_loss=%s",
        config.model.path,
        config.data.val_split,
        len(eval_dataset),
        payload["val/loss"],
    )
    print(f"val/loss={payload['val/loss']}")
    return payload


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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(load_val_loss_config(args.config, args.shared_config))


if __name__ == "__main__":
    main()
