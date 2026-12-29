"""Typed experiment config used by SFT and logging helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _section(payload: dict[str, Any], key: str) -> dict[str, Any]:
    value = payload.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"Expected config section '{key}' to be a mapping")
    return value


@dataclass
class RuntimeConfig:
    output_dir: str = ".outputs/sft"
    log_level: str = "INFO"
    seed: int = 3407
    debug: bool = False


@dataclass
class WandbConfig:
    enabled: bool = True
    project: str = "hdr-vlm"
    run_name: str | None = None


@dataclass
class LoggingConfig:
    wandb: WandbConfig = field(default_factory=WandbConfig)


@dataclass
class ModelConfig:
    path: str = "checkpoints/Qwen3-VL-2B-Instruct"
    max_seq_length: int = 12288
    image_size: int = 1024
    load_in_4bit: bool = True
    load_in_8bit: bool = False
    full_finetuning: bool = False


@dataclass
class LoraConfig:
    r: int = 16
    alpha: int = 16
    dropout: float = 0.0
    bias: str = "none"
    target_modules: str = "all-linear"
    modules_to_save: list[str] = field(default_factory=list)
    finetune_vision_layers: bool = False
    finetune_language_layers: bool = True
    finetune_attention_modules: bool = True
    finetune_mlp_modules: bool = True
    use_rslora: bool = False


@dataclass
class DataConfig:
    root: str = "data/synth-rubbings-mini"
    train_source: str = "origin"
    train_split: str = "train"
    val_split: str = "val"
    sample_order: str = "ordered"
    text_only: bool = False
    instruction: str = (
        "Restore the missing text spans. Return only the replacement text "
        "for the placeholders."
    )


@dataclass
class TrainingConfig:
    eval_on_start: bool = False
    num_train_epochs: int = 10
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 20.0
    learning_rate: float = 5.0e-5
    weight_decay: float = 0.0
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    logging_steps: int = 1
    eval_strategy: str = "epoch"
    eval_steps: int | float | None = None
    save_strategy: str = "epoch"
    save_total_limit: int = 2
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    bf16: bool = True
    bf16_full_eval: bool = True
    fp16: bool = False
    eval_accumulation_steps: int = 1
    gradient_checkpointing: str | bool = "unsloth"
    optim: str = "adamw_8bit"
    report_to: list[str] = field(default_factory=lambda: ["wandb"])
    remove_unused_columns: bool = False
    dataset_kwargs: dict[str, Any] = field(
        default_factory=lambda: {"skip_prepare_dataset": True}
    )
    dataset_num_proc: int | None = 1
    dataloader_num_workers: int = 0
    dataloader_pin_memory: bool = True
    dataloader_persistent_workers: bool = False
    dataloader_prefetch_factor: int | None = None
    include_tokens_per_second: bool = False
    include_num_input_tokens_seen: bool = False
    max_steps: int = -1


@dataclass
class InferenceConfig:
    test_split: str = "test"
    run_final_validation: bool = False
    run_validation_metrics: bool = False
    validation_batches: int = 2
    validation_batch_size: int | None = None
    batch_size: int = 1
    load_in_4bit: bool | None = None
    load_in_8bit: bool | None = None
    dtype: str | None = None
    max_new_tokens: int = 512
    min_new_tokens: int | None = None
    validation_max_new_tokens: int | None = None
    num_beams: int = 1
    num_return_sequences: int = 1
    do_sample: bool = False
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    presence_penalty: float | None = None
    use_cache: bool = True


@dataclass
class ExperimentConfig:
    experiment_name: str
    stage: str = "sft"
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    config_path: Path | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ExperimentConfig":
        runtime = RuntimeConfig(**_section(payload, "runtime"))
        wandb = WandbConfig(**_section(_section(payload, "logging"), "wandb"))
        logging = LoggingConfig(wandb=wandb)
        model = ModelConfig(**_section(payload, "model"))
        lora = LoraConfig(**_section(payload, "lora"))
        data = DataConfig(**_section(payload, "data"))
        training = TrainingConfig(**_section(payload, "training"))
        inference = InferenceConfig(**_section(payload, "inference"))
        experiment_name = str(payload["experiment_name"])
        stage = str(payload.get("stage", "sft"))
        if not logging.wandb.run_name:
            logging.wandb.run_name = experiment_name
        return cls(
            experiment_name=experiment_name,
            stage=stage,
            runtime=runtime,
            logging=logging,
            model=model,
            lora=lora,
            data=data,
            training=training,
            inference=inference,
        )
