"""Unsloth SFT entrypoint for Qwen3-VL experiments."""

from __future__ import annotations

from unsloth import FastLanguageModel, FastVisionModel  # isort: skip

import argparse
import inspect
import json
import os
import shutil
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from src.config import ExperimentConfig, load_experiment_config
from src.evaluation.metrics import evaluate_sample, summarize_samples
from src.utils.datasets import (
    build_sft_dataset,
    load_sft_records,
    preflight_sft_images,
)
from src.utils.logging import configure_logging, resolve_run_output_dir
from src.utils.masking import add_masking_tokens
from src.utils.messages import flatten_messages_for_language_model
from src.utils.model_loading import loads_as_language_model
from src.utils.seed import seed_everything

_OPTIONAL_SFT_CONFIG_KEYS = {
    "dataset_num_proc",
    "include_tokens_per_second",
    "include_num_input_tokens_seen",
}
_UNEXPECTED_KEYWORD_PREFIX = "unexpected keyword argument "
_UNSLOTH_IGNORED_TOKENIZER_NAMES_ENV = "UNSLOTH_IGNORED_TOKENIZER_NAMES"
_SMOKE_RUN_SUFFIX = "-smoke"
_SMOKE_SAMPLE_LIMIT = 16
_LORA_PARAMETER_MARKERS = (".lora_", "lora_A", "lora_B")
_QWEN3_LLM_LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
_VLM_ARCHITECTURE_MODULES = [
    ("model.visual.patch_embed", ".visual.patch_embed"),
    ("model.visual.pos_embed", ".visual.pos_embed"),
    ("model.visual.rotary_pos_emb", ".visual.rotary_pos_emb"),
    ("model.visual.blocks", ".visual.blocks"),
    ("model.visual.merger", ".visual.merger"),
    ("model.visual.deepstack_merger_list", ".visual.deepstack_merger_list"),
    ("model.language_model.embed_tokens", ".language_model.embed_tokens"),
    ("model.language_model.layers", ".language_model.layers"),
    ("model.language_model.norm", ".language_model.norm"),
    ("lm_head", ".lm_head"),
]
_LLM_ARCHITECTURE_MODULES = [
    ("model.embed_tokens", ".embed_tokens"),
    ("model.layers", ".layers"),
    ("model.norm", ".norm"),
    ("lm_head", ".lm_head"),
]


class _LazyQwenUnslothInferenceBackend:
    @classmethod
    def from_loaded(cls, **kwargs: Any) -> Any:
        return _load_qwen_unsloth_inference_backend().from_loaded(**kwargs)


QwenUnslothInferenceBackend: Any = _LazyQwenUnslothInferenceBackend


def run_records_inference(*args: Any, **kwargs: Any) -> Any:
    from src.inference.core import (
        run_records_inference as _run_records_inference,
    )

    return _run_records_inference(*args, **kwargs)


def _with_smoke_suffix(run_name: str | None, *, experiment_name: str) -> str:
    resolved_run_name = (run_name or "").strip() or experiment_name
    if resolved_run_name.endswith(_SMOKE_RUN_SUFFIX):
        return resolved_run_name
    return f"{resolved_run_name}{_SMOKE_RUN_SUFFIX}"


def _load_qwen_unsloth_inference_backend() -> Any:
    global QwenUnslothInferenceBackend
    if QwenUnslothInferenceBackend is _LazyQwenUnslothInferenceBackend:
        from src.inference.qwen_unsloth import (
            QwenUnslothInferenceBackend as backend,
        )

        QwenUnslothInferenceBackend = backend
    return QwenUnslothInferenceBackend


def _supports_sft_config_key(sft_config_type: Any, key: str) -> bool:
    try:
        signature = inspect.signature(sft_config_type)
    except (TypeError, ValueError):
        return True
    return key in signature.parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )


def _supports_kwarg(callable_obj: Any, key: str) -> bool:
    try:
        signature = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return True
    return key in signature.parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )


def _build_sft_config(
    config: ExperimentConfig,
    output_dir: Path,
    *,
    language_model: bool = False,
) -> Any:
    from trl import SFTConfig

    training = asdict(config.training)
    if int(training.get("dataloader_num_workers", 0)) <= 0:
        training["dataloader_persistent_workers"] = False
        training["dataloader_prefetch_factor"] = None
    if language_model:
        dataset_kwargs = dict(training.get("dataset_kwargs") or {})
        dataset_kwargs["skip_prepare_dataset"] = False
        training["dataset_kwargs"] = dataset_kwargs
        for key, value in {
            "assistant_only_loss": True,
            "completion_only_loss": True,
            "max_length": config.model.max_seq_length,
            "max_seq_length": config.model.max_seq_length,
        }.items():
            if _supports_sft_config_key(SFTConfig, key):
                training[key] = value
    training = {
        key: value
        for key, value in training.items()
        if key not in _OPTIONAL_SFT_CONFIG_KEYS
        or _supports_sft_config_key(SFTConfig, key)
    }
    training["output_dir"] = str(output_dir)
    training["seed"] = config.runtime.seed
    training["run_name"] = config.logging.wandb.run_name
    if not config.logging.wandb.enabled:
        training["report_to"] = []
    elif "wandb" not in training["report_to"]:
        training["report_to"].append("wandb")

    while True:
        try:
            return SFTConfig(**training)
        except TypeError as exc:
            message = str(exc)
            rejected_optional_key = next(
                (
                    key
                    for key in _OPTIONAL_SFT_CONFIG_KEYS
                    if (
                        f"{_UNEXPECTED_KEYWORD_PREFIX}'{key}'" in message
                        or f'{_UNEXPECTED_KEYWORD_PREFIX}"{key}"' in message
                    )
                ),
                None,
            )
            if (
                rejected_optional_key is not None
                and rejected_optional_key in training
            ):
                training.pop(rejected_optional_key)
                continue
            if "eval_strategy" not in message:
                raise
            training["evaluation_strategy"] = training.pop("eval_strategy")


def _model_name_or_path(model: Any) -> str | None:
    model_config = getattr(model, "config", None)
    name_or_path = getattr(model_config, "_name_or_path", None)
    if name_or_path is None:
        return None
    resolved_name = str(name_or_path).strip()
    return resolved_name or None


@contextmanager
def _ignore_untrained_token_scan_for_model(model: Any) -> Any:
    """Skip Unsloth's pre-collator untrained-token scan for raw VLM datasets."""

    model_name = _model_name_or_path(model)
    if model_name is None:
        yield
        return

    previous_value = os.environ.get(_UNSLOTH_IGNORED_TOKENIZER_NAMES_ENV)
    ignored_names = previous_value.splitlines() if previous_value else []
    if model_name not in ignored_names:
        ignored_names.append(model_name)
    os.environ[_UNSLOTH_IGNORED_TOKENIZER_NAMES_ENV] = "\n".join(ignored_names)
    try:
        yield
    finally:
        if previous_value is None:
            os.environ.pop(_UNSLOTH_IGNORED_TOKENIZER_NAMES_ENV, None)
        else:
            os.environ[_UNSLOTH_IGNORED_TOKENIZER_NAMES_ENV] = previous_value


def _build_trainer(
    *,
    model: Any,
    processor: Any,
    train_dataset: list[dict[str, Any]],
    eval_dataset: list[dict[str, Any]],
    data_collator: Any,
    args: Any,
) -> Any:
    from trl import SFTTrainer

    train_dataset = _to_hf_dataset(train_dataset)
    eval_dataset = _to_hf_dataset(eval_dataset)
    kwargs = {
        "model": model,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": data_collator,
        "args": args,
    }
    with _ignore_untrained_token_scan_for_model(model):
        try:
            return SFTTrainer(processing_class=processor, **kwargs)
        except TypeError as exc:
            if "processing_class" not in str(exc):
                raise
            return SFTTrainer(tokenizer=processor, **kwargs)


def _build_unsloth_vision_collator(
    model: Any,
    processor: Any,
    config: ExperimentConfig,
) -> Any:
    from src.utils.collators import build_unsloth_vision_collator

    return build_unsloth_vision_collator(model, processor, config)


def _to_hf_dataset(dataset: list[dict[str, Any]]) -> Any:
    from datasets import Dataset

    if dataset:
        return Dataset.from_list(dataset)
    return Dataset.from_list([{"sample_name": "", "messages": []}]).select([])


def _checkpoint_step(path: Path) -> int | None:
    if not path.name.startswith("checkpoint-"):
        return None
    suffix = path.name.removeprefix("checkpoint-")
    if not suffix.isdigit():
        return None
    return int(suffix)


def _best_checkpoint_logging_state(state: Any, logger: Any) -> Any:
    best_checkpoint = getattr(state, "best_model_checkpoint", None)
    if not best_checkpoint:
        logger.warning(
            "Could not resolve best checkpoint logging state because "
            "trainer.state.best_model_checkpoint is missing; using final trainer state."
        )
        return state

    best_step = _checkpoint_step(Path(best_checkpoint))
    if best_step is None:
        logger.warning(
            "Could not parse best checkpoint step from %s; using final trainer state.",
            best_checkpoint,
        )
        return state

    matching_entries = []
    for entry in getattr(state, "log_history", []) or []:
        if not isinstance(entry, dict):
            continue
        if entry.get("step") != best_step:
            continue
        epoch = entry.get("epoch")
        if epoch is None:
            continue
        matching_entries.append(entry)

    eval_entry = next(
        (
            entry
            for entry in matching_entries
            if any(str(key).startswith("eval_") for key in entry)
        ),
        None,
    )
    if eval_entry is not None:
        return SimpleNamespace(global_step=best_step, epoch=eval_entry["epoch"])
    if matching_entries:
        epoch = matching_entries[0]["epoch"]
        return SimpleNamespace(global_step=best_step, epoch=epoch)

    logger.warning(
        "Could not find epoch for best checkpoint step %s in trainer.state.log_history; "
        "using final trainer state.",
        best_step,
    )
    return state


def _prune_resume_checkpoints(output_dir: Path, logger: Any) -> None:
    checkpoints = [
        (step, path)
        for path in output_dir.glob("checkpoint-*")
        if path.is_dir() and (step := _checkpoint_step(path)) is not None
    ]
    if len(checkpoints) <= 1:
        return

    latest_step, latest_path = max(checkpoints, key=lambda item: item[0])
    for _step, path in checkpoints:
        if path == latest_path:
            continue
        shutil.rmtree(path)
        logger.info("Pruned non-latest resume checkpoint at %s", path)
    logger.info(
        "Kept latest resume checkpoint | step=%s path=%s",
        latest_step,
        latest_path,
    )


def _saves_tied_embedding_endpoint(modules_to_save: list[str]) -> bool:
    tied_embedding_modules = {
        "embed_tokens",
        "embedding",
        "word_embeddings",
        "lm_head",
    }
    return any(module in tied_embedding_modules for module in modules_to_save)


def _disable_tied_word_embeddings_for_saved_modules(
    model: Any,
    modules_to_save: list[str],
    logger: Any,
) -> None:
    model_config = getattr(model, "config", None)
    if model_config is None:
        return
    if not _saves_tied_embedding_endpoint(modules_to_save):
        return
    if getattr(model_config, "tie_word_embeddings", False) is not True:
        return

    model_config.tie_word_embeddings = False
    log_info = getattr(logger, "info", None)
    if callable(log_info):
        log_info(
            "Set model.config.tie_word_embeddings=False because LoRA modules_to_save "
            "includes tied embedding or LM head modules: %s",
            modules_to_save,
        )


def _language_lora_target_modules(target_modules: Any) -> Any:
    if target_modules == "all-linear":
        return _QWEN3_LLM_LORA_TARGET_MODULES
    return target_modules


def _parameter_count(parameter: Any) -> int:
    numel = getattr(parameter, "numel", None)
    if callable(numel):
        count = int(numel())
    else:
        count = 0
    if count == 0 and hasattr(parameter, "ds_numel"):
        count = int(parameter.ds_numel)
    if parameter.__class__.__name__ != "Params4bit":
        return count
    if hasattr(parameter, "element_size"):
        storage_bytes = parameter.element_size()
    elif not hasattr(parameter, "quant_storage"):
        storage_bytes = 1
    else:
        storage_bytes = parameter.quant_storage.itemsize
    return int(count * 2 * storage_bytes)


def _named_parameters_with_duplicate_endpoints(model: Any) -> Any:
    named_parameters = getattr(model, "named_parameters", None)
    if not callable(named_parameters):
        return []
    try:
        return named_parameters(remove_duplicate=False)
    except TypeError:
        return named_parameters()


def _is_trainable_parameter(parameter: Any) -> bool:
    return bool(getattr(parameter, "requires_grad", False))


def _is_lora_parameter_name(name: str) -> bool:
    return any(marker in name for marker in _LORA_PARAMETER_MARKERS)


def _is_embed_tokens_parameter_name(name: str) -> bool:
    parts = name.split(".")
    return "embed_tokens" in parts or "word_embeddings" in parts


def _is_lm_head_parameter_name(name: str) -> bool:
    return "lm_head" in name.split(".")


def _parameter_report_category(name: str, *, language_model: bool) -> str:
    if _is_lm_head_parameter_name(name):
        return "lm_head"
    if _is_embed_tokens_parameter_name(name):
        return "embed_tokens"
    if not language_model:
        if ".visual.deepstack_merger_list." in name:
            return "deepstack_merger"
        if ".visual.merger." in name:
            return "merger"
        if ".visual." in name:
            return "vision"
        if ".language_model." in name:
            return "language"
    if any(marker in name for marker in (".model.layers.", ".layers.")):
        return "language"
    if any(marker in name for marker in (".model.norm.", ".norm.")):
        return "language"
    if ".language_model." in name:
        return "language"
    return "other"


def _empty_parameter_counts(*, language_model: bool) -> dict[str, int | None]:
    counts: dict[str, int | None] = {
        "total": 0,
        "unique_total": 0,
        "language": 0,
        "embed_tokens": 0,
        "lm_head": 0,
        "other": 0,
    }
    if language_model:
        counts.update(
            {
                "vision": None,
                "merger": None,
                "deepstack_merger": None,
            }
        )
    else:
        counts.update(
            {
                "vision": 0,
                "merger": 0,
                "deepstack_merger": 0,
            }
        )
    return counts


def _empty_trainable_counts(
    *,
    language_model: bool,
) -> dict[str, int | float | None]:
    counts: dict[str, int | float | None] = {
        "total_trainable": 0,
        "percent_trainable": 0.0,
        "percent_trainable_unique": 0.0,
        "lora_language": 0,
        "total_lora": 0,
        "embed_tokens": 0,
        "lm_head": 0,
        "other_trainable": 0,
    }
    if language_model:
        counts.update(
            {
                "lora_vision": None,
                "lora_merger": None,
                "lora_deepstack_merger": None,
            }
        )
    else:
        counts.update(
            {
                "lora_vision": 0,
                "lora_merger": 0,
                "lora_deepstack_merger": 0,
            }
        )
    return counts


def _empty_tied_parameter_counts() -> dict[str, int | list[str]]:
    return {
        "duplicate_endpoint_total": 0,
        "duplicate_trainable_endpoint_total": 0,
        "duplicate_endpoint_names": [],
    }


def _architecture_module_lookup_key(name: str) -> str:
    return f".{name}" if name else ""


def _architecture_module_exists(
    module_lookup: dict[str, Any],
    *,
    normalized_name: str,
    marker: str,
) -> bool:
    if normalized_name == "lm_head" and "lm_head" in module_lookup:
        return True
    for module_name in module_lookup:
        lookup_key = _architecture_module_lookup_key(module_name)
        if lookup_key.endswith(marker):
            return True
    return False


def _ordered_architecture_modules(
    model: Any,
    *,
    language_model: bool,
) -> list[str]:
    named_modules = getattr(model, "named_modules", None)
    if not callable(named_modules):
        return []
    module_lookup = dict(named_modules())
    candidates = (
        _LLM_ARCHITECTURE_MODULES
        if language_model
        else _VLM_ARCHITECTURE_MODULES
    )
    return [
        normalized_name
        for normalized_name, marker in candidates
        if _architecture_module_exists(
            module_lookup,
            normalized_name=normalized_name,
            marker=marker,
        )
    ]


def build_param_report(
    model: Any,
    *,
    model_path: str,
    language_model: bool,
) -> dict[str, Any]:
    parameters = _empty_parameter_counts(language_model=language_model)
    trainables = _empty_trainable_counts(language_model=language_model)
    tied_parameters = _empty_tied_parameter_counts()
    seen_parameter_ids: set[int] = set()
    unique_trainable_total = 0

    for name, parameter in _named_parameters_with_duplicate_endpoints(model):
        count = _parameter_count(parameter)
        category = _parameter_report_category(
            name,
            language_model=language_model,
        )
        parameter_id = id(parameter)
        is_duplicate_endpoint = parameter_id in seen_parameter_ids
        if not is_duplicate_endpoint:
            seen_parameter_ids.add(parameter_id)
            parameters["unique_total"] = int(parameters["unique_total"] or 0) + count
        else:
            tied_parameters["duplicate_endpoint_total"] = (
                int(tied_parameters["duplicate_endpoint_total"]) + count
            )
            duplicate_endpoint_names = tied_parameters["duplicate_endpoint_names"]
            if isinstance(duplicate_endpoint_names, list):
                duplicate_endpoint_names.append(name)

        parameters["total"] = int(parameters["total"] or 0) + count
        if parameters.get(category) is not None:
            parameters[category] = int(parameters[category] or 0) + count

        if not _is_trainable_parameter(parameter):
            continue
        trainables["total_trainable"] = (
            int(trainables["total_trainable"] or 0) + count
        )
        if not is_duplicate_endpoint:
            unique_trainable_total += count
        else:
            tied_parameters["duplicate_trainable_endpoint_total"] = (
                int(tied_parameters["duplicate_trainable_endpoint_total"]) + count
            )
        if category in {"embed_tokens", "lm_head"}:
            trainables[category] = int(trainables[category] or 0) + count
        elif not _is_lora_parameter_name(name):
            trainables["other_trainable"] = (
                int(trainables["other_trainable"] or 0) + count
            )

        if not _is_lora_parameter_name(name):
            continue
        trainables["total_lora"] = (
            int(trainables["total_lora"] or 0) + count
        )
        lora_key = f"lora_{category}"
        if trainables.get(lora_key) is not None:
            trainables[lora_key] = int(trainables[lora_key] or 0) + count

    total = int(parameters["total"] or 0)
    unique_total = int(parameters["unique_total"] or 0)
    total_trainable = int(trainables["total_trainable"] or 0)
    trainables["percent_trainable"] = (
        round((total_trainable / total) * 100.0, 6) if total else 0.0
    )
    trainables["percent_trainable_unique"] = (
        round((unique_trainable_total / unique_total) * 100.0, 6)
        if unique_total
        else 0.0
    )
    return {
        "model_path": model_path,
        "model_kind": "llm" if language_model else "vlm",
        "architecture_modules": _ordered_architecture_modules(
            model,
            language_model=language_model,
        ),
        "parameters": parameters,
        "trainables": trainables,
        "tied_parameters": tied_parameters,
    }


def run_param_report(config: ExperimentConfig) -> None:
    os.environ.setdefault("WANDB_CONSOLE", "wrap")
    seed_everything(config.runtime.seed)
    logger = configure_logging(config.runtime.log_level)
    language_model = loads_as_language_model(
        config.model.path,
        text_only=config.data.text_only,
    )
    if language_model and not config.data.text_only:
        raise ValueError(
            "Language-model checkpoints require text-only SFT; set "
            "data.text_only: true in the training config or use a VLM "
            "checkpoint for image+text SFT."
        )
    logger.info(
        "Loading Unsloth model for parameter report from %s",
        config.model.path,
    )
    model, _processor = _load_unsloth_model(
        config,
        logger,
        language_model=language_model,
    )
    report = build_param_report(
        model,
        model_path=config.model.path,
        language_model=language_model,
    )
    logger.info(
        "Parameter report | model_kind=%s total=%s trainable=%s "
        "percent_trainable=%.6f",
        report["model_kind"],
        report["parameters"]["total"],
        report["trainables"]["total_trainable"],
        report["trainables"]["percent_trainable"],
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


def _load_unsloth_model(
    config: ExperimentConfig, logger: Any, *, language_model: bool = False
) -> tuple[Any, Any]:
    model_loader = FastLanguageModel if language_model else FastVisionModel

    model, processor = model_loader.from_pretrained(
        model_name=config.model.path,
        max_seq_length=config.model.max_seq_length,
        load_in_4bit=config.model.load_in_4bit,
        load_in_8bit=config.model.load_in_8bit,
        full_finetuning=config.model.full_finetuning,
    )
    tokenizer = getattr(processor, "tokenizer", processor)
    added_tokens = add_masking_tokens(tokenizer)
    if added_tokens:
        resize_embeddings = getattr(model, "resize_token_embeddings", None)
        if callable(resize_embeddings):
            resize_embeddings(len(tokenizer))
        logger.info(
            "Added %d masking tokens to the tokenizer and resized model embeddings accordingly.",
            added_tokens,
        )
    _disable_tied_word_embeddings_for_saved_modules(
        model,
        config.lora.modules_to_save,
        logger,
    )
    peft_kwargs = {
        "r": config.lora.r,
        "lora_alpha": config.lora.alpha,
        "lora_dropout": config.lora.dropout,
        "bias": config.lora.bias,
        "random_state": config.runtime.seed,
        "use_rslora": config.lora.use_rslora,
        "target_modules": (
            _language_lora_target_modules(config.lora.target_modules)
            if language_model
            else config.lora.target_modules
        ),
        "modules_to_save": config.lora.modules_to_save or None,
        "ensure_weight_tying": _saves_tied_embedding_endpoint(
            config.lora.modules_to_save,
        ),
    }
    if not language_model:
        peft_kwargs.update(
            {
                "finetune_vision_layers": config.lora.finetune_vision_layers,
                "finetune_language_layers": config.lora.finetune_language_layers,
                "finetune_attention_modules": config.lora.finetune_attention_modules,
                "finetune_mlp_modules": config.lora.finetune_mlp_modules,
            }
        )
    peft_kwargs = {
        key: value
        for key, value in peft_kwargs.items()
        if _supports_kwarg(model_loader.get_peft_model, key)
    }
    model = model_loader.get_peft_model(model, **peft_kwargs)
    model_loader.for_training(model)
    return model, processor


def _flatten_language_dataset(
    dataset: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    flattened = []
    for sample in dataset:
        sample_name = sample.get("sample_name", "unknown")
        messages = flatten_messages_for_language_model(sample["messages"])
        if not messages or messages[-1].get("role") != "assistant":
            raise ValueError(
                "Language-model SFT sample must end with an assistant message: "
                f"{sample_name}"
            )
        flattened.append(
            {
                **sample,
                "prompt": messages[:-1],
                "completion": [messages[-1]],
            }
        )
    return flattened


def _log_chat_template_debug(
    logger: Any, processor: Any, train_dataset: list[dict[str, Any]]
) -> None:
    if not train_dataset:
        logger.warning(
            "Skipping chat-template debug render because train dataset is empty."
        )
        return

    sample = train_dataset[0]
    sample_name = sample.get("sample_name", "unknown")
    prompt = sample.get("prompt")
    completion = sample.get("completion")
    messages = (
        [*prompt, *completion]
        if isinstance(prompt, list) and isinstance(completion, list)
        else sample.get("messages")
    )
    if not isinstance(messages, list):
        logger.warning(
            "Skipping chat-template debug render because sample %s has invalid messages.",
            sample_name,
        )
        return

    tokenizer = getattr(processor, "tokenizer", processor)
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    except (
        Exception
    ) as exc:  # pragma: no cover - defensive log for runtime compatibility
        logger.warning(
            "Failed to render chat template for sample %s: %s",
            sample_name,
            exc,
        )
        return

    logger.info(
        "Rendered chat-template debug sample (%s):\n%s", sample_name, rendered
    )


def _validation_record_limit(config: ExperimentConfig) -> int:
    return max(int(config.inference.validation_batches), 0) * max(
        _validation_batch_size(config),
        1,
    )


def _validation_batch_size(config: ExperimentConfig) -> int:
    batch_size = config.inference.validation_batch_size
    if batch_size is None:
        batch_size = config.inference.batch_size
    return max(int(batch_size), 1)


def _eval_summary_payload(summary: Any) -> dict[str, Any]:
    return {
        (
            f"eval/{key[:-5]}-full"
            if key.endswith("_full")
            else f"eval/{key}"
        ): value
        for key, value in asdict(summary).items()
    }


def _log_sft_eval_to_wandb(
    config: ExperimentConfig,
    payload: dict[str, Any],
) -> None:
    if not config.logging.wandb.enabled:
        return
    try:
        import wandb
    except (
        ImportError
    ):  # pragma: no cover - wandb is an optional runtime dependency
        return
    run = getattr(wandb, "run", None)
    if run is None:
        return
    run.log(payload)


def _build_sft_validation_callback(
    *,
    config: ExperimentConfig,
    logger: Any,
    model: Any,
    processor: Any,
    output_dir: Path,
    log_fn: Any,
    smoke: bool = False,
) -> Any:
    from transformers import TrainerCallback

    class SftValidationInferenceCallback(TrainerCallback):
        def __init__(self) -> None:
            self.records = load_sft_records(config, config.data.val_split)
            preflight_sft_images(config, self.records)

        def _run_validation_inference(
            self,
            *,
            output_name: str,
            state: Any | None = None,
            continue_on_error: bool = True,
            phase: str = "validation",
            log_immediately: bool = True,
            full_split: bool = False,
        ) -> dict[str, Any]:
            output_path = output_dir / "inference" / output_name
            backend = QwenUnslothInferenceBackend.from_loaded(
                model=model,
                processor=processor,
                config=config,
                adapter_path=None,
                manage_model_mode=True,
            )
            validation_batch_size = (
                config.inference.batch_size
                if full_split
                else _validation_batch_size(config)
            )
            if full_split:
                limit = _SMOKE_SAMPLE_LIMIT if smoke else None
            else:
                limit = _validation_record_limit(config)
            predictions = run_records_inference(
                config,
                self.records,
                split=config.data.val_split,
                output_path=output_path,
                backend=backend,
                limit=limit,
                batch_size=validation_batch_size,
                continue_on_error=continue_on_error,
                validation=not full_split,
            )
            samples = [
                evaluate_sample(
                    asdict(prediction),
                    fallback_sample_name=f"row-{index}",
                )
                for index, prediction in enumerate(predictions, start=1)
            ]
            summary = summarize_samples(samples)
            payload = _eval_summary_payload(summary)
            payload["eval/validation_phase"] = phase
            if state is not None:
                global_step = getattr(
                    state,
                    "global_step",
                    0,
                )
                payload["global_step"] = global_step
                payload["eval/validation_global_step"] = global_step
                epoch = getattr(state, "epoch", None)
                if epoch is not None:
                    payload["epoch"] = epoch
                    payload["train/epoch"] = epoch
                    payload["eval/validation_epoch"] = epoch
            if log_immediately:
                log_fn(payload)

            error_count = sum(
                1 for prediction in predictions if prediction.error
            )
            logger.info(
                "Logged SFT validation inference metrics | split=%s samples=%s "
                "errors=%s full_split=%s limit=%s path=%s",
                config.data.val_split,
                len(predictions),
                error_count,
                full_split,
                limit,
                output_path,
            )
            return payload

        def on_evaluate(
            self,
            args: Any,
            state: Any,
            control: Any,
            **kwargs: Any,
        ) -> None:
            if not config.inference.run_validation_metrics:
                return
            step = int(getattr(state, "global_step", 0))
            self._run_validation_inference(
                output_name=f"{config.data.val_split}_step_{step}_predictions.jsonl",
                state=state,
                phase="validation",
                continue_on_error=True,
            )

        def run_final_validation_inference(
            self,
            state: Any | None = None,
        ) -> dict[str, Any]:
            return self._run_validation_inference(
                output_name=f"{config.data.val_split}_final_predictions.jsonl",
                state=state,
                phase="final_validation",
                continue_on_error=True,
                full_split=True,
            )

    return SftValidationInferenceCallback()


def _empty_cuda_cache() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _build_cuda_cache_callback() -> Any:
    from transformers import TrainerCallback

    class CudaCacheCallback(TrainerCallback):
        def __init__(self) -> None:
            self._cleared_before_evaluate = False

        def on_evaluate(
            self,
            args: Any,
            state: Any,
            control: Any,
            **kwargs: Any,
        ) -> None:
            _empty_cuda_cache()
            self._cleared_before_evaluate = False

        def on_prediction_step(
            self,
            args: Any,
            state: Any,
            control: Any,
            **kwargs: Any,
        ) -> None:
            if self._cleared_before_evaluate:
                return
            _empty_cuda_cache()
            self._cleared_before_evaluate = True

    return CudaCacheCallback()


def run(config: ExperimentConfig, *, smoke: bool = False) -> None:
    if smoke:
        config.logging.wandb.run_name = _with_smoke_suffix(
            config.logging.wandb.run_name,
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

    logger.info("Loading datasets for %s", config.experiment_name)
    train_dataset = build_sft_dataset(config, config.data.train_split)
    eval_dataset = build_sft_dataset(config, config.data.val_split)
    if smoke:
        original_train_count = len(train_dataset)
        original_eval_count = len(eval_dataset)
        train_dataset = train_dataset[:_SMOKE_SAMPLE_LIMIT]
        eval_dataset = eval_dataset[:_SMOKE_SAMPLE_LIMIT]
        logger.info(
            "Smoke mode active | train=%s/%s val=%s/%s sample_limit=%s",
            len(train_dataset),
            original_train_count,
            len(eval_dataset),
            original_eval_count,
            _SMOKE_SAMPLE_LIMIT,
        )
    logger.info(
        "Prepared SFT datasets | train=%s val=%s text_only=%s train_source=%s",
        len(train_dataset),
        len(eval_dataset),
        config.data.text_only,
        config.data.train_source,
    )

    language_model = loads_as_language_model(
        config.model.path,
        text_only=config.data.text_only,
    )
    if language_model and not config.data.text_only:
        raise ValueError(
            "Language-model checkpoints require text-only SFT; set "
            "data.text_only: true in the training config or use a VLM "
            "checkpoint for image+text SFT."
        )
    if language_model:
        train_dataset = _flatten_language_dataset(train_dataset)
        eval_dataset = _flatten_language_dataset(eval_dataset)

    logger.info("Loading Unsloth model from %s", config.model.path)
    model, processor = _load_unsloth_model(
        config,
        logger,
        language_model=language_model,
    )
    _log_chat_template_debug(logger, processor, train_dataset)
    data_collator = (
        None
        if language_model
        else _build_unsloth_vision_collator(model, processor, config)
    )
    args = _build_sft_config(config, output_dir, language_model=language_model)
    trainer = _build_trainer(
        model=model,
        processor=processor,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        args=args,
    )
    validation_callback = _build_sft_validation_callback(
        config=config,
        logger=logger,
        model=model,
        processor=processor,
        output_dir=output_dir,
        log_fn=lambda payload: _log_sft_eval_to_wandb(config, payload),
        smoke=smoke,
    )
    trainer.add_callback(_build_cuda_cache_callback())
    trainer.add_callback(validation_callback)
    trainer.train()
    trainer.save_model(str(output_dir))
    logger.info("Saved best SFT adapter to %s", output_dir)
    _prune_resume_checkpoints(output_dir, logger)
    if not config.inference.run_final_validation:
        logger.info(
            "Skipping final full validation inference because it is disabled."
        )
        return
    final_validation_state = _best_checkpoint_logging_state(
        trainer.state, logger
    )
    validation_callback.run_final_validation_inference(
        state=final_validation_state
    )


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
        "--smoke",
        action="store_true",
        help=(
            "Run a 16-sample train/validation smoke test with suffixed "
            "outputs."
        ),
    )
    parser.add_argument(
        "--param-report",
        action="store_true",
        help=(
            "Print model parameter and high-level architecture statistics as "
            "JSON, then exit before training."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_experiment_config(args.config, args.shared_config)
    if args.param_report:
        run_param_report(config)
        return
    run(config, smoke=args.smoke)


if __name__ == "__main__":
    main()
