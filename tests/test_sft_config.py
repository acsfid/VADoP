import ast
import os
import sys
import types
from pathlib import Path

import pytest

from src.config import load_experiment_config
from src.config.schema import DataConfig, InferenceConfig, TrainingConfig


def test_sft_unsloth_imports_unsloth_before_other_packages():
    module_path = Path("src/finetune/sft_unsloth.py")
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    import_nodes = [
        node for node in tree.body if isinstance(node, ast.Import | ast.ImportFrom)
    ]
    first_non_future_import = next(
        node
        for node in import_nodes
        if not (
            isinstance(node, ast.ImportFrom)
            and node.module == "__future__"
        )
    )

    assert isinstance(first_non_future_import, ast.ImportFrom)
    assert first_non_future_import.module == "unsloth"


def test_inference_config_skips_final_validation_by_default():
    config = InferenceConfig()

    assert config.run_final_validation is False
    assert config.run_validation_metrics is False


def test_training_config_limits_dataset_tokenization_workers_by_default():
    config = TrainingConfig()

    assert config.dataset_num_proc == 1


def test_data_config_preserves_sample_order_by_default():
    config = DataConfig()

    assert config.sample_order == "ordered"


def test_shared_config_defaults_apply_to_train_source():
    config = load_experiment_config("configs/1a.yaml", "configs/shared_v2.yaml")

    assert config.experiment_name == "1A"
    assert config.model.path == "Qwen/Qwen3-VL-2B-Instruct"
    assert config.model.image_size == 1024
    assert config.model.load_in_4bit is True
    assert config.model.load_in_8bit is False
    assert config.runtime.seed == 3407
    assert config.training.per_device_train_batch_size == 1
    assert config.training.gradient_accumulation_steps == 1
    assert config.training.bf16_full_eval is True
    assert config.training.eval_accumulation_steps == 1
    assert config.training.dataloader_pin_memory is True
    assert config.training.dataloader_persistent_workers is False
    assert config.training.dataloader_prefetch_factor is None
    assert config.training.include_tokens_per_second is False
    assert config.training.include_num_input_tokens_seen is False
    assert config.training.max_grad_norm == 1.0
    assert config.training.learning_rate == 5.0e-5
    assert config.training.lr_scheduler_type == "cosine"
    assert config.training.warmup_ratio == 0.03
    assert config.training.num_train_epochs == 4
    assert config.training.load_best_model_at_end is True
    assert config.training.metric_for_best_model == "eval_loss"
    assert config.training.greater_is_better is False
    assert config.lora.modules_to_save == ["embed_tokens", "lm_head"]
    assert config.logging.wandb.project == "hdr-vlm"
    assert config.data.train_source == "origin"
    assert config.data.sample_order == "ordered"
    assert config.data.text_only is False
    assert config.inference.test_split == "test"
    assert config.inference.run_final_validation is False
    assert config.inference.validation_batches == 2
    assert config.inference.validation_batch_size == 1
    assert config.inference.batch_size == 3
    assert config.inference.load_in_4bit is False
    assert config.inference.load_in_8bit is False
    assert config.inference.dtype == "bf16"
    assert config.model.max_seq_length == 32768
    assert config.inference.max_new_tokens == 768
    assert config.inference.validation_max_new_tokens == 768
    assert config.inference.num_return_sequences == 1
    assert config.inference.do_sample is False
    assert config.inference.temperature is None
    assert config.inference.top_p is None
    assert config.inference.top_k is None
    assert config.inference.repetition_penalty == 1.0
    assert config.inference.presence_penalty is None


def test_1c_config_uses_shuffle_sample_order():
    config = load_experiment_config("configs/1c.yaml", "configs/shared_v2.yaml")

    assert config.experiment_name == "1c"
    assert config.logging.wandb.run_name == "1c"
    assert config.data.train_source == "synthetic"
    assert config.data.sample_order == "shuffle"
    assert config.data.text_only is False


def test_1d_config_uses_3d_like_synthetic_aug2_shuffle_for_2b_model():
    config = load_experiment_config("configs/1d.yaml", "configs/shared_v2.yaml")

    assert config.experiment_name == "1d"
    assert config.logging.wandb.run_name == "1d"
    assert config.model.path == "checkpoints/Qwen3-VL-2B-Instruct"
    assert config.data.train_source == "synthetic_aug2"
    assert config.data.sample_order == "shuffle"
    assert config.data.text_only is False
    assert config.lora.finetune_vision_layers is True
    assert config.training.num_train_epochs == 2


def test_shared_configs_disable_validation_metrics_by_default():
    shared_v2_config = load_experiment_config(
        "configs/1d.yaml",
        "configs/shared_v2.yaml",
    )
    shared_v3_config = load_experiment_config(
        "configs/1d.yaml",
        "configs/shared_v3.yaml",
    )

    assert shared_v2_config.inference.run_validation_metrics is False
    assert shared_v3_config.inference.run_validation_metrics is False


def test_explicit_shared_config_replaces_default_shared_yaml(tmp_path):
    experiment_path = tmp_path / "experiment.yaml"
    default_shared_path = tmp_path / "shared.yaml"
    explicit_shared_path = tmp_path / "shared_v2.yaml"

    default_shared_path.write_text(
        """
experiment_name: default
runtime:
  seed: 111
model:
  path: default-model
training:
  num_train_epochs: 3
inference:
  batch_size: 4
""",
        encoding="utf-8",
    )
    explicit_shared_path.write_text(
        """
experiment_name: explicit
runtime:
  seed: 222
model:
  path: explicit-model
training:
  num_train_epochs: 5
inference:
  batch_size: 8
""",
        encoding="utf-8",
    )
    experiment_path.write_text(
        """
experiment_name: experiment
model:
  path: experiment-model
""",
        encoding="utf-8",
    )

    config = load_experiment_config(experiment_path, explicit_shared_path)

    assert config.experiment_name == "experiment"
    assert config.runtime.seed == 222
    assert config.model.path == "experiment-model"
    assert config.training.num_train_epochs == 5
    assert config.inference.batch_size == 8
    assert config.config_path == experiment_path


def test_shared_v3_throughput_defaults_apply_to_train_source():
    config = load_experiment_config("configs/3b.yaml", "configs/shared_v3.yaml")

    assert config.training.per_device_train_batch_size == 1
    assert config.training.per_device_eval_batch_size == 1
    assert config.training.gradient_accumulation_steps == 1
    assert config.training.bf16_full_eval is True
    assert config.training.eval_accumulation_steps == 1
    assert config.training.dataset_num_proc == 1
    assert config.training.dataloader_num_workers == 4
    assert config.training.dataloader_pin_memory is True
    assert config.training.dataloader_persistent_workers is False
    assert config.training.dataloader_prefetch_factor is None
    assert config.training.include_tokens_per_second is True
    assert config.training.include_num_input_tokens_seen is True
    assert config.training.eval_strategy == "steps"
    assert config.training.eval_steps == 0.0625
    assert config.training.weight_decay == 0.01
    assert config.training.save_strategy == "best"


def test_sft_config_drops_unsupported_optional_profiling_fields(
    monkeypatch,
    tmp_path,
):
    from src.finetune import sft_unsloth

    captured = {}

    class FakeSFTConfig:
        def __init__(
            self,
            *,
            output_dir,
            seed,
            run_name,
            report_to,
            dataloader_pin_memory,
            dataloader_persistent_workers,
            dataloader_prefetch_factor,
            **kwargs,
        ):
            captured.update(kwargs)
            captured["output_dir"] = output_dir
            captured["seed"] = seed
            captured["run_name"] = run_name
            captured["report_to"] = report_to
            captured["dataloader_pin_memory"] = dataloader_pin_memory
            captured["dataloader_persistent_workers"] = dataloader_persistent_workers
            captured["dataloader_prefetch_factor"] = dataloader_prefetch_factor

    monkeypatch.setitem(
        sys.modules,
        "trl",
        type("FakeTrl", (), {"SFTConfig": FakeSFTConfig}),
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_supports_sft_config_key",
        lambda _sft_config_type, key: key not in {
            "include_tokens_per_second",
            "include_num_input_tokens_seen",
        },
    )
    config = load_experiment_config("configs/3b.yaml", "configs/shared_v3.yaml")

    sft_unsloth._build_sft_config(config, tmp_path)

    assert "include_tokens_per_second" not in captured
    assert "include_num_input_tokens_seen" not in captured
    assert captured["eval_strategy"] == "steps"
    assert captured["eval_steps"] == 0.0625
    assert captured["bf16_full_eval"] is True
    assert captured["eval_accumulation_steps"] == 1
    assert captured["weight_decay"] == 0.01
    assert captured["warmup_ratio"] == 0.01
    assert captured["save_strategy"] == "best"
    assert captured["dataloader_pin_memory"] is True
    assert captured["dataloader_persistent_workers"] is False
    assert captured["dataloader_prefetch_factor"] is None


def test_sft_config_retries_when_wrapper_rejects_optional_field(
    monkeypatch,
    tmp_path,
):
    from src.finetune import sft_unsloth

    calls = []

    class FakeSFTConfig:
        def __init__(self, **kwargs):
            calls.append(dict(kwargs))
            if "include_tokens_per_second" in kwargs:
                raise TypeError(
                    "SFTConfig.__init__() got an unexpected keyword argument "
                    "'include_tokens_per_second'"
                )

    monkeypatch.setitem(
        sys.modules,
        "trl",
        type("FakeTrl", (), {"SFTConfig": FakeSFTConfig}),
    )
    monkeypatch.setattr(sft_unsloth, "_supports_sft_config_key", lambda *_args: True)
    config = load_experiment_config("configs/3b.yaml", "configs/shared_v3.yaml")

    sft_unsloth._build_sft_config(config, tmp_path)

    assert "include_tokens_per_second" in calls[0]
    assert "include_tokens_per_second" not in calls[1]
    assert calls[1]["include_num_input_tokens_seen"] is True
    assert calls[1]["dataset_num_proc"] == 1
    assert calls[1]["bf16_full_eval"] is True
    assert calls[1]["eval_accumulation_steps"] == 1


def test_sft_config_passes_dataset_num_proc_when_supported(
    monkeypatch,
    tmp_path,
):
    from src.finetune import sft_unsloth

    captured = {}

    class FakeSFTConfig:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "trl",
        type("FakeTrl", (), {"SFTConfig": FakeSFTConfig}),
    )
    monkeypatch.setattr(sft_unsloth, "_supports_sft_config_key", lambda *_args: True)
    config = load_experiment_config("configs/1a-llm.yaml", "configs/shared_v34.yaml")

    sft_unsloth._build_sft_config(config, tmp_path, language_model=True)

    assert captured["dataset_num_proc"] == 1


def test_sft_config_drops_dataset_num_proc_when_unsupported(
    monkeypatch,
    tmp_path,
):
    from src.finetune import sft_unsloth

    captured = {}

    class FakeSFTConfig:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "trl",
        type("FakeTrl", (), {"SFTConfig": FakeSFTConfig}),
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_supports_sft_config_key",
        lambda _sft_config_type, key: key != "dataset_num_proc",
    )
    config = load_experiment_config("configs/1a-llm.yaml", "configs/shared_v34.yaml")

    sft_unsloth._build_sft_config(config, tmp_path, language_model=True)

    assert "dataset_num_proc" not in captured


def test_sft_config_disables_worker_only_options_without_workers(
    monkeypatch,
    tmp_path,
):
    from src.finetune import sft_unsloth

    captured = {}

    class FakeSFTConfig:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "trl",
        type("FakeTrl", (), {"SFTConfig": FakeSFTConfig}),
    )
    config = load_experiment_config("configs/3b.yaml", "configs/shared_v3.yaml")
    config.training.dataloader_num_workers = 0

    sft_unsloth._build_sft_config(config, tmp_path)

    assert captured["dataloader_persistent_workers"] is False
    assert captured["dataloader_prefetch_factor"] is None


def test_sft_config_enables_language_model_dataset_preparation(
    monkeypatch,
    tmp_path,
):
    from src.finetune import sft_unsloth

    captured = {}

    class FakeSFTConfig:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "trl",
        type("FakeTrl", (), {"SFTConfig": FakeSFTConfig}),
    )
    monkeypatch.setattr(sft_unsloth, "_supports_sft_config_key", lambda *_args: True)
    config = load_experiment_config(
        "configs/1a-llm.yaml",
        "configs/shared_v31.yaml",
    )

    sft_unsloth._build_sft_config(config, tmp_path, language_model=True)

    assert captured["dataset_kwargs"]["skip_prepare_dataset"] is False
    assert captured["assistant_only_loss"] is True
    assert captured["completion_only_loss"] is True
    assert "dataset_text_field" not in captured
    assert captured["max_length"] == config.model.max_seq_length
    assert captured["max_seq_length"] == config.model.max_seq_length


def test_sft_config_skips_language_model_dataset_text_field_when_unsupported(
    monkeypatch,
    tmp_path,
):
    from src.finetune import sft_unsloth

    captured = {}

    class FakeSFTConfig:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "trl",
        type("FakeTrl", (), {"SFTConfig": FakeSFTConfig}),
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_supports_sft_config_key",
        lambda _sft_config_type, key: key != "dataset_text_field",
    )
    config = load_experiment_config(
        "configs/1a-llm.yaml",
        "configs/shared_v31.yaml",
    )

    sft_unsloth._build_sft_config(config, tmp_path, language_model=True)

    assert "dataset_text_field" not in captured
    assert captured["dataset_kwargs"]["skip_prepare_dataset"] is False
    assert captured["assistant_only_loss"] is True
    assert captured["completion_only_loss"] is True
    assert captured["max_length"] == config.model.max_seq_length
    assert captured["max_seq_length"] == config.model.max_seq_length


def test_build_trainer_converts_list_datasets_for_unsloth(monkeypatch):
    from src.finetune import sft_unsloth

    captured = {}

    class FakeSFTTrainer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "trl",
        type("FakeTrl", (), {"SFTTrainer": FakeSFTTrainer}),
    )

    trainer = sft_unsloth._build_trainer(
        model="model",
        processor="processor",
        train_dataset=[
            {
                "sample_name": "train-1",
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "input"}],
                    }
                ],
            }
        ],
        eval_dataset=[
            {
                "sample_name": "eval-1",
                "messages": [
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "target"}],
                    }
                ],
            }
        ],
        data_collator="collator",
        args="args",
    )

    assert isinstance(trainer, FakeSFTTrainer)
    assert callable(captured["train_dataset"].map)
    assert callable(captured["eval_dataset"].map)
    assert captured["train_dataset"][0]["sample_name"] == "train-1"
    assert captured["eval_dataset"][0]["sample_name"] == "eval-1"


def test_build_trainer_scopes_unsloth_ignored_tokenizer_names(monkeypatch):
    from src.finetune import sft_unsloth

    env_values = []
    calls = []

    class FakeSFTTrainer:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            env_values.append(os.environ["UNSLOTH_IGNORED_TOKENIZER_NAMES"])
            if "processing_class" in kwargs:
                raise TypeError("unexpected keyword argument 'processing_class'")

    monkeypatch.setenv("UNSLOTH_IGNORED_TOKENIZER_NAMES", "already-ignored")
    monkeypatch.setitem(
        sys.modules,
        "trl",
        type("FakeTrl", (), {"SFTTrainer": FakeSFTTrainer}),
    )
    model = types.SimpleNamespace(
        config=types.SimpleNamespace(_name_or_path="Qwen/Qwen2.5-VL-7B-Instruct")
    )

    trainer = sft_unsloth._build_trainer(
        model=model,
        processor="processor",
        train_dataset=[{"sample_name": "train-1", "messages": []}],
        eval_dataset=[{"sample_name": "eval-1", "messages": []}],
        data_collator="collator",
        args="args",
    )

    assert isinstance(trainer, FakeSFTTrainer)
    assert env_values == [
        "already-ignored\nQwen/Qwen2.5-VL-7B-Instruct",
        "already-ignored\nQwen/Qwen2.5-VL-7B-Instruct",
    ]
    assert "processing_class" in calls[0]
    assert "tokenizer" in calls[1]
    assert os.environ["UNSLOTH_IGNORED_TOKENIZER_NAMES"] == "already-ignored"


def test_build_trainer_converts_empty_train_dataset(monkeypatch):
    from src.finetune import sft_unsloth

    captured = {}

    class FakeSFTTrainer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "trl",
        type("FakeTrl", (), {"SFTTrainer": FakeSFTTrainer}),
    )

    sft_unsloth._build_trainer(
        model="model",
        processor="processor",
        train_dataset=[],
        eval_dataset=[{"sample_name": "eval-1", "messages": []}],
        data_collator=None,
        args="args",
    )

    assert callable(captured["train_dataset"].map)
    assert len(captured["train_dataset"]) == 0
    assert callable(captured["eval_dataset"].map)


def test_default_shared_config_still_uses_shared_yaml_next_to_experiment(tmp_path):
    experiment_path = tmp_path / "experiment.yaml"
    default_shared_path = tmp_path / "shared.yaml"

    default_shared_path.write_text(
        """
experiment_name: default
runtime:
  seed: 123
""",
        encoding="utf-8",
    )
    experiment_path.write_text(
        """
experiment_name: experiment
""",
        encoding="utf-8",
    )

    config = load_experiment_config(experiment_path)

    assert config.experiment_name == "experiment"
    assert config.runtime.seed == 123


def test_missing_explicit_shared_config_raises_requested_path(tmp_path):
    experiment_path = tmp_path / "experiment.yaml"
    missing_shared_path = tmp_path / "shared_missing.yaml"
    experiment_path.write_text("experiment_name: experiment\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match=str(missing_shared_path)):
        load_experiment_config(experiment_path, missing_shared_path)


def test_shared_config_directory_raises_clear_error(tmp_path):
    experiment_path = tmp_path / "experiment.yaml"
    shared_dir = tmp_path / "shared_dir"
    shared_dir.mkdir()
    experiment_path.write_text("experiment_name: experiment\n", encoding="utf-8")

    with pytest.raises(IsADirectoryError, match="Expected YAML file"):
        load_experiment_config(experiment_path, shared_dir)


def test_sft_main_passes_shared_config_to_loader(monkeypatch):
    from src.finetune import sft_unsloth

    calls = []

    def fake_load_experiment_config(config_path, shared_config_path=None):
        calls.append((config_path, shared_config_path))
        return "config"

    monkeypatch.setattr(
        sft_unsloth,
        "load_experiment_config",
        fake_load_experiment_config,
    )
    monkeypatch.setattr(
        sft_unsloth,
        "run",
        lambda config, *, smoke=False: calls.append(("run", config, smoke)),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "sft_unsloth",
            "--config",
            "configs/2d.yaml",
            "--shared-config",
            "configs/shared_v2.yaml",
            "--smoke",
        ],
    )

    sft_unsloth.main()

    assert calls == [
        ("configs/2d.yaml", "configs/shared_v2.yaml"),
        ("run", "config", True),
    ]


def test_sft_main_param_report_skips_training(monkeypatch):
    from src.finetune import sft_unsloth

    calls = []
    sys.modules.pop("src.utils.collators", None)

    def fake_load_experiment_config(config_path, shared_config_path=None):
        calls.append((config_path, shared_config_path))
        return "config"

    monkeypatch.setattr(
        sft_unsloth,
        "load_experiment_config",
        fake_load_experiment_config,
    )
    monkeypatch.setattr(
        sft_unsloth,
        "run_param_report",
        lambda config: calls.append(("param_report", config)),
    )
    monkeypatch.setattr(
        sft_unsloth,
        "run",
        lambda *_args, **_kwargs: calls.append(("run",)),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "sft_unsloth",
            "--config",
            "configs/2d.yaml",
            "--shared-config",
            "configs/shared_v2.yaml",
            "--smoke",
            "--param-report",
        ],
    )

    sft_unsloth.main()

    assert calls == [
        ("configs/2d.yaml", "configs/shared_v2.yaml"),
        ("param_report", "config"),
    ]
    assert "src.utils.collators" not in sys.modules


def test_smoke_suffix_is_not_duplicated():
    from src.finetune.sft_unsloth import _with_smoke_suffix

    assert _with_smoke_suffix("2d", experiment_name="fallback") == "2d-smoke"
    assert _with_smoke_suffix("2d-smoke", experiment_name="fallback") == "2d-smoke"
    assert _with_smoke_suffix(None, experiment_name="fallback") == "fallback-smoke"
