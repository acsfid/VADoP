import json
import sys
import types

import pytest

from src.config import load_experiment_config
from src.finetune import val_loss


class _FakeTokenizer:
    def __init__(self, length=128):
        self.length = length

    def __len__(self):
        return self.length


class _FakeProcessor:
    def __init__(self):
        self.tokenizer = _FakeTokenizer()


class _FakeModel:
    def __init__(self):
        self.resize_token_embeddings_calls = []

    def resize_token_embeddings(self, length):
        self.resize_token_embeddings_calls.append(length)


class _FakeFastVisionModel:
    from_pretrained_calls = []
    get_peft_model_calls = []
    for_training_calls = []

    @classmethod
    def from_pretrained(cls, **kwargs):
        cls.from_pretrained_calls.append(kwargs)
        return _FakeModel(), _FakeProcessor()

    @classmethod
    def get_peft_model(cls, model, **kwargs):
        cls.get_peft_model_calls.append(kwargs)
        return model

    @classmethod
    def for_training(cls, model):
        cls.for_training_calls.append(model)


class _FakeFastLanguageModel:
    from_pretrained_calls = []
    get_peft_model_calls = []
    for_training_calls = []

    @classmethod
    def from_pretrained(cls, **kwargs):
        cls.from_pretrained_calls.append(kwargs)
        return _FakeModel(), _FakeProcessor()

    @classmethod
    def get_peft_model(cls, model, **kwargs):
        cls.get_peft_model_calls.append(kwargs)
        return model

    @classmethod
    def for_training(cls, model):
        cls.for_training_calls.append(model)


class _FakeSFTConfig:
    calls = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        _FakeSFTConfig.calls.append(kwargs)


class _FakeSFTTrainer:
    calls = []
    evaluate_calls = 0

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        _FakeSFTTrainer.calls.append(kwargs)

    def evaluate(self):
        _FakeSFTTrainer.evaluate_calls += 1
        return {"eval_loss": 0.125}


class _FakeWandbRun:
    def __init__(self):
        self.logged = []
        self.finished = False

    def define_metric(self, *args, **kwargs):
        pass

    def log(self, payload, **kwargs):
        self.logged.append((payload, kwargs))

    def finish(self):
        self.finished = True


def _reset_fakes():
    _FakeFastVisionModel.from_pretrained_calls = []
    _FakeFastVisionModel.get_peft_model_calls = []
    _FakeFastVisionModel.for_training_calls = []
    _FakeFastLanguageModel.from_pretrained_calls = []
    _FakeFastLanguageModel.get_peft_model_calls = []
    _FakeFastLanguageModel.for_training_calls = []
    _FakeSFTConfig.calls = []
    _FakeSFTTrainer.calls = []
    _FakeSFTTrainer.evaluate_calls = 0


def _install_fake_runtime(monkeypatch):
    _reset_fakes()
    fake_unsloth = types.ModuleType("unsloth")
    fake_unsloth.FastVisionModel = _FakeFastVisionModel
    fake_unsloth.FastLanguageModel = _FakeFastLanguageModel
    monkeypatch.setitem(sys.modules, "unsloth", fake_unsloth)

    fake_trl = types.ModuleType("trl")
    fake_trl.SFTConfig = _FakeSFTConfig
    fake_trl.SFTTrainer = _FakeSFTTrainer
    monkeypatch.setitem(sys.modules, "trl", fake_trl)


def _write_qwen2_checkpoint(path):
    path.mkdir()
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "architectures": ["Qwen2ForCausalLM"],
            }
        ),
        encoding="utf-8",
    )


def _write_qwen3_checkpoint(path):
    path.mkdir()
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
            }
        ),
        encoding="utf-8",
    )


def test_load_val_loss_config_defaults_stage_3_configs_to_shared_v3():
    config = val_loss.load_val_loss_config("configs/3a-llm.yaml")

    assert config.config_path.name == "3a-llm.yaml"
    assert config.runtime.output_dir == ".outputs/sft"
    assert config.model.max_seq_length == 32768
    assert config.model.path == "checkpoints/Qwen3-8B-Instruct"


def test_load_full_checkpoint_uses_vision_loader_without_peft(monkeypatch):
    _install_fake_runtime(monkeypatch)
    monkeypatch.setattr(val_loss, "add_masking_tokens", lambda _tokenizer: 0)
    config = load_experiment_config("configs/1a.yaml", "configs/shared_v2.yaml")
    logger = types.SimpleNamespace(info=lambda *args: None)

    val_loss.load_full_checkpoint(config, language_model=False, logger=logger)

    assert _FakeFastVisionModel.from_pretrained_calls[0]["model_name"] == config.model.path
    assert _FakeFastLanguageModel.from_pretrained_calls == []
    assert _FakeFastVisionModel.get_peft_model_calls == []


def test_load_full_checkpoint_uses_language_loader_without_peft(monkeypatch, tmp_path):
    _install_fake_runtime(monkeypatch)
    monkeypatch.setattr(val_loss, "add_masking_tokens", lambda _tokenizer: 0)
    checkpoint = tmp_path / "AutoHDR-Qwen2-1.5B"
    _write_qwen2_checkpoint(checkpoint)
    config = load_experiment_config("configs/1d.yaml", "configs/shared_v2.yaml")
    config.model.path = str(checkpoint)
    logger = types.SimpleNamespace(info=lambda *args: None)

    val_loss.load_full_checkpoint(config, language_model=True, logger=logger)

    assert _FakeFastLanguageModel.from_pretrained_calls[0]["model_name"] == str(checkpoint)
    assert _FakeFastVisionModel.from_pretrained_calls == []
    assert _FakeFastLanguageModel.get_peft_model_calls == []


def test_loads_as_language_model_uses_local_checkpoint_config(tmp_path):
    checkpoint = tmp_path / "AutoHDR-Qwen2-1.5B"
    _write_qwen2_checkpoint(checkpoint)

    assert val_loss.loads_as_language_model(checkpoint, text_only=False) is True


def test_loads_as_language_model_accepts_local_qwen3_checkpoint(tmp_path):
    checkpoint = tmp_path / "Qwen3-8B-Instruct"
    _write_qwen3_checkpoint(checkpoint)

    assert val_loss.loads_as_language_model(checkpoint, text_only=False) is True


def test_run_uses_config_checkpoint_evaluates_and_logs_wandb(monkeypatch, tmp_path):
    _install_fake_runtime(monkeypatch)
    checkpoint = tmp_path / "AutoHDR-Qwen2-1.5B"
    _write_qwen2_checkpoint(checkpoint)
    config = load_experiment_config("configs/1d.yaml", "configs/shared_v2.yaml")
    config.model.path = str(checkpoint)
    config.data.text_only = True
    config.runtime.output_dir = str(tmp_path / "outputs")

    fake_wandb_run = _FakeWandbRun()

    def fake_wandb_init(**kwargs):
        fake_wandb_run.init_kwargs = kwargs
        return fake_wandb_run

    fake_wandb = types.ModuleType("wandb")
    fake_wandb.init = fake_wandb_init
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.setattr(val_loss, "add_masking_tokens", lambda _tokenizer: 0)
    monkeypatch.setattr(
        val_loss,
        "build_sft_dataset",
        lambda config, split: [{"messages": [], "sample_name": f"{split}-0"}],
    )

    payload = val_loss.run(config)

    assert config.model.path == str(checkpoint)
    assert config.data.text_only is True
    assert _FakeSFTTrainer.evaluate_calls == 1
    assert payload["val/loss"] == 0.125
    assert payload["val/sample_count"] == 1
    assert payload["val/text_only"] is True
    assert payload["val/checkpoint"] == str(checkpoint)
    assert fake_wandb_run.init_kwargs["project"] == "hdr-vlm"
    assert fake_wandb_run.init_kwargs["name"].endswith("-val-loss")
    assert fake_wandb_run.init_kwargs["job_type"] == "val-loss"
    assert fake_wandb_run.logged[0][0]["val/loss"] == 0.125
    assert fake_wandb_run.finished is True
