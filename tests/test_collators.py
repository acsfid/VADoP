import sys
import types

from src.config import load_experiment_config
from src.utils.collators import build_unsloth_vision_collator


def test_unsloth_vision_collator_uses_configured_image_size(monkeypatch):
    captured: dict[str, object] = {}

    class FakeUnslothVisionDataCollator:
        def __init__(
            self,
            model,
            processor,
            max_seq_length=None,
            resize="min",
            train_on_responses_only=False,
            instruction_part=None,
            response_part=None,
        ):
            captured.update(
                max_seq_length=max_seq_length,
                resize=resize,
                train_on_responses_only=train_on_responses_only,
                instruction_part=instruction_part,
                response_part=response_part,
            )

    fake_unsloth = types.ModuleType("unsloth")
    fake_trainer = types.ModuleType("unsloth.trainer")
    fake_trainer.UnslothVisionDataCollator = FakeUnslothVisionDataCollator
    monkeypatch.setitem(sys.modules, "unsloth", fake_unsloth)
    monkeypatch.setitem(sys.modules, "unsloth.trainer", fake_trainer)

    config = load_experiment_config("configs/1a.yaml", "configs/shared_v2.yaml")
    processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace())

    build_unsloth_vision_collator(object(), processor, config)

    assert captured["max_seq_length"] == config.model.max_seq_length
    assert captured["resize"] == 1024
    assert captured["train_on_responses_only"] is True
