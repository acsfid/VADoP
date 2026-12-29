import sys
import types

import pytest
import torch

from src.config import load_experiment_config


class _FakeTokenizer:
    def __init__(self, length=151969):
        self.length = length

    def __len__(self):
        return self.length


class _FakeProcessor:
    def __init__(self):
        self.tokenizer = _FakeTokenizer()


class _FakeModel:
    def __init__(self):
        self.config = types.SimpleNamespace(tie_word_embeddings=True)
        self.resize_token_embeddings_calls = []

    def resize_token_embeddings(self, length):
        self.resize_token_embeddings_calls.append(length)


class _FakeFastVisionModel:
    from_pretrained_calls = []
    get_peft_model_calls = []
    for_inference_calls = []
    model = None
    processor = None

    @classmethod
    def from_pretrained(cls, **kwargs):
        cls.from_pretrained_calls.append(kwargs)
        cls.model = _FakeModel()
        cls.processor = _FakeProcessor()
        return cls.model, cls.processor

    @classmethod
    def get_peft_model(cls, model, **kwargs):
        cls.get_peft_model_calls.append(kwargs)
        return model

    @staticmethod
    def for_training(_model):
        return None

    @staticmethod
    def for_inference(model):
        _FakeFastVisionModel.for_inference_calls.append(model)
        return None


class _FakeFastLanguageModel:
    from_pretrained_calls = []
    get_peft_model_calls = []
    for_training_calls = []
    for_inference_calls = []
    model = None
    processor = None

    @classmethod
    def from_pretrained(cls, **kwargs):
        cls.from_pretrained_calls.append(kwargs)
        cls.model = _FakeModel()
        cls.processor = _FakeProcessor()
        return cls.model, cls.processor

    @classmethod
    def get_peft_model(cls, model, **kwargs):
        cls.get_peft_model_calls.append(kwargs)
        return model

    @classmethod
    def for_training(cls, model):
        cls.for_training_calls.append(model)
        return None

    @classmethod
    def for_inference(cls, model):
        cls.for_inference_calls.append(model)
        return None


class _FakePeftModel:
    from_pretrained_calls = []
    tie_word_embeddings_at_load = []
    loaded_model = object()

    @classmethod
    def from_pretrained(cls, model, adapter_path):
        cls.from_pretrained_calls.append((model, adapter_path))
        cls.tie_word_embeddings_at_load.append(model.config.tie_word_embeddings)
        return cls.loaded_model


class _FakeBatchTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def __init__(self):
        self.padding_side = "right"

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize,
        add_generation_prompt,
    ):
        assert tokenize is False
        assert add_generation_prompt is True
        return messages[-1]["content"][0]["text"]

    def decode(
        self,
        tokens,
        *,
        skip_special_tokens,
        clean_up_tokenization_spaces,
    ):
        assert skip_special_tokens is False
        assert clean_up_tokenization_spaces is False
        return " ".join(str(int(token)) for token in tokens)


class _FakeBatchProcessor:
    def __init__(self):
        self.tokenizer = _FakeBatchTokenizer()
        self.calls = []
        self.padding_sides = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        self.padding_sides.append(self.tokenizer.padding_side)
        rows = [
            [index + 1 for index, _character in enumerate(text)]
            for text in kwargs["text"]
        ]
        width = max(len(row) for row in rows)
        if self.tokenizer.padding_side == "left":
            padded = [[0] * (width - len(row)) + row for row in rows]
        else:
            padded = [row + [0] * (width - len(row)) for row in rows]
        return {"input_ids": torch.tensor(padded)}


class _FakeBatchModel:
    def generate(self, **kwargs):
        input_ids = kwargs["input_ids"]
        num_return_sequences = kwargs["num_return_sequences"]
        rows = []
        for sample_index, row in enumerate(input_ids):
            for sequence_index in range(num_return_sequences):
                continuation = torch.tensor(
                    [100 + sample_index, 200 + sequence_index]
                )
                rows.append(torch.cat([row, continuation]))
        return torch.stack(rows)


class _ParamBlock(torch.nn.Module):
    def __init__(self, param_count, *, trainable=False, lora_count=0):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.zeros(param_count),
            requires_grad=trainable,
        )
        if lora_count:
            self.lora_A = torch.nn.Parameter(
                torch.zeros(lora_count),
                requires_grad=True,
            )


class _FakeNestedVlm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base_model = torch.nn.Module()
        self.base_model.model = torch.nn.Module()
        self.base_model.model.model = torch.nn.Module()
        core = self.base_model.model.model
        core.visual = torch.nn.Module()
        core.visual.patch_embed = _ParamBlock(10, lora_count=2)
        core.visual.pos_embed = _ParamBlock(1)
        core.visual.rotary_pos_emb = torch.nn.Module()
        core.visual.blocks = torch.nn.ModuleList([_ParamBlock(1)])
        core.visual.merger = _ParamBlock(20, lora_count=3)
        core.visual.deepstack_merger_list = torch.nn.ModuleList(
            [_ParamBlock(30, lora_count=4)]
        )
        core.language_model = torch.nn.Module()
        core.language_model.embed_tokens = _ParamBlock(50, trainable=True)
        core.language_model.layers = torch.nn.ModuleList(
            [_ParamBlock(60, lora_count=5)]
        )
        core.language_model.norm = _ParamBlock(6)
        self.lm_head = _ParamBlock(70, trainable=True)
        self.extra = _ParamBlock(7, trainable=True)


class _FakeNestedLlm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base_model = torch.nn.Module()
        self.base_model.model = torch.nn.Module()
        self.base_model.model.model = torch.nn.Module()
        core = self.base_model.model.model
        core.embed_tokens = _ParamBlock(40, trainable=True)
        core.layers = torch.nn.ModuleList([_ParamBlock(80, lora_count=8)])
        core.norm = _ParamBlock(9)
        self.lm_head = _ParamBlock(90, trainable=True)


class _FakeTiedEndpointVlm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base_model = torch.nn.Module()
        self.base_model.model = torch.nn.Module()
        self.base_model.model.model = torch.nn.Module()
        core = self.base_model.model.model
        core.language_model = torch.nn.Module()
        core.language_model.embed_tokens = torch.nn.Module()
        shared_weight = torch.nn.Parameter(torch.zeros(50), requires_grad=True)
        core.language_model.embed_tokens.weight = shared_weight
        self.lm_head = torch.nn.Module()
        self.lm_head.weight = shared_weight
        self.extra = _ParamBlock(10)


class Params4bit:
    requires_grad = False

    def __init__(self, count, *, storage_bytes=1):
        self.count = count
        self.storage_bytes = storage_bytes

    def numel(self):
        return self.count

    def element_size(self):
        return self.storage_bytes


class _FakeQuantizedParamReportModel:
    def named_parameters(self, **_kwargs):
        return [
            ("base_model.model.model.language_model.layers.0.q_proj.weight", Params4bit(10)),
            (
                "base_model.model.model.language_model.layers.0.lora_A.weight",
                torch.nn.Parameter(torch.zeros(3), requires_grad=True),
            ),
        ]

    def named_modules(self):
        return []


def _install_fake_unsloth(monkeypatch):
    _FakeFastVisionModel.from_pretrained_calls = []
    _FakeFastVisionModel.get_peft_model_calls = []
    _FakeFastVisionModel.for_inference_calls = []
    _FakeFastVisionModel.model = None
    _FakeFastVisionModel.processor = None
    _FakeFastLanguageModel.from_pretrained_calls = []
    _FakeFastLanguageModel.get_peft_model_calls = []
    _FakeFastLanguageModel.for_training_calls = []
    _FakeFastLanguageModel.for_inference_calls = []
    _FakeFastLanguageModel.model = None
    _FakeFastLanguageModel.processor = None
    fake_unsloth = types.ModuleType("unsloth")
    fake_unsloth.FastVisionModel = _FakeFastVisionModel
    fake_unsloth.FastLanguageModel = _FakeFastLanguageModel
    monkeypatch.setitem(sys.modules, "unsloth", fake_unsloth)
    sft_unsloth = sys.modules.get("src.finetune.sft_unsloth")
    if sft_unsloth is not None:
        monkeypatch.setattr(
            sft_unsloth,
            "FastVisionModel",
            _FakeFastVisionModel,
        )
        monkeypatch.setattr(
            sft_unsloth,
            "FastLanguageModel",
            _FakeFastLanguageModel,
        )
    qwen_unsloth = sys.modules.get("src.inference.qwen_unsloth")
    if qwen_unsloth is not None:
        monkeypatch.setattr(
            qwen_unsloth,
            "FastVisionModel",
            _FakeFastVisionModel,
        )
        monkeypatch.setattr(
            qwen_unsloth,
            "FastLanguageModel",
            _FakeFastLanguageModel,
        )


def _install_fake_peft(monkeypatch):
    _FakePeftModel.from_pretrained_calls = []
    _FakePeftModel.tie_word_embeddings_at_load = []
    _FakePeftModel.loaded_model = object()
    fake_peft = types.ModuleType("peft")
    fake_peft.PeftModel = _FakePeftModel
    monkeypatch.setitem(sys.modules, "peft", fake_peft)


def test_sft_model_loader_passes_quantization_config(monkeypatch):
    _install_fake_unsloth(monkeypatch)
    from src.finetune import sft_unsloth

    monkeypatch.setattr(sft_unsloth, "add_masking_tokens", lambda _tokenizer: 0)
    config = load_experiment_config("configs/1a.yaml", "configs/shared_v2.yaml")

    sft_unsloth._load_unsloth_model(config, logger=object())

    assert _FakeFastVisionModel.from_pretrained_calls[0]["load_in_4bit"] is True
    assert _FakeFastVisionModel.from_pretrained_calls[0]["load_in_8bit"] is False
    assert _FakeFastVisionModel.model.config.tie_word_embeddings is False
    assert _FakeFastVisionModel.get_peft_model_calls[0]["modules_to_save"] == [
        "embed_tokens",
        "lm_head",
    ]
    assert (
        _FakeFastVisionModel.get_peft_model_calls[0]["target_modules"]
        == "all-linear"
    )
    assert _FakeFastVisionModel.get_peft_model_calls[0]["ensure_weight_tying"] is True


def test_sft_model_loader_uses_language_loader_for_llm_config(monkeypatch):
    _install_fake_unsloth(monkeypatch)
    from src.finetune import sft_unsloth

    monkeypatch.setattr(sft_unsloth, "add_masking_tokens", lambda _tokenizer: 0)
    config = load_experiment_config(
        "configs/1a-llm.yaml",
        "configs/shared_v31.yaml",
    )

    sft_unsloth._load_unsloth_model(
        config,
        logger=object(),
        language_model=True,
    )

    assert _FakeFastLanguageModel.from_pretrained_calls[0]["model_name"] == "Qwen/Qwen3-1.7B"
    assert _FakeFastVisionModel.from_pretrained_calls == []
    assert _FakeFastLanguageModel.get_peft_model_calls[0]["modules_to_save"] == [
        "embed_tokens",
        "lm_head",
    ]
    assert _FakeFastLanguageModel.get_peft_model_calls[0]["target_modules"] == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    assert (
        "finetune_vision_layers"
        not in _FakeFastLanguageModel.get_peft_model_calls[0]
    )
    assert _FakeFastLanguageModel.for_training_calls == [_FakeFastLanguageModel.model]


def test_param_report_counts_vlm_parameters_and_ordered_architecture():
    from src.finetune import sft_unsloth

    report = sft_unsloth.build_param_report(
        _FakeNestedVlm(),
        model_path="Qwen/Qwen3-VL-2B-Instruct",
        language_model=False,
    )

    assert report["model_kind"] == "vlm"
    assert report["architecture_modules"] == [
        "model.visual.patch_embed",
        "model.visual.pos_embed",
        "model.visual.rotary_pos_emb",
        "model.visual.blocks",
        "model.visual.merger",
        "model.visual.deepstack_merger_list",
        "model.language_model.embed_tokens",
        "model.language_model.layers",
        "model.language_model.norm",
        "lm_head",
    ]
    assert report["parameters"] == {
        "total": 269,
        "unique_total": 269,
        "language": 71,
        "embed_tokens": 50,
        "lm_head": 70,
        "other": 7,
        "vision": 14,
        "merger": 23,
        "deepstack_merger": 34,
    }
    assert report["trainables"] == {
        "total_trainable": 141,
        "percent_trainable": pytest.approx(52.416357),
        "percent_trainable_unique": pytest.approx(52.416357),
        "lora_language": 5,
        "total_lora": 14,
        "embed_tokens": 50,
        "lm_head": 70,
        "other_trainable": 7,
        "lora_vision": 2,
        "lora_merger": 3,
        "lora_deepstack_merger": 4,
    }
    assert report["tied_parameters"] == {
        "duplicate_endpoint_total": 0,
        "duplicate_trainable_endpoint_total": 0,
        "duplicate_endpoint_names": [],
    }


def test_param_report_counts_tied_named_endpoints_and_unique_parameters():
    from src.finetune import sft_unsloth

    report = sft_unsloth.build_param_report(
        _FakeTiedEndpointVlm(),
        model_path="Qwen/Qwen3-VL-2B-Instruct",
        language_model=False,
    )

    assert report["parameters"] == {
        "total": 110,
        "unique_total": 60,
        "language": 0,
        "embed_tokens": 50,
        "lm_head": 50,
        "other": 10,
        "vision": 0,
        "merger": 0,
        "deepstack_merger": 0,
    }
    assert report["trainables"] == {
        "total_trainable": 100,
        "percent_trainable": pytest.approx(90.909091),
        "percent_trainable_unique": pytest.approx(83.333333),
        "lora_language": 0,
        "total_lora": 0,
        "embed_tokens": 50,
        "lm_head": 50,
        "other_trainable": 0,
        "lora_vision": 0,
        "lora_merger": 0,
        "lora_deepstack_merger": 0,
    }
    assert report["tied_parameters"] == {
        "duplicate_endpoint_total": 50,
        "duplicate_trainable_endpoint_total": 50,
        "duplicate_endpoint_names": ["lm_head.weight"],
    }


def test_param_report_uses_peft_4bit_parameter_counting():
    from src.finetune import sft_unsloth

    report = sft_unsloth.build_param_report(
        _FakeQuantizedParamReportModel(),
        model_path="Qwen/Qwen3-VL-2B-Instruct",
        language_model=False,
    )

    assert report["parameters"]["total"] == 23
    assert report["parameters"]["unique_total"] == 23
    assert report["parameters"]["language"] == 23
    assert report["trainables"]["total_trainable"] == 3
    assert report["trainables"]["percent_trainable"] == pytest.approx(13.043478)
    assert report["trainables"]["percent_trainable_unique"] == pytest.approx(
        13.043478
    )
    assert report["trainables"]["total_lora"] == 3


def test_param_report_skips_visual_sections_for_llm():
    from src.finetune import sft_unsloth

    report = sft_unsloth.build_param_report(
        _FakeNestedLlm(),
        model_path="Qwen/Qwen3-1.7B",
        language_model=True,
    )

    assert report["model_kind"] == "llm"
    assert report["architecture_modules"] == [
        "model.embed_tokens",
        "model.layers",
        "model.norm",
        "lm_head",
    ]
    assert report["parameters"] == {
        "total": 227,
        "unique_total": 227,
        "language": 97,
        "embed_tokens": 40,
        "lm_head": 90,
        "other": 0,
        "vision": None,
        "merger": None,
        "deepstack_merger": None,
    }
    assert report["trainables"] == {
        "total_trainable": 138,
        "percent_trainable": pytest.approx(60.792952),
        "percent_trainable_unique": pytest.approx(60.792952),
        "lora_language": 8,
        "total_lora": 8,
        "embed_tokens": 40,
        "lm_head": 90,
        "other_trainable": 0,
        "lora_vision": None,
        "lora_merger": None,
        "lora_deepstack_merger": None,
    }
    assert report["tied_parameters"] == {
        "duplicate_endpoint_total": 0,
        "duplicate_trainable_endpoint_total": 0,
        "duplicate_endpoint_names": [],
    }


def test_inference_model_loader_uses_language_loader_for_qwen3_llm_config(
    monkeypatch,
):
    _install_fake_unsloth(monkeypatch)
    from src.inference import qwen_unsloth

    monkeypatch.setattr(qwen_unsloth, "add_masking_tokens", lambda _tokenizer: 0)
    config = load_experiment_config(
        "configs/3a-llm.yaml",
        "configs/shared_v313.yaml",
    )

    backend = qwen_unsloth.QwenUnslothInferenceBackend.from_pretrained(config)

    assert (
        _FakeFastLanguageModel.from_pretrained_calls[0]["model_name"]
        == "Qwen/Qwen3-8B"
    )
    assert _FakeFastVisionModel.from_pretrained_calls == []
    assert _FakeFastLanguageModel.for_inference_calls == [
        _FakeFastLanguageModel.model
    ]
    assert backend.language_model is True


def test_inference_adapter_loader_resizes_base_before_loading_peft(monkeypatch):
    _install_fake_unsloth(monkeypatch)
    _install_fake_peft(monkeypatch)
    from src.inference import qwen_unsloth

    monkeypatch.setattr(qwen_unsloth, "add_masking_tokens", lambda _tokenizer: 33)
    config = load_experiment_config("configs/1a.yaml", "configs/shared_v2.yaml")

    backend = qwen_unsloth.QwenUnslothInferenceBackend.from_pretrained(
        config,
        adapter_path=".outputs/sft/1a",
    )

    assert _FakeFastVisionModel.from_pretrained_calls[0]["model_name"] == config.model.path
    assert _FakeFastVisionModel.model.resize_token_embeddings_calls == [151969]
    assert _FakePeftModel.from_pretrained_calls == [
        (_FakeFastVisionModel.model, ".outputs/sft/1a")
    ]
    assert _FakePeftModel.tie_word_embeddings_at_load == [False]
    assert _FakeFastVisionModel.for_inference_calls == [_FakePeftModel.loaded_model]
    assert backend.model is _FakePeftModel.loaded_model


def test_inference_model_loader_passes_quantization_config(monkeypatch):
    _install_fake_unsloth(monkeypatch)
    from src.inference import qwen_unsloth

    monkeypatch.setattr(qwen_unsloth, "add_masking_tokens", lambda _tokenizer: 0)
    config = load_experiment_config("configs/1a.yaml", "configs/shared_v2.yaml")

    qwen_unsloth.QwenUnslothInferenceBackend.from_pretrained(config)

    assert _FakeFastVisionModel.from_pretrained_calls[0]["load_in_4bit"] is False
    assert _FakeFastVisionModel.from_pretrained_calls[0]["load_in_8bit"] is False
    assert _FakeFastVisionModel.from_pretrained_calls[0]["dtype"] is torch.bfloat16


def test_inference_model_loader_inherits_model_quantization(monkeypatch):
    _install_fake_unsloth(monkeypatch)
    from src.inference import qwen_unsloth

    monkeypatch.setattr(qwen_unsloth, "add_masking_tokens", lambda _tokenizer: 0)
    config = load_experiment_config("configs/1a.yaml", "configs/shared_v2.yaml")
    config.inference.load_in_4bit = None
    config.inference.load_in_8bit = None
    config.inference.dtype = None

    qwen_unsloth.QwenUnslothInferenceBackend.from_pretrained(config)

    assert _FakeFastVisionModel.from_pretrained_calls[0]["load_in_4bit"] is True
    assert _FakeFastVisionModel.from_pretrained_calls[0]["load_in_8bit"] is False
    assert "dtype" not in _FakeFastVisionModel.from_pretrained_calls[0]


def test_inference_model_loader_rejects_invalid_dtype(monkeypatch):
    _install_fake_unsloth(monkeypatch)
    from src.inference import qwen_unsloth

    config = load_experiment_config("configs/1a.yaml", "configs/shared_v2.yaml")
    config.inference.dtype = "float8"

    with pytest.raises(ValueError, match="Unsupported inference dtype"):
        qwen_unsloth.QwenUnslothInferenceBackend.from_pretrained(config)


def test_unsloth_predict_batch_uses_single_generate_call(monkeypatch):
    _install_fake_unsloth(monkeypatch)
    from src.inference import qwen_unsloth

    config = load_experiment_config("configs/1d.yaml", "configs/shared_v2.yaml")
    processor = _FakeBatchProcessor()
    model = _FakeBatchModel()
    backend = qwen_unsloth.QwenUnslothInferenceBackend.from_loaded(
        model=model,
        processor=processor,
        config=config,
    )
    samples = [
        qwen_unsloth.InferenceSample(
            sample_name="short",
            split="val",
            input_text="a",
            target_text="",
            image=None,
            image_path=None,
            messages=[{"role": "user", "content": [{"type": "text", "text": "a"}]}],
        ),
        qwen_unsloth.InferenceSample(
            sample_name="long",
            split="val",
            input_text="abcd",
            target_text="",
            image=None,
            image_path=None,
            messages=[
                {"role": "user", "content": [{"type": "text", "text": "abcd"}]}
            ],
        ),
    ]

    predictions = backend.predict_batch(
        samples,
        {"max_new_tokens": 2, "num_return_sequences": 2},
    )

    assert len(processor.calls) == 1
    assert processor.calls[0]["text"] == ["a", "abcd"]
    assert processor.calls[0]["padding"] is True
    assert processor.padding_sides == ["left"]
    assert processor.tokenizer.padding_side == "right"
    assert predictions == [
        ["100 200", "100 201"],
        ["101 200", "101 201"],
    ]
