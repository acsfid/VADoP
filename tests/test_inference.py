import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.config import load_experiment_config
from src.inference.core import (
    InferenceResult,
    PredictionRecord,
    build_inference_sample,
    load_prediction_records,
    resolve_generation_config,
    run_records_inference,
    run_split_inference,
)
from src.utils.datasets import SftRecord


class FakeBackend:
    model_path = "base-model"
    adapter_path = "adapter-dir"

    def __init__(self):
        self.seen: list[str] = []

    def predict(self, sample, generation_config):
        self.seen.append(sample.sample_name)
        return [
            f"{sample.sample_name}:{generation_config['max_new_tokens']}",
            "second",
        ]


class FakeBatchBackend:
    model_path = "batch-model"
    adapter_path = None

    def __init__(self):
        self.seen_batches: list[list[str]] = []

    def predict(self, sample, generation_config):
        raise AssertionError("predict should not be called for batch backends")

    def predict_batch(self, samples, generation_config):
        self.seen_batches.append([sample.sample_name for sample in samples])
        return [
            [f"{sample.sample_name}:{generation_config['max_new_tokens']}"]
            for sample in samples
        ]


def test_batch_predict_load_backend_passes_run_folder_as_adapter(
    monkeypatch, tmp_path
):
    from src.inference import batch_predict, qwen_unsloth

    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    run_dir = tmp_path / "1d"
    calls = []

    def fake_from_pretrained(config_arg, *, adapter_path):
        calls.append((config_arg, adapter_path))
        return "backend"

    monkeypatch.setattr(
        qwen_unsloth.QwenUnslothInferenceBackend,
        "from_pretrained",
        fake_from_pretrained,
    )

    backend = batch_predict._load_backend(
        config,
        adapter=str(run_dir),
    )

    assert backend == "backend"
    assert calls == [(config, str(run_dir))]


def test_batch_predict_main_passes_shared_config_and_cli_options(
    monkeypatch, tmp_path
):
    from src.inference import batch_predict

    config = SimpleNamespace(inference=SimpleNamespace(test_split="test"))
    output_path = tmp_path / "predictions.jsonl"
    calls = []

    def fake_load_experiment_config(config_path, shared_config_path=None):
        calls.append(("load_config", config_path, shared_config_path))
        return config

    def fake_run_split_inference(*args, **kwargs):
        calls.append(("run_split_inference", args, kwargs))
        return [
            PredictionRecord(
                sample_name="first",
                split="val",
                input_text="input",
                target_text="target",
                prediction_text="prediction",
                candidates=["prediction"],
                image=None,
                model_path="model",
                adapter_path="adapter-dir",
                generation_config={},
            )
        ]

    monkeypatch.setattr(
        batch_predict,
        "load_experiment_config",
        fake_load_experiment_config,
    )
    monkeypatch.setattr(
        batch_predict,
        "_load_backend",
        lambda config_arg, *, adapter: calls.append(
            ("load_backend", config_arg, adapter)
        )
        or "backend",
    )
    monkeypatch.setattr(
        batch_predict, "run_split_inference", fake_run_split_inference
    )
    monkeypatch.setattr(
        batch_predict,
        "evaluate_jsonl",
        lambda **kwargs: calls.append(("evaluate_jsonl", kwargs)),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "predict",
            "--config",
            "configs/2d.yaml",
            "--shared-config",
            "configs/shared_v2.yaml",
            "--adapter",
            "adapter-dir",
            "--split",
            "val",
            "--output",
            str(output_path),
            "--limit",
            "5",
            "--batch-size",
            "3",
            "--fail-fast",
            "--training-run-id",
            "train-123",
        ],
    )

    batch_predict.main()

    assert calls[0] == (
        "load_config",
        "configs/2d.yaml",
        "configs/shared_v2.yaml",
    )
    assert calls[1] == ("load_backend", config, "adapter-dir")
    assert calls[2][0] == "run_split_inference"
    assert calls[2][1] == (config,)
    assert calls[2][2] == {
        "split": "val",
        "output_path": output_path,
        "backend": "backend",
        "limit": 5,
        "batch_size": 3,
        "continue_on_error": False,
    }
    assert calls[3] == (
        "evaluate_jsonl",
        {
            "input_path": output_path,
            "training_run_id": "train-123",
            "exp_id": "2d",
            "run_name": "2d-train-123-val",
            "split": "val",
        },
    )


def test_batch_predict_main_requires_training_run_id_for_annotated_predictions(
    monkeypatch,
    tmp_path,
):
    from src.inference import batch_predict

    config = SimpleNamespace(inference=SimpleNamespace(test_split="test"))
    output_path = tmp_path / "predictions.jsonl"

    monkeypatch.setattr(
        batch_predict,
        "load_experiment_config",
        lambda _config_path, _shared_config_path=None: config,
    )
    monkeypatch.setattr(
        batch_predict,
        "_load_backend",
        lambda _config_arg, *, adapter: "backend",
    )
    monkeypatch.setattr(
        batch_predict,
        "run_split_inference",
        lambda *_args, **_kwargs: [
            PredictionRecord(
                sample_name="first",
                split="test",
                input_text="input",
                target_text="target",
                prediction_text="prediction",
                candidates=["prediction"],
                image=None,
                model_path="model",
                adapter_path=None,
                generation_config={},
            )
        ],
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "predict",
            "--config",
            "configs/1d.yaml",
            "--output",
            str(output_path),
        ],
    )

    with pytest.raises(ValueError, match="requires --training-run-id"):
        batch_predict.main()


def test_batch_predict_main_skips_auto_eval_for_unannotated_predictions(
    monkeypatch,
    tmp_path,
):
    from src.inference import batch_predict

    config = SimpleNamespace(inference=SimpleNamespace(test_split="test"))
    output_path = tmp_path / "predictions.jsonl"
    calls = []

    monkeypatch.setattr(
        batch_predict,
        "load_experiment_config",
        lambda _config_path, _shared_config_path=None: config,
    )
    monkeypatch.setattr(
        batch_predict,
        "_load_backend",
        lambda _config_arg, *, adapter: "backend",
    )
    monkeypatch.setattr(
        batch_predict,
        "run_split_inference",
        lambda *_args, **_kwargs: [
            PredictionRecord(
                sample_name="first",
                split="test",
                input_text="input",
                target_text="",
                prediction_text="prediction",
                candidates=["prediction"],
                image=None,
                model_path="model",
                adapter_path=None,
                generation_config={},
            )
        ],
    )
    monkeypatch.setattr(
        batch_predict,
        "evaluate_jsonl",
        lambda **kwargs: calls.append(kwargs),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "predict",
            "--config",
            "configs/1d.yaml",
            "--output",
            str(output_path),
        ],
    )

    batch_predict.main()

    assert calls == []


def test_predict_wrapper_delegates_to_batch_predict_main(monkeypatch):
    from src.inference import batch_predict, predict

    calls = []
    monkeypatch.setattr(batch_predict, "main", lambda: calls.append("main"))

    predict.main()

    assert calls == ["main"]


def test_automatic_eval_run_name_adds_split_suffixes():
    from src.inference.batch_predict import _auto_eval_run_name

    assert (
        _auto_eval_run_name(
            exp_id="1d",
            training_run_id="train-123",
            split="test",
        )
        == "1d-train-123-test"
    )
    assert (
        _auto_eval_run_name(
            exp_id="1d",
            training_run_id="train-123",
            split="val",
        )
        == "1d-train-123-val"
    )


def test_single_predict_main_writes_default_output_and_prints_json(
    monkeypatch,
    tmp_path,
    capsys,
):
    from src.inference import single_predict

    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    config.inference.test_split = "holdout"
    config.data.text_only = False
    adapter = tmp_path / "adapter"
    image_path = tmp_path / "actual.jpg"
    row_path = tmp_path / "row.json"
    row_path.write_text(
        json.dumps(
            {
                "sample_name": "sample-1",
                "input_text": "broken <|extra_0|>",
                "target_text": "<|extra_0|>文",
                "image": "images/test/ignored.jpg",
            }
        ),
        encoding="utf-8",
    )
    calls = []

    class RecordingBackend:
        model_path = "model"
        adapter_path = str(adapter)

        def predict_batch(self, samples, generation_config):
            calls.append(
                (
                    [sample.sample_name for sample in samples],
                    samples[0].image,
                    samples[0].image_path,
                    samples[0].messages[1]["content"][0],
                    generation_config["max_new_tokens"],
                )
            )
            return [["<|extra_0|>文"]]

    def fake_load_experiment_config(config_path, shared_config_path=None):
        calls.append(("load_config", config_path, shared_config_path))
        return config

    def fake_load_backend(config_arg, *, adapter):
        calls.append(("load_backend", config_arg, adapter))
        return RecordingBackend()

    monkeypatch.setattr(
        single_predict,
        "load_experiment_config",
        fake_load_experiment_config,
    )
    monkeypatch.setattr(single_predict, "_load_backend", fake_load_backend)
    monkeypatch.setattr(
        "sys.argv",
        [
            "single_predict",
            "--config",
            "configs/2d.yaml",
            "--shared-config",
            "configs/shared_v2.yaml",
            "--adapter",
            str(adapter),
            "--input",
            str(row_path),
            "--image",
            str(image_path),
        ],
    )

    single_predict.main()

    output_path = adapter / "inference" / "sample-1_prediction.jsonl"
    rows = load_prediction_records(output_path)
    stdout_row = json.loads(capsys.readouterr().out)

    resolved_image = str(image_path)
    assert calls[0] == (
        "load_config",
        "configs/2d.yaml",
        "configs/shared_v2.yaml",
    )
    assert calls[1] == ("load_backend", config, str(adapter))
    assert calls[2][0] == ["sample-1"]
    assert calls[2][1] == resolved_image
    assert calls[2][2] == resolved_image
    assert calls[2][3] == {"type": "image", "image": resolved_image}
    assert len(rows) == 1
    assert rows[0] == stdout_row
    assert stdout_row["sample_name"] == "sample-1"
    assert stdout_row["split"] == "holdout"
    assert stdout_row["image"] == resolved_image
    assert stdout_row["prediction_text"] == "<|extra_0|>文"
    assert "candidates" not in stdout_row


def test_single_predict_sample_name_uses_dataset_record_like_split_inference(
    monkeypatch,
    tmp_path,
    capsys,
):
    from src.inference import single_predict

    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    config.data.text_only = False
    config.data.root = str(tmp_path / "dataset")
    adapter = tmp_path / "adapter"
    output_path = tmp_path / "prediction.jsonl"
    records = [
        SftRecord(
            "other",
            "other input",
            "<|extra_0|>他",
            "images/test/other.jpg",
        ),
        SftRecord(
            "sample-1",
            "broken <|extra_0|>",
            "<|extra_0|>文",
            "images/test/sample-1.jpg",
        ),
    ]
    calls = []

    class RecordingBackend:
        model_path = "model"
        adapter_path = str(adapter)

        def predict_batch(self, samples, generation_config):
            calls.append(
                (
                    [sample.sample_name for sample in samples],
                    samples[0].image,
                    samples[0].image_path,
                    samples[0].messages[1]["content"][0],
                    generation_config["max_new_tokens"],
                )
            )
            return [["<|extra_0|>文"]]

    monkeypatch.setattr(
        single_predict,
        "load_experiment_config",
        lambda _config_path, _shared_config_path=None: config,
    )
    monkeypatch.setattr(
        single_predict,
        "load_sft_records",
        lambda config_arg, split: calls.append(
            ("load_sft_records", config_arg, split)
        )
        or records,
    )
    monkeypatch.setattr(
        single_predict,
        "_load_backend",
        lambda config_arg, *, adapter: calls.append(
            ("load_backend", config_arg, adapter)
        )
        or RecordingBackend(),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "single_predict",
            "--config",
            "configs/1d.yaml",
            "--shared-config",
            "configs/shared_v3.yaml",
            "--adapter",
            str(adapter),
            "--sample-name",
            "sample-1",
            "--split",
            "test",
            "--output",
            str(output_path),
        ],
    )

    single_predict.main()

    rows = load_prediction_records(output_path)
    stdout_row = json.loads(capsys.readouterr().out)
    resolved_image = str(Path(config.data.root) / "images/test/sample-1.jpg")

    assert calls[0] == ("load_sft_records", config, "test")
    assert calls[1] == ("load_backend", config, str(adapter))
    assert calls[2][0] == ["sample-1"]
    assert calls[2][1] == "images/test/sample-1.jpg"
    assert calls[2][2] == resolved_image
    assert calls[2][3] == {"type": "image", "image": resolved_image}
    assert rows == [stdout_row]
    assert stdout_row["sample_name"] == "sample-1"
    assert stdout_row["split"] == "test"
    assert stdout_row["image"] == "images/test/sample-1.jpg"
    assert stdout_row["prediction_text"] == "<|extra_0|>文"


def test_single_predict_sample_name_rejects_unknown_sample(
    monkeypatch,
    tmp_path,
):
    from src.inference import single_predict

    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    monkeypatch.setattr(
        single_predict,
        "load_experiment_config",
        lambda _config_path, _shared_config_path=None: config,
    )
    monkeypatch.setattr(
        single_predict,
        "load_sft_records",
        lambda _config_arg, _split: [
            SftRecord("present", "input", "target", "images/test/present.jpg")
        ],
    )
    monkeypatch.setattr(
        single_predict,
        "_load_backend",
        lambda *_args, **_kwargs: pytest.fail("backend should not load"),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "single_predict",
            "--config",
            "configs/1d.yaml",
            "--sample-name",
            "missing",
            "--output",
            str(tmp_path / "prediction.jsonl"),
        ],
    )

    with pytest.raises(ValueError, match="Sample 'missing' not found"):
        single_predict.main()


def test_single_predict_sample_name_rejects_duplicate_samples(
    monkeypatch,
    tmp_path,
):
    from src.inference import single_predict

    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    monkeypatch.setattr(
        single_predict,
        "load_experiment_config",
        lambda _config_path, _shared_config_path=None: config,
    )
    monkeypatch.setattr(
        single_predict,
        "load_sft_records",
        lambda _config_arg, _split: [
            SftRecord("dup", "input 1", "target 1", "images/test/dup-1.jpg"),
            SftRecord("dup", "input 2", "target 2", "images/test/dup-2.jpg"),
        ],
    )
    monkeypatch.setattr(
        single_predict,
        "_load_backend",
        lambda *_args, **_kwargs: pytest.fail("backend should not load"),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "single_predict",
            "--config",
            "configs/1d.yaml",
            "--sample-name",
            "dup",
            "--output",
            str(tmp_path / "prediction.jsonl"),
        ],
    )

    with pytest.raises(ValueError, match="appears 2 times"):
        single_predict.main()


def test_single_predict_rejects_rows_missing_required_fields(
    monkeypatch,
    tmp_path,
):
    from src.inference import single_predict

    config = SimpleNamespace(inference=SimpleNamespace(test_split="test"))
    row_path = tmp_path / "row.json"
    row_path.write_text(
        json.dumps({"sample_name": "sample", "input_text": "input"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        single_predict,
        "load_experiment_config",
        lambda _config_path, _shared_config_path=None: config,
    )
    monkeypatch.setattr(
        single_predict,
        "_load_backend",
        lambda *_args, **_kwargs: pytest.fail("backend should not load"),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "single_predict",
            "--config",
            "configs/1d.yaml",
            "--input",
            str(row_path),
            "--image",
            str(tmp_path / "actual.jpg"),
        ],
    )

    with pytest.raises(ValueError, match="Missing required key.*target_text"):
        single_predict.main()


def test_single_predict_fail_fast_raises_backend_errors(
    monkeypatch,
    tmp_path,
):
    from src.inference import single_predict

    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    config.data.text_only = False
    row_path = tmp_path / "row.json"
    row_path.write_text(
        json.dumps(
            {
                "sample_name": "sample",
                "input_text": "input",
                "target_text": "",
                "image": "ignored.jpg",
            }
        ),
        encoding="utf-8",
    )

    class FailingBackend:
        model_path = "model"
        adapter_path = None

        def predict_batch(self, samples, generation_config):
            raise RuntimeError("boom")

    monkeypatch.setattr(
        single_predict,
        "load_experiment_config",
        lambda _config_path, _shared_config_path=None: config,
    )
    monkeypatch.setattr(
        single_predict,
        "_load_backend",
        lambda _config_arg, *, adapter: FailingBackend(),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "single_predict",
            "--config",
            "configs/1d.yaml",
            "--input",
            str(row_path),
            "--image",
            str(tmp_path / "actual.jpg"),
            "--output",
            str(tmp_path / "prediction.jsonl"),
            "--fail-fast",
        ],
    )

    with pytest.raises(RuntimeError, match="boom"):
        single_predict.main()


def test_inference_prompt_omits_assistant_target():
    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    config.data.text_only = True
    record = SftRecord(
        sample_name="sample",
        input_text="broken <|extra_0|>",
        target_text="<|extra_0|>文",
        image=None,
    )

    sample = build_inference_sample(config, record, split="val")

    assert [message["role"] for message in sample.messages] == [
        "system",
        "user",
    ]
    assert "assistant" not in {message["role"] for message in sample.messages}
    assert sample.target_text == "<|extra_0|>文"
    assert sample.messages[1]["content"] == [
        {"type": "text", "text": "broken <|extra_0|>"}
    ]


def test_inference_sample_uses_default_data_root_for_images():
    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    record = SftRecord(
        sample_name="sample",
        input_text="broken <|extra_0|>",
        target_text="",
        image="images/val/sample.jpg",
    )

    sample = build_inference_sample(config, record, split="val")

    expected_path = str(Path(config.data.root) / "images/val/sample.jpg")
    assert sample.image == "images/val/sample.jpg"
    assert sample.image_path == expected_path
    assert sample.messages[1]["content"][0] == {
        "type": "image",
        "image": expected_path,
    }


def test_prediction_jsonl_schema_and_writer(tmp_path):
    config = load_experiment_config("configs/1a.yaml", "configs/shared_v3.yaml")
    config.data.text_only = True
    backend = FakeBackend()
    output_path = tmp_path / "predictions.jsonl"
    records = [
        SftRecord("first", "input", ""),
        SftRecord("second", "input 2", ""),
    ]

    predictions = run_records_inference(
        config,
        records,
        split="val",
        output_path=output_path,
        backend=backend,
    )
    rows = load_prediction_records(output_path)

    assert len(predictions) == 2
    assert backend.seen == ["first", "second"]
    assert "candidates" not in rows[0]
    assert rows[0] == {
        "adapter_path": "adapter-dir",
        "generation_config": {
            "do_sample": config.inference.do_sample,
            "max_new_tokens": config.inference.max_new_tokens,
            "num_beams": config.inference.num_beams,
            "num_return_sequences": config.inference.num_return_sequences,
            "repetition_penalty": 1.0,
            "use_cache": config.inference.use_cache,
        },
        "image": None,
        "input_text": "input",
        "model_path": "base-model",
        "prediction_text": f"first:{config.inference.max_new_tokens}",
        "sample_name": "first",
        "split": "val",
        "target_text": "",
        "top5_predictions": {},
    }


def test_validation_generation_config_overrides_max_new_tokens():
    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    config.inference.max_new_tokens = 768
    config.inference.validation_max_new_tokens = 128

    assert resolve_generation_config(config)["max_new_tokens"] == 768
    assert (
        resolve_generation_config(config, validation=True)["max_new_tokens"]
        == 128
    )


def test_split_inference_limit_selects_two_records(monkeypatch, tmp_path):
    from src.inference import core

    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    config.data.text_only = True
    backend = FakeBackend()
    records = [
        SftRecord("first", "input", "target"),
        SftRecord("second", "input 2", "target 2"),
        SftRecord("third", "input 3", "target 3"),
    ]
    monkeypatch.setattr(
        core,
        "load_sft_records",
        lambda _config, _split: records,
    )
    monkeypatch.setattr(
        core,
        "preflight_sft_images",
        lambda _config, _records: None,
    )

    predictions = run_split_inference(
        config,
        split=config.data.val_split,
        output_path=tmp_path / "val_predictions.jsonl",
        backend=backend,
        limit=2,
    )

    assert len(predictions) == 2
    assert backend.seen == [
        prediction.sample_name for prediction in predictions
    ]


def test_records_inference_uses_batch_backend_and_streams_jsonl(tmp_path):
    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    config.data.text_only = True
    backend = FakeBatchBackend()
    output_path = tmp_path / "predictions.jsonl"
    records = [
        SftRecord("first", "input", "target"),
        SftRecord("second", "input 2", "target 2"),
        SftRecord("third", "input 3", "target 3"),
    ]

    predictions = run_records_inference(
        config,
        records,
        split="val",
        output_path=output_path,
        backend=backend,
        batch_size=2,
    )
    rows = load_prediction_records(output_path)

    assert backend.seen_batches == [["first", "second"], ["third"]]
    assert len(predictions) == 3
    assert [row["sample_name"] for row in rows] == ["first", "second", "third"]
    assert (
        rows[0]["prediction_text"] == f"first:{config.inference.max_new_tokens}"
    )


def test_records_inference_reduces_batch_size_after_cuda_oom(
    monkeypatch,
    tmp_path,
):
    from src.inference import core

    class OomUntilTwoBackend:
        model_path = "batch-model"
        adapter_path = None

        def __init__(self):
            self.seen_batches: list[list[str]] = []

        def predict_batch(self, samples, generation_config):
            batch = [sample.sample_name for sample in samples]
            self.seen_batches.append(batch)
            if len(samples) > 2:
                raise RuntimeError("CUDA out of memory while generating")
            return [[f"{name}:ok"] for name in batch]

    empty_cache_calls = []
    monkeypatch.setattr(
        core,
        "_empty_cuda_cache",
        lambda: empty_cache_calls.append(True),
    )
    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    config.data.text_only = True
    backend = OomUntilTwoBackend()
    output_path = tmp_path / "predictions.jsonl"
    records = [
        SftRecord("first", "input", "target"),
        SftRecord("second", "input 2", "target 2"),
        SftRecord("third", "input 3", "target 3"),
        SftRecord("fourth", "input 4", "target 4"),
        SftRecord("fifth", "input 5", "target 5"),
    ]

    predictions = run_records_inference(
        config,
        records,
        split="val",
        output_path=output_path,
        backend=backend,
        batch_size=4,
    )
    rows = load_prediction_records(output_path)

    assert backend.seen_batches == [
        ["first", "second", "third", "fourth"],
        ["first", "second"],
        ["third", "fourth"],
        ["fifth"],
    ]
    assert empty_cache_calls == [True]
    assert [prediction.sample_name for prediction in predictions] == [
        "first",
        "second",
        "third",
        "fourth",
        "fifth",
    ]
    assert [row["sample_name"] for row in rows] == [
        "first",
        "second",
        "third",
        "fourth",
        "fifth",
    ]
    assert [row["prediction_text"] for row in rows] == [
        "first:ok",
        "second:ok",
        "third:ok",
        "fourth:ok",
        "fifth:ok",
    ]


def test_records_inference_halves_oom_batch_to_one_and_keeps_reduced_size(
    monkeypatch,
    tmp_path,
):
    from src.inference import core

    class OomForMultiSampleBackend:
        model_path = "batch-model"
        adapter_path = None

        def __init__(self):
            self.seen_batches: list[list[str]] = []

        def predict_batch(self, samples, generation_config):
            batch = [sample.sample_name for sample in samples]
            self.seen_batches.append(batch)
            if len(samples) > 1:
                raise RuntimeError("CUDA out of memory while generating")
            return [[f"{batch[0]}:ok"]]

    empty_cache_calls = []
    monkeypatch.setattr(
        core,
        "_empty_cuda_cache",
        lambda: empty_cache_calls.append(True),
    )
    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    config.data.text_only = True
    backend = OomForMultiSampleBackend()
    output_path = tmp_path / "predictions.jsonl"
    records = [
        SftRecord("first", "input", "target"),
        SftRecord("second", "input 2", "target 2"),
        SftRecord("third", "input 3", "target 3"),
    ]

    predictions = run_records_inference(
        config,
        records,
        split="val",
        output_path=output_path,
        backend=backend,
        batch_size=3,
    )
    rows = load_prediction_records(output_path)

    assert backend.seen_batches == [
        ["first", "second", "third"],
        ["first"],
        ["second"],
        ["third"],
    ]
    assert empty_cache_calls == [True]
    assert [prediction.sample_name for prediction in predictions] == [
        "first",
        "second",
        "third",
    ]
    assert [row["sample_name"] for row in rows] == [
        "first",
        "second",
        "third",
    ]


def test_records_inference_records_single_sample_cuda_oom_when_continuing(
    monkeypatch,
    tmp_path,
):
    from src.inference import core

    class OomBackend:
        model_path = "batch-model"
        adapter_path = None

        def predict_batch(self, samples, generation_config):
            raise RuntimeError("CUDA out of memory while generating")

    empty_cache_calls = []
    monkeypatch.setattr(
        core,
        "_empty_cuda_cache",
        lambda: empty_cache_calls.append(True),
    )
    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    config.data.text_only = True
    output_path = tmp_path / "predictions.jsonl"
    records = [SftRecord("first", "input", "target")]

    predictions = run_records_inference(
        config,
        records,
        split="val",
        output_path=output_path,
        backend=OomBackend(),
        batch_size=1,
        continue_on_error=True,
    )
    rows = load_prediction_records(output_path)

    assert empty_cache_calls == [True]
    assert predictions[0].error == "CUDA out of memory while generating"
    assert rows[0]["error"] == "CUDA out of memory while generating"
    assert rows[0]["prediction_text"] == ""


def test_records_inference_raises_single_sample_cuda_oom_when_fail_fast(
    monkeypatch,
    tmp_path,
):
    from src.inference import core

    class OomBackend:
        model_path = "batch-model"
        adapter_path = None

        def predict_batch(self, samples, generation_config):
            raise RuntimeError("CUDA out of memory while generating")

    empty_cache_calls = []
    monkeypatch.setattr(
        core,
        "_empty_cuda_cache",
        lambda: empty_cache_calls.append(True),
    )
    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    config.data.text_only = True
    output_path = tmp_path / "predictions.jsonl"
    records = [SftRecord("first", "input", "target")]

    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        run_records_inference(
            config,
            records,
            split="val",
            output_path=output_path,
            backend=OomBackend(),
            batch_size=1,
            continue_on_error=False,
        )

    assert empty_cache_calls == [True]


def test_records_inference_records_non_oom_errors_for_whole_batch(tmp_path):
    class FailingBatchBackend:
        model_path = "batch-model"
        adapter_path = None

        def predict_batch(self, samples, generation_config):
            raise RuntimeError("boom")

    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    config.data.text_only = True
    output_path = tmp_path / "predictions.jsonl"
    records = [
        SftRecord("first", "input", "target"),
        SftRecord("second", "input 2", "target 2"),
    ]

    predictions = run_records_inference(
        config,
        records,
        split="val",
        output_path=output_path,
        backend=FailingBatchBackend(),
        batch_size=2,
        continue_on_error=True,
    )
    rows = load_prediction_records(output_path)

    assert [prediction.error for prediction in predictions] == ["boom", "boom"]
    assert [row["error"] for row in rows] == ["boom", "boom"]
    assert [row["sample_name"] for row in rows] == ["first", "second"]


def test_records_inference_streams_labeled_metrics_and_tqdm_postfix(
    monkeypatch,
    tmp_path,
):
    from src.inference import core

    class LabeledBatchBackend:
        model_path = "batch-model"
        adapter_path = None

        def predict_batch(self, samples, generation_config):
            return [
                InferenceResult(
                    candidates=["<|extra_0|>甲"],
                    top5_predictions={
                        "<|extra_0|>": ["甲", "乙", "丙", "丁", "戊"],
                    },
                ),
                InferenceResult(
                    candidates=["<|extra_0|>丙"],
                    top5_predictions={
                        "<|extra_0|>": ["甲", "乙", "丁", "戊", "己"],
                    },
                ),
            ]

    class FakeProgress:
        def __init__(self, **_kwargs):
            self.postfixes = []
            self.updates = []

        def update(self, count):
            self.updates.append(count)

        def set_postfix(self, **kwargs):
            self.postfixes.append(kwargs)

        def close(self):
            pass

    progress_instances = []

    def fake_tqdm(**kwargs):
        progress = FakeProgress(**kwargs)
        progress_instances.append(progress)
        return progress

    monkeypatch.setattr(core, "tqdm", fake_tqdm)

    config = load_experiment_config("configs/1a.yaml", "configs/shared_v3.yaml")
    config.data.text_only = True
    output_path = tmp_path / "predictions.jsonl"
    records = [
        SftRecord(
            "first",
            "input",
            "<|extra_0|>甲",
            mask_damage_grades=[
                {"token": "<|extra_0|>", "char_index": 0, "grade": "light"}
            ],
        ),
        SftRecord(
            "second",
            "input 2",
            "<|extra_0|>乙",
            mask_damage_grades=[
                {"token": "<|extra_0|>", "char_index": 0, "grade": "severe"}
            ],
        ),
    ]

    predictions = run_records_inference(
        config,
        records,
        split="val",
        output_path=output_path,
        backend=LabeledBatchBackend(),
        batch_size=2,
    )
    rows = load_prediction_records(output_path)

    assert len(predictions) == 2
    assert rows[0]["sample_eval_top1_accuracy"] == pytest.approx(1.0)
    assert rows[0]["sample_eval_top5_accuracy"] == pytest.approx(1.0)
    assert rows[0]["sample_eval_cer"] == pytest.approx(0.0)
    assert rows[0]["sample_eval_mask_token_f1"] == pytest.approx(1.0)
    assert rows[0]["sample_eval_cer_full"] == pytest.approx(0.0)
    assert rows[0]["sample_eval_mask_token_f1_full"] == pytest.approx(1.0)
    assert rows[0]["running_eval_sample_count"] == 1
    assert rows[0]["running_eval_top1_micro_accuracy"] == pytest.approx(1.0)
    assert rows[0]["running_eval_top5_micro_accuracy"] == pytest.approx(1.0)
    assert rows[0]["running_eval_cer"] == pytest.approx(0.0)
    assert rows[0]["running_eval_mask_token_f1"] == pytest.approx(1.0)
    assert rows[0]["running_eval_cer_full"] == pytest.approx(0.0)
    assert rows[0]["running_eval_mask_token_f1_full"] == pytest.approx(1.0)

    assert rows[1]["sample_eval_top1_accuracy"] == pytest.approx(0.0)
    assert rows[1]["sample_eval_top5_accuracy"] == pytest.approx(1.0)
    assert rows[1]["sample_eval_cer"] == pytest.approx(0.5)
    assert rows[1]["sample_eval_mask_token_f1"] == pytest.approx(1.0)
    assert rows[1]["sample_eval_cer_full"] == pytest.approx(0.5)
    assert rows[1]["sample_eval_mask_token_f1_full"] == pytest.approx(1.0)
    assert rows[1]["running_eval_sample_count"] == 2
    assert rows[1]["running_eval_top1_micro_accuracy"] == pytest.approx(0.5)
    assert rows[1]["running_eval_top5_micro_accuracy"] == pytest.approx(1.0)
    assert rows[1]["running_eval_cer"] == pytest.approx(0.25)
    assert rows[1]["running_eval_mask_token_f1"] == pytest.approx(1.0)
    assert rows[1]["running_eval_cer_full"] == pytest.approx(0.25)
    assert rows[1]["running_eval_mask_token_f1_full"] == pytest.approx(1.0)

    assert predictions[1].running_eval_top1_micro_accuracy == pytest.approx(0.5)
    assert predictions[0].mask_damage_grades == [
        {"token": "<|extra_0|>", "char_index": 0, "grade": "light"}
    ]
    assert "mask_damage_grades" not in rows[0]
    assert "mask_damage_grades" not in rows[1]
    assert progress_instances[0].postfixes == [
        {
            "top1": "1.0000",
            "top5": "1.0000",
            "cer": "0.0000",
            "mask_f1": "1.0000",
        },
        {
            "top1": "0.5000",
            "top5": "1.0000",
            "cer": "0.2500",
            "mask_f1": "1.0000",
        },
    ]


def test_records_inference_counts_failed_labeled_rows_as_empty_predictions(
    tmp_path,
):
    class FailingBatchBackend:
        model_path = "batch-model"
        adapter_path = None

        def predict_batch(self, samples, generation_config):
            raise RuntimeError("boom")

    config = load_experiment_config("configs/1a.yaml", "configs/shared_v3.yaml")
    config.data.text_only = True
    output_path = tmp_path / "predictions.jsonl"
    records = [
        SftRecord("first", "input", "<|extra_0|>甲"),
    ]

    predictions = run_records_inference(
        config,
        records,
        split="val",
        output_path=output_path,
        backend=FailingBatchBackend(),
        continue_on_error=True,
    )
    rows = load_prediction_records(output_path)

    assert predictions[0].error == "boom"
    assert rows[0]["error"] == "boom"
    assert rows[0]["prediction_text"] == ""
    assert rows[0]["sample_eval_top1_accuracy"] == pytest.approx(0.0)
    assert rows[0]["sample_eval_top5_accuracy"] == pytest.approx(0.0)
    assert rows[0]["sample_eval_cer"] == pytest.approx(1.0)
    assert rows[0]["sample_eval_mask_token_f1"] == pytest.approx(0.0)
    assert rows[0]["sample_eval_cer_full"] == pytest.approx(1.0)
    assert rows[0]["sample_eval_mask_token_f1_full"] == pytest.approx(0.0)
    assert rows[0]["running_eval_sample_count"] == 1


def test_records_inference_omits_streaming_metrics_for_unlabeled_rows(tmp_path):
    config = load_experiment_config("configs/1a.yaml", "configs/shared_v3.yaml")
    config.data.text_only = True
    backend = FakeBatchBackend()
    output_path = tmp_path / "predictions.jsonl"
    records = [SftRecord("first", "input", "")]

    predictions = run_records_inference(
        config,
        records,
        split="val",
        output_path=output_path,
        backend=backend,
    )
    rows = load_prediction_records(output_path)

    assert predictions[0].sample_eval_top1_accuracy is None
    assert "sample_eval_top1_accuracy" not in rows[0]
    assert "sample_eval_top5_accuracy" not in rows[0]
    assert "sample_eval_cer" not in rows[0]
    assert "sample_eval_mask_token_f1" not in rows[0]
    assert "sample_eval_cer_full" not in rows[0]
    assert "sample_eval_mask_token_f1_full" not in rows[0]
    assert "running_eval_sample_count" not in rows[0]
    assert "running_eval_top1_micro_accuracy" not in rows[0]
    assert "running_eval_top5_micro_accuracy" not in rows[0]
    assert "running_eval_cer" not in rows[0]
    assert "running_eval_mask_token_f1" not in rows[0]
    assert "running_eval_cer_full" not in rows[0]
    assert "running_eval_mask_token_f1_full" not in rows[0]


def test_qwen_backend_flattens_language_model_messages_before_template():
    from src.inference.qwen_unsloth import QwenUnslothInferenceBackend

    class StrictLanguageTokenizer:
        def apply_chat_template(
            self,
            messages,
            *,
            tokenize,
            add_generation_prompt,
        ):
            assert tokenize is False
            assert add_generation_prompt is True
            assert all(
                isinstance(message["content"], str) for message in messages
            )
            return "\n".join(message["content"] for message in messages)

    backend = QwenUnslothInferenceBackend(
        model=object(),
        processor=StrictLanguageTokenizer(),
        config=SimpleNamespace(model=SimpleNamespace(path="model")),
        language_model=True,
    )

    prompt = backend._render_prompt(
        SimpleNamespace(
            messages=[
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "instruction"}],
                },
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "input"}],
                },
            ],
        )
    )

    assert prompt == "instruction\ninput"


def test_qwen_backend_extracts_top5_for_text_positions_only():
    from src.inference.qwen_unsloth import QwenUnslothInferenceBackend

    class FakeTokenizer:
        eos_token_id = 0
        pad_token_id = 0
        padding_side = "right"

        def __init__(self):
            self.values = {
                10: "<|extra_0|>",
                11: "<|extra_1|>",
                20: "甲",
                21: "文",
                30: "乙",
                31: "甲",
                32: "丙",
                33: "丁",
                34: "戊",
                35: "字",
                36: "句",
                37: "文",
                38: "語",
                39: "言",
            }

        def apply_chat_template(self, *_args, **_kwargs):
            return "prompt"

        def __call__(self, **_kwargs):
            return {"input_ids": torch.tensor([[99, 98]])}

        def decode(self, token_ids, **_kwargs):
            return "".join(self.values[int(token_id)] for token_id in token_ids)

    class FakeModel:
        device = None

        def generate(self, **kwargs):
            assert kwargs["return_dict_in_generate"] is True
            assert kwargs["output_scores"] is True
            scores = []
            for top_ids in (
                [10, 11, 20, 21, 30],
                [31, 30, 32, 33, 34],
                [10, 11, 20, 21, 30],
                [35, 36, 37, 38, 39],
            ):
                step = torch.zeros((1, 50))
                for rank, token_id in enumerate(top_ids):
                    step[0, token_id] = 50 - rank
                scores.append(step)
            return SimpleNamespace(
                sequences=torch.tensor([[99, 98, 10, 20, 11, 21]]),
                scores=tuple(scores),
            )

    backend = QwenUnslothInferenceBackend(
        model=FakeModel(),
        processor=FakeTokenizer(),
        config=SimpleNamespace(model=SimpleNamespace(path="model")),
        language_model=True,
    )

    results = backend.predict_batch(
        [
            SimpleNamespace(
                messages=[],
                image_path=None,
            )
        ],
        {
            "max_new_tokens": 4,
            "num_beams": 1,
            "num_return_sequences": 1,
            "do_sample": False,
            "use_cache": True,
        },
    )

    assert results == [
        InferenceResult(
            candidates=["<|extra_0|>甲<|extra_1|>文"],
            top5_predictions={
                "<|extra_0|>": ["甲", "乙", "丙", "丁", "戊"],
                "<|extra_1|>": ["字", "句", "文", "語", "言"],
            },
        )
    ]


def test_qwen_backend_expands_single_token_top5_search():
    from src.inference.qwen_unsloth import QwenUnslothInferenceBackend

    class FakeTokenizer:
        eos_token_id = 0
        pad_token_id = 0
        padding_side = "right"

        def apply_chat_template(self, *_args, **_kwargs):
            return "prompt"

        def __call__(self, **_kwargs):
            return {"input_ids": torch.tensor([[99, 98]])}

        def decode(self, token_ids, **_kwargs):
            values = {10: "<|extra_0|>", 52: "乙", 53: "丙", 54: "丁", 55: "戊"}
            for token_id in range(20, 52):
                values[token_id] = "甲"
            return "".join(
                values.get(int(token_id), "<|im_end|>") for token_id in token_ids
            )

    class FakeModel:
        device = None

        def __init__(self):
            self.generate_calls = 0

        def generate(self, **kwargs):
            self.generate_calls += 1
            assert kwargs["return_dict_in_generate"] is True
            assert kwargs["output_scores"] is True

            mask_step = torch.full((1, 80), -10000.0)
            mask_step[0, 10] = 1000.0
            character_step = torch.full((1, 80), -10000.0)
            for rank, token_id in enumerate([*range(20, 52), 52, 53, 54, 55]):
                character_step[0, token_id] = 1000 - rank
            return SimpleNamespace(
                sequences=torch.tensor([[99, 98, 10, 20]]),
                scores=(mask_step, character_step),
            )

    model = FakeModel()
    backend = QwenUnslothInferenceBackend(
        model=model,
        processor=FakeTokenizer(),
        config=SimpleNamespace(model=SimpleNamespace(path="model")),
        language_model=True,
    )

    result = backend.predict(
        SimpleNamespace(messages=[], image_path=None),
        {
            "max_new_tokens": 2,
            "num_beams": 1,
            "num_return_sequences": 1,
            "do_sample": False,
            "use_cache": True,
        },
    )

    assert result == InferenceResult(
        candidates=["<|extra_0|>甲"],
        top5_predictions={"<|extra_0|>": ["甲", "乙", "丙", "丁", "戊"]},
    )
    assert model.generate_calls == 1


def test_qwen_backend_extracts_top5_for_shifted_mask_positions():
    from src.inference.qwen_unsloth import QwenUnslothInferenceBackend

    class FakeTokenizer:
        eos_token_id = 0
        pad_token_id = 0
        padding_side = "right"

        def __init__(self):
            self.values = {
                10: "<|extra_0|>",
                11: "<|extra_1|>",
                20: "甲",
                21: "文",
                30: "乙",
                31: "丙",
                32: "丁",
                33: "戊",
                34: "字",
                35: "句",
                36: "語",
                37: "言",
                40: "前",
                41: "。",
            }

        def apply_chat_template(self, *_args, **_kwargs):
            return "prompt"

        def __call__(self, **_kwargs):
            return {"input_ids": torch.tensor([[99, 98]])}

        def decode(self, token_ids, **_kwargs):
            return "".join(self.values[int(token_id)] for token_id in token_ids)

    class FakeModel:
        device = None

        def generate(self, **kwargs):
            assert kwargs["return_dict_in_generate"] is True
            assert kwargs["output_scores"] is True
            scores = []
            for top_ids in (
                [40, 30, 31, 32, 33],
                [10, 11, 20, 21, 30],
                [20, 30, 31, 32, 33],
                [41, 30, 31, 32, 33],
                [11, 10, 20, 21, 30],
                [34, 35, 21, 36, 37],
            ):
                step = torch.zeros((1, 50))
                for rank, token_id in enumerate(top_ids):
                    step[0, token_id] = 50 - rank
                scores.append(step)
            return SimpleNamespace(
                sequences=torch.tensor([[99, 98, 40, 10, 20, 41, 11, 21]]),
                scores=tuple(scores),
            )

    model = FakeModel()
    backend = QwenUnslothInferenceBackend(
        model=model,
        processor=FakeTokenizer(),
        config=SimpleNamespace(model=SimpleNamespace(path="model")),
        language_model=True,
    )

    result = backend.predict(
        SimpleNamespace(messages=[], image_path=None),
        {
            "max_new_tokens": 6,
            "num_beams": 1,
            "num_return_sequences": 1,
            "do_sample": False,
            "use_cache": True,
        },
    )

    assert result == InferenceResult(
        candidates=["前<|extra_0|>甲。<|extra_1|>文"],
        top5_predictions={
            "<|extra_0|>": ["甲", "乙", "丙", "丁", "戊"],
            "<|extra_1|>": ["字", "句", "文", "語", "言"],
        },
    )


def test_qwen_backend_extracts_top5_generated_multi_token_character():
    from src.inference.qwen_unsloth import QwenUnslothInferenceBackend

    class FakeTokenizer:
        eos_token_id = 0
        pad_token_id = 0
        padding_side = "right"

        def apply_chat_template(self, *_args, **_kwargs):
            return "prompt"

        def __call__(self, **_kwargs):
            return {"input_ids": torch.tensor([[99, 98]])}

        def decode(self, token_ids, **_kwargs):
            ids = tuple(int(token_id) for token_id in token_ids)
            if ids == (100, 101, 102):
                return "𬼘"
            if ids == (10, 100, 101, 102):
                return "<|extra_0|>𬼘"
            values = {
                10: "<|extra_0|>",
                30: "此",
                31: "何",
                32: "我",
                33: "種",
                100: "�",
                101: "�",
                102: "�",
            }
            return "".join(values[int(token_id)] for token_id in ids)

    class FakeModel:
        device = None

        def __init__(self):
            self.generate_calls = 0

        def generate(self, **kwargs):
            self.generate_calls += 1
            assert kwargs["return_dict_in_generate"] is True
            assert kwargs["output_scores"] is True
            scores = []
            for top_ids in (
                [10, 30, 31, 32, 33],
                [100, 30, 31, 32, 33],
                [101, 30, 31, 32, 33],
                [102, 30, 31, 32, 33],
            ):
                step = torch.zeros((1, 110))
                for rank, token_id in enumerate(top_ids):
                    step[0, token_id] = 110 - rank
                scores.append(step)
            return SimpleNamespace(
                sequences=torch.tensor([[99, 98, 10, 100, 101, 102]]),
                scores=tuple(scores),
            )

    model = FakeModel()
    backend = QwenUnslothInferenceBackend(
        model=model,
        processor=FakeTokenizer(),
        config=SimpleNamespace(model=SimpleNamespace(path="model")),
        language_model=True,
    )

    result = backend.predict(
        SimpleNamespace(messages=[], image_path=None),
        {
            "max_new_tokens": 4,
            "num_beams": 1,
            "num_return_sequences": 1,
            "do_sample": False,
            "use_cache": True,
        },
    )

    assert result == InferenceResult(
        candidates=["<|extra_0|>𬼘"],
        top5_predictions={
            "<|extra_0|>": ["𬼘", "此", "何", "我", "種"],
        },
    )
    assert model.generate_calls == 1


def test_qwen_backend_expands_multi_token_top5_search():
    from src.inference.qwen_unsloth import QwenUnslothInferenceBackend

    class FakeTokenizer:
        eos_token_id = 0
        pad_token_id = 0
        padding_side = "right"

        def apply_chat_template(self, *_args, **_kwargs):
            return "prompt"

        def __call__(self, **_kwargs):
            return {"input_ids": torch.tensor([[99, 98]])}

        def decode(self, token_ids, **_kwargs):
            ids = tuple(int(token_id) for token_id in token_ids)
            if ids == (100,):
                return "�"
            if ids == (100, 101):
                return "𬼘"
            if ids == (10, 100, 101):
                return "<|extra_0|>𬼘"
            if ids and ids[0] == 10:
                return "<|extra_0|>"
            if ids and 20 <= ids[0] < 52:
                return "甲"
            values = {
                52: "乙",
                53: "丙",
                54: "丁",
                55: "戊",
                100: "�",
                101: "�",
            }
            return "".join(values.get(token_id, "<|im_end|>") for token_id in ids)

    class FakeModel:
        device = None

        def __init__(self):
            self.generate_calls = 0

        def generate(self, **kwargs):
            self.generate_calls += 1
            assert kwargs["return_dict_in_generate"] is True
            assert kwargs["output_scores"] is True

            mask_step = torch.full((1, 120), -10000.0)
            mask_step[0, 10] = 1000.0
            first_character_step = torch.full((1, 120), -10000.0)
            for rank, token_id in enumerate([*range(20, 52), 52, 53, 54, 55, 100]):
                first_character_step[0, token_id] = 1000 - rank
            second_character_step = torch.full((1, 120), -10000.0)
            second_character_step[0, 101] = 1000.0
            for rank, token_id in enumerate(range(20, 84)):
                second_character_step[0, token_id] = -1000 - rank
            return SimpleNamespace(
                sequences=torch.tensor([[99, 98, 10, 100, 101]]),
                scores=(mask_step, first_character_step, second_character_step),
            )

    model = FakeModel()
    backend = QwenUnslothInferenceBackend(
        model=model,
        processor=FakeTokenizer(),
        config=SimpleNamespace(model=SimpleNamespace(path="model")),
        language_model=True,
    )

    result = backend.predict(
        SimpleNamespace(messages=[], image_path=None),
        {
            "max_new_tokens": 3,
            "num_beams": 1,
            "num_return_sequences": 1,
            "do_sample": False,
            "use_cache": True,
        },
    )

    assert result == InferenceResult(
        candidates=["<|extra_0|>𬼘"],
        top5_predictions={"<|extra_0|>": ["甲", "乙", "丙", "丁", "戊"]},
    )
    assert model.generate_calls == 1


def test_qwen_backend_scores_lower_ranked_multi_token_candidate():
    from src.inference.qwen_unsloth import QwenUnslothInferenceBackend

    class FakeTokenizer:
        eos_token_id = 0
        pad_token_id = 0
        padding_side = "right"

        def apply_chat_template(self, *_args, **_kwargs):
            return "prompt"

        def __call__(self, **_kwargs):
            return {"input_ids": torch.tensor([[99, 98]])}

        def decode(self, token_ids, **_kwargs):
            ids = tuple(int(token_id) for token_id in token_ids)
            if ids == (100, 101, 102):
                return "𬼘"
            if ids == (10, 100, 101, 102):
                return "<|extra_0|>𬼘"
            values = {
                10: "<|extra_0|>",
                20: "甲",
                30: "乙",
                31: "丙",
                32: "丁",
                33: "戊",
                40: "一",
                41: "二",
                42: "三",
                100: "�",
                101: "�",
                102: "�",
            }
            return "".join(values[int(token_id)] for token_id in ids)

    class FakeModel:
        device = None

        def __init__(self):
            self.generate_calls = 0

        def generate(self, **kwargs):
            self.generate_calls += 1
            if kwargs.get("output_scores") is False:
                raise AssertionError("secondary generate should not be called")

            assert kwargs["return_dict_in_generate"] is True
            assert kwargs["output_scores"] is True
            scores = []
            for top_ids in (
                [10, 20, 30, 31, 32],
                [20, 100, 30, 31, 32],
                [101, 40, 41, 42, 33],
                [102, 40, 41, 42, 33],
            ):
                step = torch.zeros((1, 110))
                for rank, token_id in enumerate(top_ids):
                    step[0, token_id] = 110 - rank
                scores.append(step)
            return SimpleNamespace(
                sequences=torch.tensor([[99, 98, 10, 100, 101, 102]]),
                scores=tuple(scores),
            )

    model = FakeModel()
    backend = QwenUnslothInferenceBackend(
        model=model,
        processor=FakeTokenizer(),
        config=SimpleNamespace(model=SimpleNamespace(path="model")),
        language_model=True,
    )

    result = backend.predict(
        SimpleNamespace(messages=[], image_path=None),
        {
            "max_new_tokens": 4,
            "num_beams": 1,
            "num_return_sequences": 1,
            "do_sample": False,
            "use_cache": True,
        },
    )

    assert result == InferenceResult(
        candidates=["<|extra_0|>𬼘"],
        top5_predictions={"<|extra_0|>": ["甲", "𬼘", "乙", "丙", "丁"]},
    )
    assert model.generate_calls == 1


def test_qwen_backend_overwrites_duplicate_generated_mask_tokens(
    capsys,
):
    from src.inference.qwen_unsloth import QwenUnslothInferenceBackend

    class FakeTokenizer:
        eos_token_id = 0
        pad_token_id = 0
        padding_side = "right"

        def apply_chat_template(self, *_args, **_kwargs):
            return "prompt"

        def __call__(self, **_kwargs):
            return {"input_ids": torch.tensor([[99, 98]])}

        def decode(self, token_ids, **_kwargs):
            values = {
                10: "<|extra_0|>",
                20: "甲",
                21: "乙",
                22: "丙",
                23: "丁",
                24: "戊",
                30: "文",
                31: "字",
                32: "句",
                33: "語",
                34: "言",
            }
            return "".join(values[int(token_id)] for token_id in token_ids)

    class FakeModel:
        device = None

        def generate(self, **kwargs):
            assert kwargs["return_dict_in_generate"] is True
            assert kwargs["output_scores"] is True
            scores = []
            for top_ids in (
                [10, 20, 21, 22, 23],
                [20, 21, 22, 23, 24],
                [10, 20, 21, 22, 23],
                [30, 31, 32, 33, 34],
            ):
                step = torch.zeros((1, 40))
                for rank, token_id in enumerate(top_ids):
                    step[0, token_id] = 40 - rank
                scores.append(step)
            return SimpleNamespace(
                sequences=torch.tensor([[99, 98, 10, 20, 10, 21]]),
                scores=tuple(scores),
            )

    backend = QwenUnslothInferenceBackend(
        model=FakeModel(),
        processor=FakeTokenizer(),
        config=SimpleNamespace(model=SimpleNamespace(path="model")),
        language_model=True,
    )

    result = backend.predict(
        SimpleNamespace(messages=[], image_path=None),
        {
            "max_new_tokens": 4,
            "num_beams": 1,
            "num_return_sequences": 1,
            "do_sample": False,
            "use_cache": True,
        },
    )

    captured = capsys.readouterr()

    assert result == InferenceResult(
        candidates=["<|extra_0|>甲<|extra_0|>乙"],
        top5_predictions={"<|extra_0|>": ["甲", "乙", "丙", "丁", "戊"]},
    )
    assert "duplicate generated mask token '<|extra_0|>'" in captured.out
    assert "Final top5_predictions" in captured.out


def test_qwen_backend_skips_top5_for_terminal_mask_token():
    from src.inference.qwen_unsloth import QwenUnslothInferenceBackend

    class FakeTokenizer:
        eos_token_id = 0
        pad_token_id = 0
        padding_side = "right"

        def apply_chat_template(self, *_args, **_kwargs):
            return "prompt"

        def __call__(self, **_kwargs):
            return {"input_ids": torch.tensor([[99, 98]])}

        def decode(self, token_ids, **_kwargs):
            values = {
                10: "<|extra_0|>",
            }
            return "".join(values[int(token_id)] for token_id in token_ids)

    class FakeModel:
        device = None

        def generate(self, **_kwargs):
            step = torch.zeros((1, 20))
            step[0, 10] = 1
            return SimpleNamespace(
                sequences=torch.tensor([[99, 98, 10]]),
                scores=(step,),
            )

    backend = QwenUnslothInferenceBackend(
        model=FakeModel(),
        processor=FakeTokenizer(),
        config=SimpleNamespace(model=SimpleNamespace(path="model")),
        language_model=True,
    )

    result = backend.predict(
        SimpleNamespace(messages=[], image_path=None),
        {
            "max_new_tokens": 1,
            "num_beams": 1,
            "num_return_sequences": 1,
            "do_sample": False,
            "use_cache": True,
        },
    )

    assert result == InferenceResult(
        candidates=["<|extra_0|>"],
        top5_predictions={},
    )


def test_qwen_backend_predict_does_not_call_predict_batch():
    from src.inference.qwen_unsloth import QwenUnslothInferenceBackend

    class FakeTokenizer:
        eos_token_id = 0
        pad_token_id = 0
        padding_side = "right"

        def apply_chat_template(self, *_args, **_kwargs):
            return "prompt"

        def __call__(self, **_kwargs):
            return {"input_ids": torch.tensor([[99, 98]])}

        def decode(self, token_ids, **_kwargs):
            values = {
                20: "<|extra_0|>",
                21: "甲",
                30: "乙",
                31: "丙",
                32: "丁",
                33: "戊",
            }
            return "".join(values[int(token_id)] for token_id in token_ids)

    class FakeModel:
        device = None

        def generate(self, **_kwargs):
            scores = []
            for top_ids in ([20, 21, 30, 31, 32], [21, 30, 31, 32, 33]):
                step = torch.zeros((1, 40))
                for rank, token_id in enumerate(top_ids):
                    step[0, token_id] = 40 - rank
                scores.append(step)
            return SimpleNamespace(
                sequences=torch.tensor([[99, 98, 20, 21]]),
                scores=tuple(scores),
            )

    backend = QwenUnslothInferenceBackend(
        model=FakeModel(),
        processor=FakeTokenizer(),
        config=SimpleNamespace(model=SimpleNamespace(path="model")),
        language_model=True,
    )
    backend.predict_batch = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("predict_batch should not be called")
    )

    result = backend.predict(
        SimpleNamespace(messages=[], image_path=None),
        {
            "max_new_tokens": 2,
            "num_beams": 1,
            "num_return_sequences": 1,
            "do_sample": False,
            "use_cache": True,
        },
    )

    assert result == InferenceResult(
        candidates=["<|extra_0|>甲"],
        top5_predictions={"<|extra_0|>": ["甲", "乙", "丙", "丁", "戊"]},
    )


def test_qwen_backend_records_raw_special_token_debug_for_empty_candidate():
    from src.inference.qwen_unsloth import QwenUnslothInferenceBackend

    class FakeTokenizer:
        eos_token_id = 0
        pad_token_id = 0
        padding_side = "right"

        def apply_chat_template(self, *_args, **_kwargs):
            return "prompt"

        def __call__(self, **_kwargs):
            return {"input_ids": torch.tensor([[99, 98]])}

        def decode(self, token_ids, **_kwargs):
            values = {
                0: "<|im_end|>",
                99: "prompt-a",
                98: "prompt-b",
            }
            return "".join(values[int(token_id)] for token_id in token_ids)

    class FakeModel:
        device = None

        def generate(self, **kwargs):
            assert kwargs["min_new_tokens"] == 2
            return SimpleNamespace(
                sequences=torch.tensor([[99, 98, 0, 0]]),
                scores=(),
            )

    backend = QwenUnslothInferenceBackend(
        model=FakeModel(),
        processor=FakeTokenizer(),
        config=SimpleNamespace(model=SimpleNamespace(path="model")),
        language_model=True,
    )

    result = backend.predict(
        SimpleNamespace(messages=[], image_path=None),
        {
            "max_new_tokens": 2,
            "min_new_tokens": 2,
            "num_beams": 1,
            "num_return_sequences": 1,
            "do_sample": False,
            "use_cache": True,
        },
    )

    assert result == InferenceResult(candidates=[""], top5_predictions={})
    assert backend.last_generation_debug == [
        {
            "input_ids_shape": [1, 2],
            "prompt_width": 2,
            "generated_sequence_length": 4,
            "continuation_length": 2,
            "continuation_token_ids": [0, 0],
            "raw_decoded_continuation": "<|im_end|><|im_end|>",
            "cleaned_decoded_continuation": "",
        }
    ]


def test_sft_validation_callback_logs_two_batches_of_eval_metrics(
    monkeypatch,
    tmp_path,
):
    from src.finetune import sft_unsloth

    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    config.inference.run_validation_metrics = True
    config.inference.batch_size = 3
    config.inference.validation_batch_size = 4
    config.inference.validation_batches = 2
    config.inference.validation_max_new_tokens = 128
    records = [
        SftRecord("first", "input", "<|extra_0|>甲"),
        SftRecord("second", "input", "<|extra_0|>乙"),
    ]
    captured = {}
    logged = []

    def fake_run_records_inference(*args, **kwargs):
        captured["split"] = kwargs["split"]
        captured["output_path"] = kwargs["output_path"]
        captured["limit"] = kwargs["limit"]
        captured["batch_size"] = kwargs["batch_size"]
        captured["validation"] = kwargs["validation"]
        return [
            PredictionRecord(
                sample_name="first",
                split="val",
                input_text="input",
                target_text="<|extra_0|>甲",
                prediction_text="<|extra_0|>甲",
                candidates=["<|extra_0|>甲"],
                image=None,
                model_path="model",
                adapter_path=None,
                generation_config={},
                mask_damage_grades=[
                    {
                        "token": "<|extra_0|>",
                        "char_index": 0,
                        "grade": "light",
                    }
                ],
            ),
            PredictionRecord(
                sample_name="second",
                split="val",
                input_text="input",
                target_text="<|extra_0|>乙",
                prediction_text="<|extra_0|>丙",
                candidates=["<|extra_0|>丙"],
                image=None,
                model_path="model",
                adapter_path=None,
                generation_config={},
                mask_damage_grades=[
                    {
                        "token": "<|extra_0|>",
                        "char_index": 0,
                        "grade": "severe",
                    }
                ],
            ),
        ]

    monkeypatch.setattr(
        sft_unsloth,
        "load_sft_records",
        lambda _config, _split: records,
    )
    monkeypatch.setattr(
        sft_unsloth,
        "preflight_sft_images",
        lambda _config, _records: None,
    )
    monkeypatch.setattr(
        sft_unsloth.QwenUnslothInferenceBackend,
        "from_loaded",
        lambda **_kwargs: FakeBatchBackend(),
    )
    monkeypatch.setattr(
        sft_unsloth,
        "run_records_inference",
        fake_run_records_inference,
    )

    callback = sft_unsloth._build_sft_validation_callback(
        config=config,
        logger=SimpleNamespace(info=lambda *_args: None),
        model="model",
        processor="processor",
        output_dir=tmp_path,
        log_fn=logged.append,
    )
    callback.on_evaluate(
        args=None,
        state=SimpleNamespace(global_step=7, epoch=1.5),
        control=None,
    )

    assert captured["split"] == "val"
    assert captured["limit"] == 8
    assert captured["batch_size"] == 4
    assert captured["validation"] is True
    assert captured["output_path"] == (
        tmp_path / "inference" / "val_step_7_predictions.jsonl"
    )
    assert logged[0]["eval/top1_macro_accuracy"] == 0.5
    assert logged[0]["eval/top1_micro_accuracy"] == 0.5
    assert logged[0]["eval/top1_light_accuracy"] == pytest.approx(1.0)
    assert logged[0]["eval/top1_light_total"] == 1
    assert logged[0]["eval/top1_severe_accuracy"] == pytest.approx(0.0)
    assert logged[0]["eval/top1_severe_total"] == 1
    assert logged[0]["eval/top5_medium_accuracy"] is None
    assert logged[0]["eval/top5_medium_total"] == 0
    assert logged[0]["eval/mask_token_f1"] == 1.0
    assert logged[0]["eval/cer"] == 0.25
    assert logged[0]["eval/mask_token_f1-full"] == 1.0
    assert logged[0]["eval/cer-full"] == 0.25
    assert logged[0]["eval/validation_global_step"] == 7
    assert logged[0]["eval/validation_epoch"] == 1.5


def test_sft_validation_callback_skips_eval_inference_metrics_by_default(
    monkeypatch,
    tmp_path,
):
    from src.finetune import sft_unsloth

    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    records = [SftRecord("first", "input", "<|extra_0|>甲")]
    logged = []
    calls = []

    monkeypatch.setattr(
        sft_unsloth,
        "load_sft_records",
        lambda _config, _split: records,
    )
    monkeypatch.setattr(
        sft_unsloth,
        "preflight_sft_images",
        lambda _config, _records: None,
    )
    monkeypatch.setattr(
        sft_unsloth,
        "run_records_inference",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    callback = sft_unsloth._build_sft_validation_callback(
        config=config,
        logger=SimpleNamespace(info=lambda *_args: None),
        model="model",
        processor="processor",
        output_dir=tmp_path,
        log_fn=logged.append,
    )
    callback.on_evaluate(
        args=None,
        state=SimpleNamespace(global_step=7, epoch=1.5),
        control=None,
    )

    assert calls == []
    assert logged == []


def test_cuda_cache_callback_clears_once_before_and_after_eval(monkeypatch):
    from src.finetune import sft_unsloth

    calls = []
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.TrainerCallback = object
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            empty_cache=lambda: calls.append("empty_cache"),
        ),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    callback = sft_unsloth._build_cuda_cache_callback()
    callback.on_prediction_step(args=None, state=None, control=None)
    callback.on_prediction_step(args=None, state=None, control=None)
    callback.on_evaluate(args=None, state=None, control=None)

    assert calls == ["empty_cache", "empty_cache"]

    callback.on_prediction_step(args=None, state=None, control=None)

    assert calls == ["empty_cache", "empty_cache", "empty_cache"]


def test_sft_validation_limit_falls_back_to_inference_batch_size():
    from src.finetune import sft_unsloth

    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    config.inference.batch_size = 3
    config.inference.validation_batch_size = None
    config.inference.validation_batches = 2

    assert sft_unsloth._validation_batch_size(config) == 3
    assert sft_unsloth._validation_record_limit(config) == 6


def test_sft_validation_callback_runs_step_zero_inference_once(
    monkeypatch,
    tmp_path,
):
    from src.finetune import sft_unsloth

    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    config.inference.run_validation_metrics = True
    records = [SftRecord("first", "input", "<|extra_0|>甲")]
    logged = []
    captured = {}

    def fake_run_records_inference(*args, **kwargs):
        captured["output_path"] = kwargs["output_path"]
        captured["continue_on_error"] = kwargs["continue_on_error"]
        return [
            PredictionRecord(
                sample_name="first",
                split="val",
                input_text="input",
                target_text="<|extra_0|>甲",
                prediction_text="<|extra_0|>甲",
                candidates=["<|extra_0|>甲"],
                image=None,
                model_path="model",
                adapter_path=None,
                generation_config={},
            )
        ]

    monkeypatch.setattr(
        sft_unsloth,
        "load_sft_records",
        lambda _config, _split: records,
    )
    monkeypatch.setattr(
        sft_unsloth,
        "preflight_sft_images",
        lambda _config, _records: None,
    )
    monkeypatch.setattr(
        sft_unsloth.QwenUnslothInferenceBackend,
        "from_loaded",
        lambda **_kwargs: FakeBatchBackend(),
    )
    monkeypatch.setattr(
        sft_unsloth,
        "run_records_inference",
        fake_run_records_inference,
    )

    callback = sft_unsloth._build_sft_validation_callback(
        config=config,
        logger=SimpleNamespace(info=lambda *_args: None),
        model="model",
        processor="processor",
        output_dir=tmp_path,
        log_fn=logged.append,
    )
    callback.on_evaluate(
        args=None,
        state=SimpleNamespace(global_step=0, epoch=0.0),
        control=None,
    )
    assert captured["continue_on_error"] is True
    assert captured["output_path"] == (
        tmp_path / "inference" / "val_step_0_predictions.jsonl"
    )
    assert [payload["eval/validation_phase"] for payload in logged] == [
        "validation",
    ]
    assert logged[0]["eval/validation_global_step"] == 0
    assert logged[0]["eval/validation_epoch"] == 0.0
    assert logged[0]["global_step"] == 0
    assert logged[0]["epoch"] == 0.0
    assert logged[0]["train/epoch"] == 0.0
    assert logged[0]["eval/top1_macro_accuracy"] == 1.0


def test_log_sft_eval_to_wandb_preserves_eval_slash_keys(monkeypatch):
    from src.finetune import sft_unsloth

    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    logged = []
    fake_wandb = SimpleNamespace(
        run=SimpleNamespace(log=lambda payload: logged.append(payload)),
    )
    payload = {
        "eval/top1_macro_accuracy": 0.75,
        "eval/validation_phase": "validation",
        "train/epoch": 1.5,
    }

    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    sft_unsloth._log_sft_eval_to_wandb(config, payload)

    assert logged == [payload]
    assert "train/eval/top1_macro_accuracy" not in logged[0]
    assert "eval/eval/top1_macro_accuracy" not in logged[0]
    assert logged[0]["train/epoch"] == 1.5


def test_log_sft_eval_to_wandb_skips_when_run_is_missing(monkeypatch):
    from src.finetune import sft_unsloth

    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    fake_wandb = SimpleNamespace(run=None)

    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    sft_unsloth._log_sft_eval_to_wandb(
        config,
        {"eval/top1_macro_accuracy": 0.75},
    )


def test_sft_validation_callback_runs_final_full_split_inference(
    monkeypatch,
    tmp_path,
):
    from src.finetune import sft_unsloth

    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    config.inference.batch_size = 3
    config.inference.validation_batch_size = 1
    config.inference.validation_batches = 1
    records = [
        SftRecord("first", "input", "<|extra_0|>甲"),
        SftRecord("second", "input", "<|extra_0|>乙"),
    ]
    logged = []
    captured = {}

    def fake_run_records_inference(*args, **kwargs):
        captured["output_path"] = kwargs["output_path"]
        captured["limit"] = kwargs["limit"]
        captured["batch_size"] = kwargs["batch_size"]
        captured["validation"] = kwargs["validation"]
        return [
            PredictionRecord(
                sample_name=record.sample_name,
                split="val",
                input_text="input",
                target_text=record.target_text,
                prediction_text=record.target_text,
                candidates=[record.target_text],
                image=None,
                model_path="model",
                adapter_path=None,
                generation_config={},
            )
            for record in records
        ]

    monkeypatch.setattr(
        sft_unsloth,
        "load_sft_records",
        lambda _config, _split: records,
    )
    monkeypatch.setattr(
        sft_unsloth,
        "preflight_sft_images",
        lambda _config, _records: None,
    )
    monkeypatch.setattr(
        sft_unsloth.QwenUnslothInferenceBackend,
        "from_loaded",
        lambda **_kwargs: FakeBatchBackend(),
    )
    monkeypatch.setattr(
        sft_unsloth,
        "run_records_inference",
        fake_run_records_inference,
    )

    callback = sft_unsloth._build_sft_validation_callback(
        config=config,
        logger=SimpleNamespace(info=lambda *_args: None),
        model="model",
        processor="processor",
        output_dir=tmp_path,
        log_fn=logged.append,
    )
    final_state = SimpleNamespace(
        global_step=12,
        epoch=4.0,
        best_model_checkpoint=str(tmp_path / "checkpoint-6"),
        log_history=[
            {"loss": 0.5, "step": 4, "epoch": 1.0},
            {"loss": 0.4, "step": 6, "epoch": 1.9},
            {"eval_loss": 0.25, "step": 6, "epoch": 2.0},
        ],
    )
    callback.run_final_validation_inference(
        state=sft_unsloth._best_checkpoint_logging_state(
            final_state,
            SimpleNamespace(warning=lambda *_args: None),
        ),
    )

    assert captured["limit"] is None
    assert captured["batch_size"] == 3
    assert captured["validation"] is False
    assert captured["output_path"] == (
        tmp_path / "inference" / "val_final_predictions.jsonl"
    )
    assert logged[0]["eval/validation_phase"] == "final_validation"
    assert logged[0]["global_step"] == 6
    assert logged[0]["epoch"] == 2.0
    assert logged[0]["eval/validation_global_step"] == 6
    assert logged[0]["eval/validation_epoch"] == 2.0
    assert logged[0]["train/epoch"] == 2.0
    assert logged[0]["eval/top1_macro_accuracy"] == 1.0


def test_best_checkpoint_logging_state_falls_back_when_epoch_missing():
    from src.finetune import sft_unsloth

    warnings = []
    state = SimpleNamespace(
        global_step=12,
        epoch=4.0,
        best_model_checkpoint="/tmp/run/checkpoint-6",
        log_history=[{"eval_loss": 0.25, "step": 4, "epoch": 1.0}],
    )

    resolved = sft_unsloth._best_checkpoint_logging_state(
        state,
        SimpleNamespace(warning=lambda *args: warnings.append(args)),
    )

    assert resolved is state
    assert state.global_step == 12
    assert state.epoch == 4.0
    assert warnings


def test_sft_validation_callback_limits_final_inference_for_smoke(
    monkeypatch,
    tmp_path,
):
    from src.finetune import sft_unsloth

    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    config.inference.batch_size = 3
    config.inference.validation_batch_size = 1
    config.inference.validation_batches = 1
    records = [
        SftRecord(f"sample-{index}", "input", f"<|extra_0|>{index}")
        for index in range(20)
    ]
    logged = []
    captured = {}

    def fake_run_records_inference(*args, **kwargs):
        captured["output_path"] = kwargs["output_path"]
        captured["limit"] = kwargs["limit"]
        captured["batch_size"] = kwargs["batch_size"]
        captured["validation"] = kwargs["validation"]
        limited_records = records[: kwargs["limit"]]
        return [
            PredictionRecord(
                sample_name=record.sample_name,
                split="val",
                input_text="input",
                target_text=record.target_text,
                prediction_text=record.target_text,
                candidates=[record.target_text],
                image=None,
                model_path="model",
                adapter_path=None,
                generation_config={},
            )
            for record in limited_records
        ]

    monkeypatch.setattr(
        sft_unsloth,
        "load_sft_records",
        lambda _config, _split: records,
    )
    monkeypatch.setattr(
        sft_unsloth,
        "preflight_sft_images",
        lambda _config, _records: None,
    )
    monkeypatch.setattr(
        sft_unsloth.QwenUnslothInferenceBackend,
        "from_loaded",
        lambda **_kwargs: FakeBatchBackend(),
    )
    monkeypatch.setattr(
        sft_unsloth,
        "run_records_inference",
        fake_run_records_inference,
    )

    callback = sft_unsloth._build_sft_validation_callback(
        config=config,
        logger=SimpleNamespace(info=lambda *_args: None),
        model="model",
        processor="processor",
        output_dir=tmp_path,
        log_fn=logged.append,
        smoke=True,
    )
    callback.run_final_validation_inference(
        state=SimpleNamespace(global_step=8, epoch=4.0),
    )

    assert captured["limit"] == 16
    assert captured["batch_size"] == 3
    assert captured["validation"] is False
    assert captured["output_path"] == (
        tmp_path / "inference" / "val_final_predictions.jsonl"
    )
    assert logged[0]["eval/validation_phase"] == "final_validation"
    assert logged[0]["train/epoch"] == 4.0
    assert logged[0]["eval/sample_count"] == 16
    assert logged[0]["eval/top1_macro_accuracy"] == 1.0


def test_sft_run_orchestrates_validation_callback_with_post_training_inference(
    monkeypatch,
    tmp_path,
):
    from src.finetune import sft_unsloth

    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    config.runtime.output_dir = str(tmp_path)
    config.inference.run_final_validation = True
    calls = []
    captured = {}
    direct_wandb_logs = []

    class FakeTrainer:
        state = SimpleNamespace(
            global_step=12,
            epoch=4.0,
            best_model_checkpoint=str(tmp_path / "1d-smoke" / "checkpoint-6"),
            log_history=[
                {"eval_loss": 0.25, "step": 6, "epoch": 2.0},
            ],
        )

        def log(self, payload):
            calls.append(("log", payload))

        def add_callback(self, callback):
            calls.append(("add_callback", callback))

        def train(self):
            calls.append(("train",))

        def save_model(self, output_dir):
            calls.append(("save_model", Path(output_dir)))

    class FakeValidationCallback:
        def run_final_validation_inference(self, *, state=None):
            calls.append(("final_validation", state))

    monkeypatch.setattr(
        sft_unsloth,
        "build_sft_dataset",
        lambda _config, split: [
            {"sample_name": f"{split}-{index}", "messages": []}
            for index in range(20)
        ],
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_load_unsloth_model",
        lambda _config, _logger, **_kwargs: ("model", "processor"),
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_build_unsloth_vision_collator",
        lambda _model, _processor, _config: "collator",
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_build_sft_config",
        lambda build_config, output_dir, **_kwargs: captured.update(
            {
                "config_run_name": build_config.logging.wandb.run_name,
                "sft_config_output_dir": output_dir,
            }
        )
        or "args",
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_build_trainer",
        lambda **kwargs: captured.update(
            {
                "train_dataset": kwargs["train_dataset"],
                "eval_dataset": kwargs["eval_dataset"],
            }
        )
        or FakeTrainer(),
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_build_sft_validation_callback",
        lambda **kwargs: captured.update(
            {
                "validation_log_fn": kwargs["log_fn"],
                "validation_smoke": kwargs["smoke"],
            }
        )
        or FakeValidationCallback(),
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_log_sft_eval_to_wandb",
        lambda config_arg, payload: direct_wandb_logs.append(
            (config_arg, payload),
        ),
    )

    sft_unsloth.run(config, smoke=True)
    captured["validation_log_fn"]({"eval/top1_macro_accuracy": 1.0})

    output_dir = tmp_path / "1d-smoke"
    assert config.logging.wandb.run_name == "1d-smoke"
    assert captured["config_run_name"] == "1d-smoke"
    assert captured["sft_config_output_dir"] == output_dir
    assert captured["validation_smoke"] is True
    assert direct_wandb_logs == [
        (config, {"eval/top1_macro_accuracy": 1.0}),
    ]
    assert len(captured["train_dataset"]) == 16
    assert len(captured["eval_dataset"]) == 16
    assert captured["train_dataset"][0]["sample_name"] == "train-0"
    assert captured["train_dataset"][-1]["sample_name"] == "train-15"
    assert captured["eval_dataset"][0]["sample_name"] == "val-0"
    assert captured["eval_dataset"][-1]["sample_name"] == "val-15"
    assert calls == [
        ("add_callback", calls[0][1]),
        ("add_callback", calls[1][1]),
        ("train",),
        ("save_model", output_dir),
        ("final_validation", SimpleNamespace(global_step=6, epoch=2.0)),
    ]


def test_sft_run_skips_post_training_inference_when_disabled(
    monkeypatch,
    tmp_path,
):
    from src.finetune import sft_unsloth

    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    config.runtime.output_dir = str(tmp_path)
    calls = []
    captured = {}

    class FakeTrainer:
        state = SimpleNamespace(
            global_step=12,
            epoch=4.0,
            best_model_checkpoint=str(tmp_path / "1d-smoke" / "checkpoint-6"),
            log_history=[
                {"eval_loss": 0.25, "step": 6, "epoch": 2.0},
            ],
        )

        def add_callback(self, callback):
            calls.append(("add_callback", callback))

        def train(self):
            calls.append(("train",))

        def save_model(self, output_dir):
            calls.append(("save_model", Path(output_dir)))

    class FakeValidationCallback:
        def run_final_validation_inference(self, *, state=None):
            calls.append(("final_validation", state))

    monkeypatch.setattr(
        sft_unsloth,
        "build_sft_dataset",
        lambda _config, split: [
            {"sample_name": f"{split}-{index}", "messages": []}
            for index in range(20)
        ],
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_load_unsloth_model",
        lambda _config, _logger, **_kwargs: ("model", "processor"),
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_build_unsloth_vision_collator",
        lambda _model, _processor, _config: "collator",
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_build_sft_config",
        lambda _config, _output_dir, **_kwargs: "args",
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_build_trainer",
        lambda **_kwargs: FakeTrainer(),
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_build_sft_validation_callback",
        lambda **kwargs: captured.update(
            {
                "validation_log_fn": kwargs["log_fn"],
                "validation_smoke": kwargs["smoke"],
            }
        )
        or FakeValidationCallback(),
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_prune_resume_checkpoints",
        lambda output_dir, _logger: calls.append(("prune", output_dir)),
    )

    sft_unsloth.run(config, smoke=True)

    output_dir = tmp_path / "1d-smoke"
    assert captured["validation_smoke"] is True
    assert calls == [
        ("add_callback", calls[0][1]),
        ("add_callback", calls[1][1]),
        ("train",),
        ("save_model", output_dir),
        ("prune", output_dir),
    ]


def test_sft_run_flattens_text_only_language_model_dataset(
    monkeypatch,
    tmp_path,
):
    from src.finetune import sft_unsloth

    config = load_experiment_config(
        "configs/1a-llm.yaml", "configs/shared_v31.yaml"
    )
    config.runtime.output_dir = str(tmp_path)
    config.inference.run_final_validation = False
    captured = {}
    calls = []

    class FakeTrainer:
        state = SimpleNamespace(
            global_step=1, epoch=1.0, best_model_checkpoint=None
        )

        def add_callback(self, callback):
            calls.append(("add_callback", callback))

        def train(self):
            calls.append(("train",))

        def save_model(self, output_dir):
            calls.append(("save_model", Path(output_dir)))

    def fake_dataset(_config, split):
        return [
            {
                "sample_name": f"{split}-0",
                "messages": [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": "instruction"}],
                    },
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "input"}],
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "answer"}],
                    },
                ],
            }
        ]

    monkeypatch.setattr(sft_unsloth, "build_sft_dataset", fake_dataset)
    monkeypatch.setattr(
        sft_unsloth,
        "loads_as_language_model",
        lambda _model_path, *, text_only: text_only,
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_load_unsloth_model",
        lambda _config, _logger, **kwargs: captured.update(
            {"language_model": kwargs["language_model"]}
        )
        or ("model", "processor"),
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_build_unsloth_vision_collator",
        lambda *_args, **_kwargs: calls.append(("vision_collator",)),
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_build_sft_config",
        lambda _config, _output_dir, **kwargs: captured.update(
            {"sft_language_model": kwargs["language_model"]}
        )
        or "args",
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_build_trainer",
        lambda **kwargs: captured.update(kwargs) or FakeTrainer(),
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_build_sft_validation_callback",
        lambda **_kwargs: object(),
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_log_chat_template_debug",
        lambda _logger, _processor, dataset: captured.update(
            {"debug_dataset": dataset}
        ),
    )
    monkeypatch.setattr(
        sft_unsloth,
        "_prune_resume_checkpoints",
        lambda _output_dir, _logger: None,
    )

    sft_unsloth.run(config, smoke=True)

    assert captured["language_model"] is True
    assert captured["sft_language_model"] is True
    assert captured["data_collator"] is None
    assert captured["train_dataset"][0]["prompt"][0]["content"] == "instruction"
    assert captured["train_dataset"][0]["prompt"][1]["content"] == "input"
    assert captured["train_dataset"][0]["completion"][0]["content"] == "answer"
    assert "messages" in captured["train_dataset"][0]
    assert captured["eval_dataset"][0]["prompt"][1]["content"] == "input"
    assert captured["debug_dataset"] == captured["train_dataset"]
    assert ("vision_collator",) not in calls


def test_flatten_language_dataset_requires_final_assistant_message():
    from src.finetune import sft_unsloth

    with pytest.raises(
        ValueError,
        match="Language-model SFT sample must end with an assistant message: bad-1",
    ):
        sft_unsloth._flatten_language_dataset(
            [
                {
                    "sample_name": "bad-1",
                    "messages": [
                        {
                            "role": "system",
                            "content": [
                                {"type": "text", "text": "instruction"}
                            ],
                        },
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": "input"}],
                        },
                    ],
                }
            ]
        )


def test_prune_resume_checkpoints_keeps_latest(tmp_path):
    from src.finetune.sft_unsloth import _prune_resume_checkpoints

    output_dir = tmp_path / "run"
    output_dir.mkdir()
    for name in ("checkpoint-10", "checkpoint-2", "checkpoint-20"):
        checkpoint = output_dir / name
        checkpoint.mkdir()
        (checkpoint / "trainer_state.json").write_text("{}", encoding="utf-8")
    ignored = output_dir / "checkpoint-best"
    ignored.mkdir()

    class FakeLogger:
        def info(self, *_args):
            pass

    _prune_resume_checkpoints(output_dir, FakeLogger())

    assert sorted(path.name for path in output_dir.iterdir()) == [
        "checkpoint-20",
        "checkpoint-best",
    ]
