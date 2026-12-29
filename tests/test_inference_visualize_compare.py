import json
from pathlib import Path

import pytest
from PIL import Image
from torch import nn

from src.config import load_experiment_config
from src.inference.core import InferenceResult


class FakeVisualModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.base_model = nn.Module()
        self.base_model.model = nn.Module()
        self.base_model.model.model = nn.Module()
        self.base_model.model.model.visual = nn.Module()
        self.base_model.model.model.visual.merger = nn.Linear(2, 2)
        self.base_model.model.model.visual.blocks = nn.ModuleList(
            [nn.Linear(2, 2)]
        )


class FakeBackend:
    model_path = "base-model"
    adapter_path = "adapter-dir"

    def __init__(self, prediction):
        self.model = FakeVisualModel()
        self.prediction = prediction
        self.seen_generation_config = None

    def predict(self, sample, generation_config):
        self.seen_generation_config = generation_config
        return InferenceResult(
            candidates=[self.prediction],
            top5_predictions={},
        )


def _write_test_dataset(tmp_path):
    config = load_experiment_config("configs/1d.yaml", "configs/shared_v3.yaml")
    root = tmp_path / "data"
    root.mkdir()
    config.data.root = str(root)
    (root / "test.jsonl").write_text(
        json.dumps(
            {
                "sample_name": "sample-1",
                "input_text": "input <|extra_0|> and <|extra_1|>",
                "target_text": "<|extra_0|>甲<|extra_1|>乙",
                "image": "images/test/sample-1.jpg",
                "mask_damage_grades": [
                    {"token": "<|extra_0|>", "char_index": 1, "grade": "light"},
                    {
                        "token": "<|extra_1|>",
                        "char_index": 2,
                        "grade": "severe",
                    },
                ],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return config


def _fake_gradcam_writer(**kwargs):
    output_dir = Path(kwargs["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    label = kwargs.get("label", "")
    color = "blue" if label.startswith("PRED") else "yellow"
    overlay_path = output_dir / "overlay.png"
    heatmap_path = output_dir / "heatmap.png"
    Image.new("RGB", (12, 6), color).save(overlay_path)
    Image.new("L", (12, 6), 128).save(heatmap_path)
    metadata = {
        "overlay_path": str(overlay_path),
        "heatmap_path": str(heatmap_path),
        "placeholder_index": kwargs["placeholder_index"],
        "target_module_name": kwargs["target_module_name"],
        "token_positions": [10 + kwargs["placeholder_index"]],
        "token_ids": [100 + kwargs["placeholder_index"]],
        "target_bbox": kwargs.get("target_box"),
    }
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False),
        encoding="utf-8",
    )
    metadata["metadata_path"] = str(metadata_path)
    return metadata


def test_parse_args_rejects_dataset_and_manual_mixed_mode():
    from src.inference import visualize_compare

    with pytest.raises(ValueError, match="dataset mode"):
        visualize_compare.parse_args(
            [
                "--config",
                "configs/3c.yaml",
                "--sample-name",
                "sample-1",
                "--image",
                "image.jpg",
                "--output-dir",
                "out",
            ]
        )


def test_run_comparison_dataset_mode_writes_all_mask_metadata(
    monkeypatch,
    tmp_path,
):
    from src.inference import visualize_compare

    config = _write_test_dataset(tmp_path)
    backend = FakeBackend("<|extra_0|>甲<|extra_1|>丙")
    backend_calls = []

    monkeypatch.setattr(
        visualize_compare,
        "load_experiment_config",
        lambda _config, _shared=None: config,
    )
    monkeypatch.setattr(
        visualize_compare,
        "load_backend",
        lambda _config, *, adapter_path: backend_calls.append(adapter_path)
        or backend,
    )
    monkeypatch.setattr(
        visualize_compare,
        "compute_placeholder_gradcam",
        _fake_gradcam_writer,
    )

    output_dir = tmp_path / "gradcam"
    args = visualize_compare.parse_args(
        [
            "--config",
            "configs/3c.yaml",
            "--shared-config",
            "configs/shared_v313.yaml",
            "--adapter",
            "checkpoints/3C-v313",
            "--sample-name",
            "sample-1",
            "--split",
            "test",
            "--output-dir",
            str(output_dir),
            "--placeholder-indices",
            "0,1",
            "--run-scope",
            "all-mask-merger",
            "--max-new-tokens",
            "9",
        ]
    )

    metadata = visualize_compare.run_comparison(args)

    assert backend_calls == ["checkpoints/3C-v313"]
    assert backend.seen_generation_config["max_new_tokens"] == 9
    assert metadata["prediction_text"] == "<|extra_0|>甲<|extra_1|>丙"
    assert metadata["groundtruth_text"] == "<|extra_0|>甲<|extra_1|>乙"
    assert metadata["sample_name"] == "sample-1"
    assert metadata["split"] == "test"
    assert len(metadata["all_mask_merger"]) == 2
    assert metadata["mask_all_layer"] == []
    assert metadata["failures"] == []
    assert Path(metadata["metadata_path"]).exists()
    assert Path(metadata["all_mask_merger"][0]["compare_path"]).exists()
    assert (
        output_dir
        / "all_mask_merger"
        / "extra_000"
        / "predicted"
        / "overlay.png"
    ).exists()


def test_run_comparison_records_missing_predicted_placeholder_failure(
    monkeypatch,
    tmp_path,
):
    from src.inference import visualize_compare

    config = _write_test_dataset(tmp_path)
    backend = FakeBackend("unused")
    monkeypatch.setattr(
        visualize_compare,
        "load_experiment_config",
        lambda _config, _shared=None: config,
    )
    monkeypatch.setattr(
        visualize_compare,
        "load_backend",
        lambda _config, *, adapter_path: backend,
    )
    monkeypatch.setattr(
        visualize_compare,
        "compute_placeholder_gradcam",
        _fake_gradcam_writer,
    )

    args = visualize_compare.parse_args(
        [
            "--config",
            "configs/3c.yaml",
            "--sample-name",
            "sample-1",
            "--output-dir",
            str(tmp_path / "gradcam"),
            "--placeholder-indices",
            "0,1",
            "--run-scope",
            "all-mask-merger",
            "--predicted-text",
            "<|extra_0|>甲",
        ]
    )

    metadata = visualize_compare.run_comparison(args)

    assert len(metadata["all_mask_merger"]) == 2
    failed = metadata["failures"]
    assert len(failed) == 1
    assert failed[0]["kind"] == "predicted"
    assert failed[0]["placeholder_index"] == 1
    assert metadata["all_mask_merger"][1]["predicted"] is None
    assert metadata["all_mask_merger"][1]["groundtruth"] is not None
    assert metadata["all_mask_merger"][1]["compare_path"] is None
