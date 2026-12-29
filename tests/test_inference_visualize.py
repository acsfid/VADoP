import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from src.inference.core import InferenceResult
from src.inference.visualize import (
    extract_placeholder_fills,
    find_default_merger_module_name,
    find_default_visual_layer_module_names,
    gradcam_from_activation,
    load_target_box_for_placeholder,
    normalize_prediction_text,
    token_heat_to_image_grid,
)


def test_extract_placeholder_fills_supports_both_marker_forms():
    fills = extract_placeholder_fills(
        "<|extra_0|>A<extra_1>𬼘<|extra_2|><|extra_3|>B"
    )

    assert [(fill.index, fill.marker, fill.value) for fill in fills] == [
        (0, "<|extra_0|>", "A"),
        (1, "<extra_1>", "𬼘"),
        (3, "<|extra_3|>", "B"),
    ]


def test_normalize_prediction_text_accepts_supported_prediction_shapes():
    assert normalize_prediction_text(
        InferenceResult(candidates=["first"], top5_predictions={})
    ) == "first"
    assert normalize_prediction_text(["legacy", "second"]) == "legacy"
    assert normalize_prediction_text("plain") == "plain"


def test_gradcam_from_transformer_activation_normalizes_token_heat():
    activation = torch.tensor([[[1.0, 0.0], [0.0, 2.0]]])
    gradient = torch.ones_like(activation)

    heat, kind, shape = gradcam_from_activation(activation, gradient)

    assert kind == "transformer"
    assert shape == [1, 2, 2]
    assert heat.tolist() == pytest.approx([0.0, 1.0])


def test_gradcam_from_cnn_activation_normalizes_spatial_heat():
    activation = torch.tensor(
        [[[[1.0, 2.0], [3.0, 4.0]], [[0.0, 1.0], [0.0, 1.0]]]]
    )
    gradient = torch.ones_like(activation)

    heat, kind, shape = gradcam_from_activation(activation, gradient)

    assert kind == "cnn"
    assert shape == [1, 2, 2, 2]
    assert heat.shape == (2, 2)
    assert float(heat.max()) == pytest.approx(1.0)


def test_token_heat_to_image_grid_uses_merged_image_grid():
    heat = np.arange(4, dtype=np.float32)

    grid, metadata = token_heat_to_image_grid(
        heat,
        image_size=(100, 50),
        image_grid_thw=torch.tensor([[1, 4, 4]]),
    )

    assert grid.shape == (2, 2)
    assert metadata["source"] == "image_grid_thw_merge_2"
    assert metadata["grid_shape"] == [2, 2]


def test_token_heat_to_image_grid_falls_back_to_image_aspect_ratio():
    heat = np.arange(12, dtype=np.float32)

    grid, metadata = token_heat_to_image_grid(
        heat,
        image_size=(120, 40),
        image_grid_thw=None,
    )

    assert grid.shape == (2, 6)
    assert metadata["source"] == "aspect_ratio_fallback"


def test_load_target_box_for_placeholder_maps_damaged_chars(tmp_path):
    path = tmp_path / "boxes.json"
    path.write_text(
        json.dumps(
            {
                "name": "sample-1",
                "chars": [
                    {"grade": None, "bbox": {"x": 0, "y": 0, "w": 1, "h": 1}},
                    {
                        "grade": "light",
                        "bbox": {"x": 1, "y": 2, "w": 3, "h": 4},
                    },
                    {"grade": "severe", "bbox": [5, 6, 7, 8]},
                ],
            }
        ),
        encoding="utf-8",
    )

    first_box, first_entry = load_target_box_for_placeholder(
        path,
        sample_name="sample-1",
        placeholder_index=0,
    )
    second_box, second_entry = load_target_box_for_placeholder(
        path,
        sample_name="sample-1",
        placeholder_index=1,
    )

    assert first_box == [1.0, 2.0, 4.0, 6.0]
    assert first_entry["grade"] == "light"
    assert second_box == [5.0, 6.0, 7.0, 8.0]
    assert second_entry["grade"] == "severe"


def test_default_visual_module_discovery_finds_blocks_and_merger():
    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.base_model = nn.Module()
            self.base_model.model = nn.Module()
            self.base_model.model.model = nn.Module()
            self.base_model.model.model.visual = nn.Module()
            self.base_model.model.model.visual.merger = nn.Linear(2, 2)
            self.base_model.model.model.visual.blocks = nn.ModuleList(
                [nn.Linear(2, 2), nn.Linear(2, 2)]
            )

    model = FakeModel()
    merger_name = find_default_merger_module_name(model)
    layer_names = find_default_visual_layer_module_names(
        model,
        merger_module_name=merger_name,
    )

    assert merger_name == "base_model.model.model.visual.merger"
    assert "base_model.model.model.visual.blocks.0" in layer_names
    assert "base_model.model.model.visual.blocks.1" in layer_names
    assert layer_names[-1] == merger_name
