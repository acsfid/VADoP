import json
from pathlib import Path

from src.reports import qwen3_vl_architecture as report


class FakeConfig:
    def __init__(self, payload):
        self.payload = payload

    def to_dict(self):
        return self.payload


def test_default_model_ids_resolve_to_qwen3_vl_instruct_models():
    assert [
        report.model_id_for_size(size)
        for size in report.DEFAULT_MODEL_SIZES
    ] == [
        "Qwen/Qwen3-VL-2B-Instruct",
        "Qwen/Qwen3-VL-4B-Instruct",
        "Qwen/Qwen3-VL-8B-Instruct",
    ]


def test_architecture_payload_has_stable_sections_with_missing_optional_fields():
    config = FakeConfig(
        {
            "architectures": ["Qwen3VLForConditionalGeneration"],
            "model_type": "qwen3_vl",
            "text_config": {
                "hidden_size": 2048,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "vocab_size": 151936,
            },
            "vision_config": {
                "hidden_size": 1280,
                "depth": 32,
                "deepstack_visual_indexes": [8, 16, 24],
                "patch_size": 14,
            },
        }
    )

    payload = report.architecture_payload(
        config=config,
        model_id="Qwen/Qwen3-VL-2B-Instruct",
        size_label="2B",
    )

    assert payload["model_id"] == "Qwen/Qwen3-VL-2B-Instruct"
    assert payload["size_label"] == "2B"
    assert payload["architectures"] == ["Qwen3VLForConditionalGeneration"]
    assert payload["model_type"] == "qwen3_vl"
    assert set(payload["text_config"]) == set(report.TEXT_CONFIG_KEYS)
    assert set(payload["vision_config"]) == set(report.VISION_CONFIG_KEYS)
    assert payload["text_config"]["hidden_size"] == 2048
    assert payload["text_config"]["num_key_value_heads"] is None
    assert payload["vision_config"]["hidden_size"] == 1280
    assert payload["vision_config"]["window_size"] is None
    assert payload["multimodal"]["patch_size"] == 14
    assert payload["multimodal"]["deepstack_visual_indexes"] == [8, 16, 24]
    assert set(payload["layer_order"]) == {
        "top_level",
        "vision_tower",
        "text_tower",
    }
    assert payload["layer_order"]["top_level"][0]["name"] == (
        "conditional_generation_wrapper"
    )
    assert payload["layer_order"]["top_level"][-1]["name"] == "lm_head"
    vision_blocks = payload["layer_order"]["vision_tower"][2]
    assert vision_blocks["name"] == "vision_blocks"
    assert vision_blocks["repeat"] == 32
    assert vision_blocks["dimensions"]["hidden"] == 1280
    assert vision_blocks["dimensions"]["head_dim"] is None
    text_blocks = payload["layer_order"]["text_tower"][2]
    assert text_blocks["name"] == "decoder_blocks"
    assert text_blocks["repeat"] == 28
    assert text_blocks["dimensions"]["hidden"] == 2048
    assert text_blocks["dimensions"]["gqa_groups"] is None
    assert payload["layer_order"]["text_tower"][3]["dimensions"][
        "insert_after_layer_count"
    ] == 3
    assert payload["raw_selected"]["text_config"] == {
        "hidden_size": 2048,
        "num_hidden_layers": 28,
        "num_attention_heads": 16,
        "vocab_size": 151936,
    }
    assert payload["raw_selected"]["vision_config"] == {
        "hidden_size": 1280,
        "depth": 32,
        "deepstack_visual_indexes": [8, 16, 24],
        "patch_size": 14,
    }


def test_build_report_uses_auto_config_without_loading_weights(monkeypatch):
    calls = []

    def fake_from_pretrained(model_id, *, trust_remote_code):
        calls.append((model_id, trust_remote_code))
        return FakeConfig(
            {
                "architectures": ["Qwen3VLForConditionalGeneration"],
                "model_type": "qwen3_vl",
                "text_config": {"hidden_size": 2048},
                "vision_config": {"hidden_size": 1280},
            }
        )

    monkeypatch.setattr(
        report.AutoConfig,
        "from_pretrained",
        fake_from_pretrained,
    )

    payload = report.build_report(sizes=["2B", "8B"], trust_remote_code=False)

    assert calls == [
        ("Qwen/Qwen3-VL-2B-Instruct", False),
        ("Qwen/Qwen3-VL-8B-Instruct", False),
    ]
    assert payload["source"] == "huggingface"
    assert payload["source_mode"] == "hf"
    assert payload["mode"] == "architecture_metadata"
    assert payload["metadata_only"] is True
    assert "source_metadata" in payload
    assert payload["source_metadata"]["public_sources"]["qwen_readme"].endswith(
        "Qwen3-VL"
    )
    assert [model["size_label"] for model in payload["models"]] == ["2B", "8B"]


def test_render_markdown_contains_sections_tables_and_citation_anchors():
    payload = {
        "generated_at": "2026-06-10T00:00:00+00:00",
        "source_metadata": {
            "transformers_version": "4.57.6",
            "citations": [
                {
                    "key": target["key"],
                    "label": target["label"],
                    "local_path": "/tmp/source.py",
                    "line": 10,
                    "public_url": "https://example.test/source.py#L10",
                }
                for target in report.SOURCE_TARGETS
            ],
        },
        "models": [
            report.architecture_payload(
                config=FakeConfig(
                    {
                        "architectures": ["Qwen3VLForConditionalGeneration"],
                        "model_type": "qwen3_vl",
                        "image_token_id": 151655,
                        "video_token_id": 151656,
                        "vision_start_token_id": 151652,
                        "vision_end_token_id": 151653,
                        "text_config": {
                            "hidden_size": 2048,
                            "num_hidden_layers": 28,
                            "num_attention_heads": 16,
                            "num_key_value_heads": 8,
                            "intermediate_size": 6144,
                            "vocab_size": 151936,
                            "max_position_embeddings": 262144,
                            "rope_theta": 5000000,
                            "rope_scaling": {
                                "mrope_interleaved": True,
                                "mrope_section": [24, 20, 20],
                            },
                        },
                        "vision_config": {
                            "hidden_size": 1024,
                            "depth": 24,
                            "num_heads": 16,
                            "intermediate_size": 4096,
                            "patch_size": 16,
                            "temporal_patch_size": 2,
                            "spatial_merge_size": 2,
                            "out_hidden_size": 2048,
                            "deepstack_visual_indexes": [5, 11, 17],
                        },
                    }
                ),
                model_id="Qwen/Qwen3-VL-2B-Instruct",
                size_label="2B",
            )
        ],
    }

    markdown = report.render_markdown(payload)

    assert "# Qwen3-VL Dense Instruct Architecture Report" in markdown
    assert "## Text Tower Dimensions" in markdown
    assert "## Vision Tower Dimensions" in markdown
    assert "## Layer Order And Dimensions" in markdown
    assert "### Top-Level Multimodal Flow" in markdown
    assert "### Vision Tower Layer Order" in markdown
    assert "### Text Tower Layer Order" in markdown
    assert "## Multimodal Bridge" in markdown
    assert "## Implementation Citations" in markdown
    assert "Qwen/Qwen3-VL-2B-Instruct" in markdown
    assert "| Model | Hidden | Layers | Attn heads |" in markdown
    assert "patch_embedding" in markdown
    assert "vision_blocks" in markdown
    assert "decoder_blocks" in markdown
    assert "deepstack_insertion" in markdown
    assert "lm_head" in markdown
    assert "vision_patch_merger" in markdown
    assert "conditional_generation" in markdown


def test_cli_writes_valid_json_and_markdown(tmp_path, monkeypatch):
    output_path = tmp_path / "report.json"
    markdown_path = tmp_path / "report.md"

    def fake_build_report(
        *,
        sizes,
        trust_remote_code,
        source_mode,
        cache_dir,
        download_sources,
    ):
        return {
            "generated_at": "2026-06-10T00:00:00+00:00",
            "source": "huggingface",
            "source_mode": source_mode,
            "cache_dir": cache_dir,
            "download_sources": download_sources,
            "mode": "architecture_metadata",
            "models": [
                {
                    "model_id": report.model_id_for_size(size),
                    "size_label": size,
                    "trust_remote_code": trust_remote_code,
                }
                for size in sizes
            ],
        }

    monkeypatch.setattr(report, "build_report", fake_build_report)
    monkeypatch.setattr(
        report,
        "render_markdown",
        lambda _payload: "# Qwen3-VL Dense Instruct Architecture Report",
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "qwen3_vl_architecture",
            "--models",
            "2B",
            "4B",
            "--output",
            str(output_path),
            "--markdown-output",
            str(markdown_path),
            "--no-trust-remote-code",
            "--source-mode",
            "local",
            "--cache-dir",
            str(tmp_path / "hf-cache"),
        ],
    )

    report.main()

    loaded = json.loads(Path(output_path).read_text(encoding="utf-8"))
    assert loaded["mode"] == "architecture_metadata"
    assert loaded["source_mode"] == "local"
    assert loaded["cache_dir"] == str(tmp_path / "hf-cache")
    assert [model["model_id"] for model in loaded["models"]] == [
        "Qwen/Qwen3-VL-2B-Instruct",
        "Qwen/Qwen3-VL-4B-Instruct",
    ]
    assert [model["trust_remote_code"] for model in loaded["models"]] == [
        False,
        False,
    ]
    assert "# Qwen3-VL Dense Instruct Architecture Report" in (
        Path(markdown_path).read_text(encoding="utf-8")
    )
