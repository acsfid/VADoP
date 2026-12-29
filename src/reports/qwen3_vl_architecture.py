"""Report Qwen3-VL architecture metadata from Hugging Face configs."""

from __future__ import annotations

import argparse
import inspect
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transformers import AutoConfig
import transformers

DEFAULT_MODEL_SIZES = ("2B", "4B", "8B")
MODEL_ID_TEMPLATE = "Qwen/Qwen3-VL-{size}-Instruct"

TEXT_CONFIG_KEYS = (
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "intermediate_size",
    "vocab_size",
    "max_position_embeddings",
    "max_window_layers",
    "sliding_window",
    "rope_scaling",
    "rope_theta",
    "torch_dtype",
    "dtype",
)
VISION_CONFIG_KEYS = (
    "hidden_size",
    "depth",
    "num_hidden_layers",
    "num_attention_heads",
    "num_heads",
    "intermediate_size",
    "patch_size",
    "temporal_patch_size",
    "spatial_merge_size",
    "window_size",
    "fullatt_block_indexes",
    "deepstack_visual_indexes",
    "out_hidden_size",
    "tokens_per_second",
    "image_token_id",
    "video_token_id",
)
TOP_LEVEL_RAW_KEYS = (
    "architectures",
    "model_type",
    "vision_start_token_id",
    "vision_end_token_id",
    "vision_token_id",
    "image_token_id",
    "video_token_id",
)
METADATA_ALLOW_PATTERNS = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
)
PUBLIC_SOURCES = {
    "transformers_docs": (
        "https://huggingface.co/docs/transformers/en/model_doc/qwen3_vl"
    ),
    "transformers_modeling": (
        "https://github.com/huggingface/transformers/blob/main/"
        "src/transformers/models/qwen3_vl/modeling_qwen3_vl.py"
    ),
    "transformers_configuration": (
        "https://github.com/huggingface/transformers/blob/main/"
        "src/transformers/models/qwen3_vl/configuration_qwen3_vl.py"
    ),
    "qwen_readme": "https://github.com/QwenLM/Qwen3-VL",
}
SOURCE_TARGETS = (
    {
        "key": "vision_config",
        "file": "configuration",
        "pattern": r"^class Qwen3VLVisionConfig\b",
        "label": "vision configuration class",
    },
    {
        "key": "text_config",
        "file": "configuration",
        "pattern": r"^class Qwen3VLTextConfig\b",
        "label": "text configuration class",
    },
    {
        "key": "model_config",
        "file": "configuration",
        "pattern": r"^class Qwen3VLConfig\b",
        "label": "top-level multimodal configuration class",
    },
    {
        "key": "mrope_validation",
        "file": "configuration",
        "pattern": r"rope_config_validation\(.*mrope_section",
        "label": "MRoPE configuration validation",
    },
    {
        "key": "vision_mlp",
        "file": "modeling",
        "pattern": r"^class Qwen3VLVisionMLP\b",
        "label": "vision MLP block",
    },
    {
        "key": "vision_patch_embed",
        "file": "modeling",
        "pattern": r"^class Qwen3VLVisionPatchEmbed\b",
        "label": "vision patch embedding",
    },
    {
        "key": "vision_rotary",
        "file": "modeling",
        "pattern": r"^class Qwen3VLVisionRotaryEmbedding\b",
        "label": "vision rotary embedding",
    },
    {
        "key": "vision_patch_merger",
        "file": "modeling",
        "pattern": r"^class Qwen3VLVisionPatchMerger\b",
        "label": "vision patch merger/projector",
    },
    {
        "key": "vision_attention",
        "file": "modeling",
        "pattern": r"^class Qwen3VLVisionAttention\b",
        "label": "vision self-attention",
    },
    {
        "key": "vision_block",
        "file": "modeling",
        "pattern": r"^class Qwen3VLVisionBlock\b",
        "label": "vision transformer block",
    },
    {
        "key": "text_rotary",
        "file": "modeling",
        "pattern": r"^class Qwen3VLTextRotaryEmbedding\b",
        "label": "text MRoPE rotary embedding",
    },
    {
        "key": "text_attention",
        "file": "modeling",
        "pattern": r"^class Qwen3VLTextAttention\b",
        "label": "text grouped-query attention",
    },
    {
        "key": "text_mlp",
        "file": "modeling",
        "pattern": r"^class Qwen3VLTextMLP\b",
        "label": "text MLP block",
    },
    {
        "key": "text_decoder_layer",
        "file": "modeling",
        "pattern": r"^class Qwen3VLTextDecoderLayer\b",
        "label": "text decoder layer",
    },
    {
        "key": "vision_model",
        "file": "modeling",
        "pattern": r"^class Qwen3VLVisionModel\b",
        "label": "vision tower",
    },
    {
        "key": "vision_deepstack_setup",
        "file": "modeling",
        "pattern": r"self\.deepstack_visual_indexes =",
        "label": "DeepStack vision feature extraction setup",
    },
    {
        "key": "vision_deepstack_forward",
        "file": "modeling",
        "pattern": r"if layer_num in self\.deepstack_visual_indexes:",
        "label": "DeepStack vision feature capture",
    },
    {
        "key": "text_model",
        "file": "modeling",
        "pattern": r"^class Qwen3VLTextModel\b",
        "label": "text decoder tower",
    },
    {
        "key": "text_deepstack_process",
        "file": "modeling",
        "pattern": r"def _deepstack_process\b",
        "label": "DeepStack insertion into text hidden states",
    },
    {
        "key": "model",
        "file": "modeling",
        "pattern": r"^class Qwen3VLModel\b",
        "label": "multimodal model",
    },
    {
        "key": "image_features",
        "file": "modeling",
        "pattern": r"def get_image_features\b",
        "label": "image feature encoding",
    },
    {
        "key": "video_features",
        "file": "modeling",
        "pattern": r"def get_video_features\b",
        "label": "video feature encoding",
    },
    {
        "key": "conditional_generation",
        "file": "modeling",
        "pattern": r"^class Qwen3VLForConditionalGeneration\b",
        "label": "conditional generation wrapper",
    },
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON path. Defaults to stdout.",
    )
    parser.add_argument(
        "--markdown-output",
        default=None,
        help="Output Markdown path. Omitted by default.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODEL_SIZES),
        choices=DEFAULT_MODEL_SIZES,
        help="Qwen3-VL model sizes to report. Defaults to 2B 4B 8B.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pass trust_remote_code to AutoConfig. Enabled by default.",
    )
    parser.add_argument(
        "--source-mode",
        choices=("hf", "local"),
        default="hf",
        help=(
            "Load configs from Hugging Face or from the local HF cache. "
            "Both modes load config metadata only."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional Hugging Face cache directory for configs/metadata.",
    )
    parser.add_argument(
        "--download-sources",
        action="store_true",
        help=(
            "Download config/tokenizer/processor metadata only into cache-dir "
            "before building the report. Model weights are excluded."
        ),
    )
    return parser.parse_args()


def model_id_for_size(size_label: str) -> str:
    return MODEL_ID_TEMPLATE.format(size=size_label)


def _config_to_dict(config: Any) -> dict[str, Any]:
    if config is None:
        return {}
    to_dict = getattr(config, "to_dict", None)
    if callable(to_dict):
        value = to_dict()
        return value if isinstance(value, dict) else {}
    if isinstance(config, dict):
        return dict(config)
    return {
        key: value
        for key, value in vars(config).items()
        if not key.startswith("_")
    }


def _nested_config(config: Any, config_dict: dict[str, Any], key: str) -> Any:
    value = getattr(config, key, None)
    if value is not None:
        return value
    return config_dict.get(key)


def _selected(config_dict: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: config_dict[key] for key in keys if key in config_dict}


def _section(config_dict: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: config_dict.get(key) for key in keys}


def _safe_div(numerator: Any, denominator: Any) -> int | None:
    if not isinstance(numerator, int) or not isinstance(denominator, int):
        return None
    if denominator == 0:
        return None
    return numerator // denominator


def _linear_dim(input_size: Any, output_size: Any) -> str | None:
    if input_size is None or output_size is None:
        return None
    return f"{input_size} -> {output_size}"


def _vision_patch_volume(vision_config: dict[str, Any]) -> int | None:
    in_channels = vision_config.get("in_channels", 3)
    temporal_patch = vision_config.get("temporal_patch_size")
    patch_size = vision_config.get("patch_size")
    if not all(
        isinstance(value, int)
        for value in (in_channels, temporal_patch, patch_size)
    ):
        return None
    return in_channels * temporal_patch * patch_size * patch_size


def _build_layer_order(
    *,
    text_config: dict[str, Any],
    vision_config: dict[str, Any],
) -> dict[str, Any]:
    text_hidden = text_config.get("hidden_size")
    text_layers = text_config.get("num_hidden_layers")
    text_heads = text_config.get("num_attention_heads")
    text_kv_heads = text_config.get("num_key_value_heads")
    text_head_dim = text_config.get("head_dim") or _safe_div(
        text_hidden,
        text_heads,
    )
    text_intermediate = text_config.get("intermediate_size")
    vocab_size = text_config.get("vocab_size")

    vision_hidden = vision_config.get("hidden_size")
    vision_depth = vision_config.get("depth") or vision_config.get(
        "num_hidden_layers"
    )
    vision_heads = vision_config.get("num_heads") or vision_config.get(
        "num_attention_heads"
    )
    vision_head_dim = _safe_div(vision_hidden, vision_heads)
    vision_intermediate = vision_config.get("intermediate_size")
    vision_out = vision_config.get("out_hidden_size")
    merge_size = vision_config.get("spatial_merge_size")
    deepstack_indexes = vision_config.get("deepstack_visual_indexes") or []
    if not isinstance(deepstack_indexes, list):
        deepstack_indexes = []
    merged_hidden = (
        vision_hidden * merge_size * merge_size
        if isinstance(vision_hidden, int) and isinstance(merge_size, int)
        else None
    )

    return {
        "top_level": [
            {
                "order": 1,
                "name": "conditional_generation_wrapper",
                "class": "Qwen3VLForConditionalGeneration",
                "citation_key": "conditional_generation",
                "operation": "Calls Qwen3VLModel, then projects hidden states to logits.",
                "input": "input_ids or inputs_embeds plus optional image/video pixels",
                "output": "logits",
                "dimensions": {
                    "hidden_to_vocab": _linear_dim(text_hidden, vocab_size),
                },
            },
            {
                "order": 2,
                "name": "multimodal_model",
                "class": "Qwen3VLModel",
                "citation_key": "model",
                "operation": "Builds text embeddings, encodes visual inputs, replaces visual token embeddings, and calls the text tower.",
                "input": "tokens and optional pixel_values/pixel_values_videos",
                "output": "last_hidden_state",
                "dimensions": {
                    "text_hidden": text_hidden,
                    "vision_output_hidden": vision_out,
                },
            },
            {
                "order": 3,
                "name": "vision_feature_extraction",
                "class": "Qwen3VLVisionModel",
                "citation_key": "vision_model",
                "operation": "Shared image/video visual tower returns final visual embeddings plus DeepStack features.",
                "input": "pixel patches with grid_thw",
                "output": "visual embeddings and DeepStack embeddings",
                "dimensions": {
                    "vision_hidden": vision_hidden,
                    "vision_output_hidden": vision_out,
                    "deepstack_feature_count": len(deepstack_indexes),
                },
            },
            {
                "order": 4,
                "name": "visual_token_replacement",
                "class": "Qwen3VLModel.forward",
                "citation_key": "model",
                "operation": "Masked-scatter visual embeddings into image/video token positions.",
                "input": "text embeddings and visual embeddings",
                "output": "multimodal input embeddings",
                "dimensions": {
                    "embedding_width": text_hidden,
                },
            },
            {
                "order": 5,
                "name": "text_decoder",
                "class": "Qwen3VLTextModel",
                "citation_key": "text_model",
                "operation": "Runs the causal decoder and injects DeepStack visual features into early hidden states.",
                "input": "multimodal input embeddings",
                "output": "normalized hidden states",
                "dimensions": {
                    "hidden": text_hidden,
                    "layers": text_layers,
                },
            },
            {
                "order": 6,
                "name": "lm_head",
                "class": "torch.nn.Linear",
                "citation_key": "conditional_generation",
                "operation": "Projects decoder hidden states to vocabulary logits.",
                "input": "decoder hidden states",
                "output": "token logits",
                "dimensions": {
                    "projection": _linear_dim(text_hidden, vocab_size),
                },
            },
        ],
        "vision_tower": [
            {
                "order": 1,
                "name": "patch_embedding",
                "class": "Qwen3VLVisionPatchEmbed",
                "citation_key": "vision_patch_embed",
                "operation": "3D convolution over temporal-spatial patches.",
                "dimensions": {
                    "patch_volume": _vision_patch_volume(vision_config),
                    "projection": _linear_dim(
                        _vision_patch_volume(vision_config),
                        vision_hidden,
                    ),
                    "output_width": vision_hidden,
                },
            },
            {
                "order": 2,
                "name": "position_embeddings",
                "class": "Embedding and Qwen3VLVisionRotaryEmbedding",
                "citation_key": "vision_rotary",
                "operation": "Adds interpolated absolute position embeddings and prepares rotary position embeddings for attention.",
                "dimensions": {
                    "absolute_embedding_width": vision_hidden,
                    "rotary_head_dim": _safe_div(vision_head_dim, 2),
                },
            },
            {
                "order": 3,
                "name": "vision_blocks",
                "class": "Qwen3VLVisionBlock",
                "citation_key": "vision_block",
                "operation": "Repeated pre-norm self-attention and MLP residual blocks.",
                "repeat": vision_depth,
                "dimensions": {
                    "hidden": vision_hidden,
                    "heads": vision_heads,
                    "head_dim": vision_head_dim,
                    "qkv_projection": _linear_dim(
                        vision_hidden,
                        vision_hidden * 3
                        if isinstance(vision_hidden, int)
                        else None,
                    ),
                    "attention_output_projection": _linear_dim(
                        vision_hidden,
                        vision_hidden,
                    ),
                    "mlp_fc1": _linear_dim(vision_hidden, vision_intermediate),
                    "mlp_fc2": _linear_dim(vision_intermediate, vision_hidden),
                    "norm": "LayerNorm(eps=1e-6)",
                },
            },
            {
                "order": 4,
                "name": "deepstack_taps",
                "class": "Qwen3VLVisionModel.forward",
                "citation_key": "vision_deepstack_forward",
                "operation": "Captures configured intermediate vision block outputs and projects them for text-layer insertion.",
                "dimensions": {
                    "indexes": deepstack_indexes,
                    "feature_count": len(deepstack_indexes),
                    "feature_width": vision_out,
                },
            },
            {
                "order": 5,
                "name": "patch_merger",
                "class": "Qwen3VLVisionPatchMerger",
                "citation_key": "vision_patch_merger",
                "operation": "Merges spatial groups and projects final visual tokens to the text hidden width.",
                "dimensions": {
                    "merged_hidden": merged_hidden,
                    "fc1": _linear_dim(merged_hidden, merged_hidden),
                    "fc2": _linear_dim(merged_hidden, vision_out),
                    "output_width": vision_out,
                },
            },
            {
                "order": 6,
                "name": "deepstack_patch_mergers",
                "class": "Qwen3VLVisionPatchMerger",
                "citation_key": "vision_deepstack_setup",
                "operation": "One post-shuffle-norm merger per configured DeepStack tap.",
                "repeat": len(deepstack_indexes),
                "dimensions": {
                    "merged_hidden": merged_hidden,
                    "output_width": vision_out,
                },
            },
        ],
        "text_tower": [
            {
                "order": 1,
                "name": "token_embedding",
                "class": "torch.nn.Embedding",
                "citation_key": "text_model",
                "operation": "Maps token IDs to decoder hidden states.",
                "dimensions": {
                    "embedding": _linear_dim(vocab_size, text_hidden),
                    "vocab_size": vocab_size,
                    "hidden": text_hidden,
                },
            },
            {
                "order": 2,
                "name": "mrope",
                "class": "Qwen3VLTextRotaryEmbedding",
                "citation_key": "text_rotary",
                "operation": "Builds multimodal rotary embeddings shared across decoder layers.",
                "dimensions": {
                    "head_dim": text_head_dim,
                    "rope_theta": text_config.get("rope_theta"),
                    "rope_scaling": text_config.get("rope_scaling"),
                },
            },
            {
                "order": 3,
                "name": "decoder_blocks",
                "class": "Qwen3VLTextDecoderLayer",
                "citation_key": "text_decoder_layer",
                "operation": "Repeated pre-norm grouped-query self-attention and gated MLP residual blocks.",
                "repeat": text_layers,
                "dimensions": {
                    "hidden": text_hidden,
                    "attention_heads": text_heads,
                    "kv_heads": text_kv_heads,
                    "head_dim": text_head_dim,
                    "gqa_groups": _safe_div(text_heads, text_kv_heads),
                    "q_proj": _linear_dim(
                        text_hidden,
                        text_heads * text_head_dim
                        if isinstance(text_heads, int)
                        and isinstance(text_head_dim, int)
                        else None,
                    ),
                    "k_proj": _linear_dim(
                        text_hidden,
                        text_kv_heads * text_head_dim
                        if isinstance(text_kv_heads, int)
                        and isinstance(text_head_dim, int)
                        else None,
                    ),
                    "v_proj": _linear_dim(
                        text_hidden,
                        text_kv_heads * text_head_dim
                        if isinstance(text_kv_heads, int)
                        and isinstance(text_head_dim, int)
                        else None,
                    ),
                    "o_proj": _linear_dim(
                        text_heads * text_head_dim
                        if isinstance(text_heads, int)
                        and isinstance(text_head_dim, int)
                        else None,
                        text_hidden,
                    ),
                    "mlp_gate": _linear_dim(text_hidden, text_intermediate),
                    "mlp_up": _linear_dim(text_hidden, text_intermediate),
                    "mlp_down": _linear_dim(text_intermediate, text_hidden),
                    "norm": "Qwen3VLTextRMSNorm",
                },
            },
            {
                "order": 4,
                "name": "deepstack_insertion",
                "class": "Qwen3VLTextModel._deepstack_process",
                "citation_key": "text_deepstack_process",
                "operation": "Adds DeepStack visual embeddings to visual-token hidden states after the earliest decoder layers.",
                "dimensions": {
                    "insert_after_layer_count": len(deepstack_indexes),
                    "visual_feature_width": vision_out,
                    "hidden": text_hidden,
                },
            },
            {
                "order": 5,
                "name": "final_norm",
                "class": "Qwen3VLTextRMSNorm",
                "citation_key": "text_model",
                "operation": "Normalizes the final decoder hidden states.",
                "dimensions": {
                    "hidden": text_hidden,
                    "eps": text_config.get("rms_norm_eps"),
                },
            },
            {
                "order": 6,
                "name": "lm_projection",
                "class": "torch.nn.Linear",
                "citation_key": "conditional_generation",
                "operation": "Projects hidden states to vocabulary logits.",
                "dimensions": {
                    "projection": _linear_dim(text_hidden, vocab_size),
                },
            },
        ],
    }


def _line_for_pattern(path: Path, pattern: str) -> int | None:
    regex = re.compile(pattern)
    try:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if regex.search(line):
                    return line_number
    except OSError:
        return None
    return None


def _module_file(module_name: str) -> Path | None:
    try:
        module = __import__(module_name, fromlist=["__name__"])
    except Exception:
        return None
    source = inspect.getsourcefile(module)
    return Path(source) if source else None


def source_locations() -> dict[str, Any]:
    config_path = _module_file(
        "transformers.models.qwen3_vl.configuration_qwen3_vl"
    )
    modeling_path = _module_file(
        "transformers.models.qwen3_vl.modeling_qwen3_vl"
    )
    paths = {
        "configuration": config_path,
        "modeling": modeling_path,
    }

    citations = []
    for target in SOURCE_TARGETS:
        path = paths[target["file"]]
        line = _line_for_pattern(path, target["pattern"]) if path else None
        public_url = PUBLIC_SOURCES[
            "transformers_configuration"
            if target["file"] == "configuration"
            else "transformers_modeling"
        ]
        citations.append(
            {
                "key": target["key"],
                "label": target["label"],
                "local_path": str(path) if path else None,
                "line": line,
                "public_url": f"{public_url}#L{line}" if line else public_url,
            }
        )

    return {
        "transformers_version": transformers.__version__,
        "public_sources": PUBLIC_SOURCES,
        "local_files": {
            key: str(path) if path else None for key, path in paths.items()
        },
        "citations": citations,
    }


def _text_config_dict(config: Any, config_dict: dict[str, Any]) -> dict[str, Any]:
    text_config = _nested_config(config, config_dict, "text_config")
    if text_config is None:
        text_config = _nested_config(config, config_dict, "llm_config")
    if text_config is None:
        return config_dict
    return _config_to_dict(text_config)


def _vision_config_dict(config: Any, config_dict: dict[str, Any]) -> dict[str, Any]:
    vision_config = _nested_config(config, config_dict, "vision_config")
    if vision_config is None:
        vision_config = _nested_config(config, config_dict, "visual_config")
    return _config_to_dict(vision_config)


def architecture_payload(
    *,
    config: Any,
    model_id: str,
    size_label: str,
) -> dict[str, Any]:
    config_dict = _config_to_dict(config)
    text_config = _text_config_dict(config, config_dict)
    vision_config = _vision_config_dict(config, config_dict)

    return {
        "model_id": model_id,
        "size_label": size_label,
        "config_url": f"https://huggingface.co/{model_id}/raw/main/config.json",
        "architectures": config_dict.get("architectures", []),
        "model_type": config_dict.get("model_type"),
        "text_config": _section(text_config, TEXT_CONFIG_KEYS),
        "vision_config": _section(vision_config, VISION_CONFIG_KEYS),
        "multimodal": {
            "image_token_id": config_dict.get("image_token_id"),
            "video_token_id": config_dict.get("video_token_id"),
            "vision_start_token_id": config_dict.get("vision_start_token_id"),
            "vision_end_token_id": config_dict.get("vision_end_token_id"),
            "vision_output_hidden_size": vision_config.get("out_hidden_size"),
            "text_hidden_size": text_config.get("hidden_size"),
            "deepstack_visual_indexes": vision_config.get(
                "deepstack_visual_indexes"
            ),
            "spatial_merge_size": vision_config.get("spatial_merge_size"),
            "patch_size": vision_config.get("patch_size"),
            "temporal_patch_size": vision_config.get("temporal_patch_size"),
        },
        "layer_order": _build_layer_order(
            text_config=text_config,
            vision_config=vision_config,
        ),
        "raw_selected": {
            "top_level": _selected(config_dict, TOP_LEVEL_RAW_KEYS),
            "text_config": _selected(text_config, TEXT_CONFIG_KEYS),
            "vision_config": _selected(vision_config, VISION_CONFIG_KEYS),
        },
    }


def download_metadata_sources(
    *,
    sizes: list[str],
    cache_dir: str | Path | None,
) -> list[str]:
    from huggingface_hub import snapshot_download

    downloaded = []
    for size_label in sizes:
        model_id = model_id_for_size(size_label)
        path = snapshot_download(
            repo_id=model_id,
            repo_type="model",
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            allow_patterns=list(METADATA_ALLOW_PATTERNS),
            ignore_patterns=["*.safetensors", "*.bin", "*.gguf", "*.pt"],
        )
        downloaded.append(path)
    return downloaded


def build_report(
    *,
    sizes: list[str],
    trust_remote_code: bool = True,
    source_mode: str = "hf",
    cache_dir: str | Path | None = None,
    download_sources: bool = False,
) -> dict[str, Any]:
    downloaded_sources = []
    if download_sources:
        downloaded_sources = download_metadata_sources(
            sizes=sizes,
            cache_dir=cache_dir,
        )

    models = []
    for size_label in sizes:
        model_id = model_id_for_size(size_label)
        load_kwargs: dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
        }
        if cache_dir is not None:
            load_kwargs["cache_dir"] = str(cache_dir)
        if source_mode == "local":
            load_kwargs["local_files_only"] = True
        config = AutoConfig.from_pretrained(
            model_id,
            **load_kwargs,
        )
        models.append(
            architecture_payload(
                config=config,
                model_id=model_id,
                size_label=size_label,
            )
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "huggingface",
        "source_mode": source_mode,
        "mode": "architecture_metadata",
        "downloaded_sources": downloaded_sources,
        "metadata_only": True,
        "source_metadata": source_locations(),
        "models": models,
    }


def write_report(report: dict[str, Any], output_path: str | Path | None) -> None:
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if output_path is None:
        print(payload)
        return

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload + "\n", encoding="utf-8")


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (dict, list, tuple)):
        return f"`{json.dumps(value, ensure_ascii=False, sort_keys=True)}`"
    return str(value)


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(value) for value in row) + " |")
    return lines


def _citation_map(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        citation["key"]: citation
        for citation in report["source_metadata"]["citations"]
    }


def _compact_dimensions(dimensions: dict[str, Any]) -> str:
    parts = []
    for key, value in dimensions.items():
        if value is None:
            continue
        parts.append(f"{key}={_fmt(value)}")
    return ", ".join(parts) if parts else "n/a"


def _layer_order_rows(
    model: dict[str, Any],
    section: str,
) -> list[list[Any]]:
    return [
        [
            model["size_label"],
            stage["order"],
            stage["name"],
            stage.get("class"),
            stage.get("repeat", 1),
            stage.get("citation_key"),
            _compact_dimensions(stage.get("dimensions", {})),
        ]
        for stage in model["layer_order"][section]
    ]


def render_markdown(report: dict[str, Any]) -> str:
    citations = _citation_map(report)
    models = report["models"]
    lines = [
        "# Qwen3-VL Dense Instruct Architecture Report",
        "",
        f"Generated: `{report['generated_at']}`",
        "",
        "This report covers the dense Qwen3-VL Instruct checkpoints used in "
        "this repository: 2B, 4B, and 8B. It is metadata-only: the script reads "
        "model configs and installed Transformers source locations, and does "
        "not download or load model weights.",
        "",
        "Qwen3-VL is a multimodal vision-language model family. The dense "
        "Instruct checkpoints combine a ViT-style vision tower, DeepStack "
        "visual feature taps, a Qwen3 text decoder, and a conditional "
        "generation wrapper for image/video/text inputs.",
        "",
        "## Model Config Sources",
        "",
    ]
    for model in models:
        lines.append(f"- `{model['model_id']}` config: {model['config_url']}")

    lines.extend(
        [
            "",
            "## Text Tower Dimensions",
            "",
            "The text tower is a causal decoder with grouped-query attention, "
            "RMSNorm, MLP blocks, and Qwen3-VL MRoPE settings. Relevant "
            f"implementation anchors: text config [{citations['text_config']['key']}], "
            f"text attention [{citations['text_attention']['key']}], text MLP "
            f"[{citations['text_mlp']['key']}], decoder layer "
            f"[{citations['text_decoder_layer']['key']}], and MRoPE "
            f"[{citations['text_rotary']['key']}].",
            "",
        ]
    )
    lines.extend(
        _markdown_table(
            [
                "Model",
                "Hidden",
                "Layers",
                "Attn heads",
                "KV heads",
                "MLP",
                "Vocab",
                "Context",
                "RoPE theta",
                "RoPE scaling",
            ],
            [
                [
                    model["size_label"],
                    model["text_config"]["hidden_size"],
                    model["text_config"]["num_hidden_layers"],
                    model["text_config"]["num_attention_heads"],
                    model["text_config"]["num_key_value_heads"],
                    model["text_config"]["intermediate_size"],
                    model["text_config"]["vocab_size"],
                    model["text_config"]["max_position_embeddings"],
                    model["text_config"]["rope_theta"],
                    model["text_config"]["rope_scaling"],
                ]
                for model in models
            ],
        )
    )
    lines.extend(
        [
            "",
            "## Vision Tower Dimensions",
            "",
            "The vision tower embeds spatiotemporal patches, applies vision "
            "transformer blocks, merges visual patches into the language hidden "
            "size, and emits DeepStack features from configured intermediate "
            "layers. Relevant implementation anchors: vision config "
            f"[{citations['vision_config']['key']}], patch embedding "
            f"[{citations['vision_patch_embed']['key']}], patch merger "
            f"[{citations['vision_patch_merger']['key']}], vision attention "
            f"[{citations['vision_attention']['key']}], vision MLP "
            f"[{citations['vision_mlp']['key']}], and DeepStack capture "
            f"[{citations['vision_deepstack_forward']['key']}].",
            "",
        ]
    )
    lines.extend(
        _markdown_table(
            [
                "Model",
                "Vision hidden",
                "Depth",
                "Heads",
                "MLP",
                "Patch",
                "Temporal patch",
                "Merge",
                "Out hidden",
                "DeepStack indexes",
            ],
            [
                [
                    model["size_label"],
                    model["vision_config"]["hidden_size"],
                    model["vision_config"]["depth"],
                    model["vision_config"]["num_heads"],
                    model["vision_config"]["intermediate_size"],
                    model["vision_config"]["patch_size"],
                    model["vision_config"]["temporal_patch_size"],
                    model["vision_config"]["spatial_merge_size"],
                    model["vision_config"]["out_hidden_size"],
                    model["vision_config"]["deepstack_visual_indexes"],
                ]
                for model in models
            ],
        )
    )
    lines.extend(
        [
            "",
            "## Layer Order And Dimensions",
            "",
            "The following tables summarize the execution order and key "
            "dimensions derived from config metadata and the installed "
            "Transformers Qwen3-VL implementation. Repeated transformer blocks "
            "are represented compactly with repeat counts.",
            "",
            "### Top-Level Multimodal Flow",
            "",
        ]
    )
    lines.extend(
        _markdown_table(
            ["Model", "Order", "Stage", "Class", "Repeat", "Anchor", "Dimensions"],
            [
                row
                for model in models
                for row in _layer_order_rows(model, "top_level")
            ],
        )
    )
    lines.extend(
        [
            "",
            "### Vision Tower Layer Order",
            "",
        ]
    )
    lines.extend(
        _markdown_table(
            ["Model", "Order", "Stage", "Class", "Repeat", "Anchor", "Dimensions"],
            [
                row
                for model in models
                for row in _layer_order_rows(model, "vision_tower")
            ],
        )
    )
    lines.extend(
        [
            "",
            "### Text Tower Layer Order",
            "",
        ]
    )
    lines.extend(
        _markdown_table(
            ["Model", "Order", "Stage", "Class", "Repeat", "Anchor", "Dimensions"],
            [
                row
                for model in models
                for row in _layer_order_rows(model, "text_tower")
            ],
        )
    )
    lines.extend(
        [
            "",
            "## Multimodal Bridge",
            "",
            "Image and video inputs are encoded by the shared visual tower, "
            "projected/merged to the text hidden width, then inserted at visual "
            "token positions for the language model. DeepStack visual features "
            "are separately inserted into early text hidden states. Relevant "
            f"implementation anchors: multimodal model [{citations['model']['key']}], "
            f"image features [{citations['image_features']['key']}], video "
            f"features [{citations['video_features']['key']}], text DeepStack "
            f"process [{citations['text_deepstack_process']['key']}], and "
            f"conditional generation [{citations['conditional_generation']['key']}].",
            "",
        ]
    )
    lines.extend(
        _markdown_table(
            [
                "Model",
                "Image token",
                "Video token",
                "Vision start",
                "Vision end",
                "Vision out",
                "Text hidden",
                "DeepStack",
            ],
            [
                [
                    model["size_label"],
                    model["multimodal"]["image_token_id"],
                    model["multimodal"]["video_token_id"],
                    model["multimodal"]["vision_start_token_id"],
                    model["multimodal"]["vision_end_token_id"],
                    model["multimodal"]["vision_output_hidden_size"],
                    model["multimodal"]["text_hidden_size"],
                    model["multimodal"]["deepstack_visual_indexes"],
                ]
                for model in models
            ],
        )
    )
    lines.extend(
        [
            "",
            "## Implementation Citations",
            "",
            f"Transformers version: `{report['source_metadata']['transformers_version']}`",
            "",
        ]
    )
    lines.extend(
        _markdown_table(
            ["Anchor", "Purpose", "Local source", "Public source"],
            [
                [
                    citation["key"],
                    citation["label"],
                    (
                        f"{citation['local_path']}:{citation['line']}"
                        if citation["local_path"] and citation["line"]
                        else citation["local_path"]
                    ),
                    citation["public_url"],
                ]
                for citation in report["source_metadata"]["citations"]
            ],
        )
    )
    lines.extend(
        [
            "",
            "## Public References",
            "",
            f"- Hugging Face Transformers Qwen3-VL docs: "
            f"{PUBLIC_SOURCES['transformers_docs']}",
            f"- Transformers Qwen3-VL modeling source: "
            f"{PUBLIC_SOURCES['transformers_modeling']}",
            f"- Transformers Qwen3-VL configuration source: "
            f"{PUBLIC_SOURCES['transformers_configuration']}",
            f"- QwenLM Qwen3-VL README: {PUBLIC_SOURCES['qwen_readme']}",
            "",
        ]
    )
    return "\n".join(lines)


def write_markdown(report: dict[str, Any], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(report) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = build_report(
        sizes=args.models,
        trust_remote_code=args.trust_remote_code,
        source_mode=args.source_mode,
        cache_dir=args.cache_dir,
        download_sources=args.download_sources,
    )
    write_report(report, args.output)
    if args.markdown_output is not None:
        write_markdown(report, args.markdown_output)


if __name__ == "__main__":
    main()
