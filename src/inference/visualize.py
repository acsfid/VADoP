"""Grad-CAM helpers for VLM inference visualizations."""

from __future__ import annotations

import json
import math
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image, ImageDraw, ImageFilter
import numpy as np
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.config.schema import ExperimentConfig
from src.inference.core import InferenceResult, InferenceSample
from src.utils.messages import flatten_messages_for_language_model

_PLACEHOLDER_PATTERN = re.compile(
    r"<\|extra_(?P<pipe_index>\d+)\|>|<extra_(?P<plain_index>\d+)>"
)
_VISUAL_BLOCK_INDEX_PATTERN = re.compile(r"(?:^|\.)(?:\d+)$")


@dataclass(frozen=True)
class PlaceholderFill:
    """The first restored character after a placeholder marker."""

    index: int
    marker: str
    value: str
    marker_start: int
    marker_end: int
    value_start: int
    value_end: int


@dataclass(frozen=True)
class PlaceholderTarget:
    """Token-level autoregressive target for one placeholder fill."""

    fill: PlaceholderFill
    token_positions: list[int]
    logit_positions: list[int]
    token_ids: list[int]
    continuation_token_indices: list[int]


def load_backend(
    config: ExperimentConfig,
    *,
    adapter_path: str | Path | None,
) -> Any:
    """Load the existing Unsloth/Qwen inference backend."""

    from src.inference.qwen_unsloth import QwenUnslothInferenceBackend

    return QwenUnslothInferenceBackend.from_pretrained(
        config,
        adapter_path=adapter_path,
    )


def configure_backend_for_visualization(backend: Any) -> None:
    """Apply visualization-specific memory settings to a loaded backend."""

    model = getattr(backend, "model", None)
    if model is None:
        return
    model_config = getattr(model, "config", None)
    if model_config is not None and hasattr(model_config, "use_cache"):
        model_config.use_cache = False
    gradient_checkpointing_enable = getattr(
        model,
        "gradient_checkpointing_enable",
        None,
    )
    if callable(gradient_checkpointing_enable):
        try:
            gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            gradient_checkpointing_enable()


def normalize_prediction_text(result: Any) -> str:
    """Return the first candidate from current and legacy prediction shapes."""

    if isinstance(result, InferenceResult):
        return result.candidates[0] if result.candidates else ""
    if isinstance(result, str):
        return result
    candidates = getattr(result, "candidates", None)
    if isinstance(candidates, list):
        return str(candidates[0]) if candidates else ""
    if isinstance(result, list):
        return str(result[0]) if result else ""
    return str(result)


def extract_placeholder_fills(text: str) -> list[PlaceholderFill]:
    """Extract first filled character after each ``extra`` marker."""

    fills: list[PlaceholderFill] = []
    for match in _PLACEHOLDER_PATTERN.finditer(str(text)):
        raw_index = match.group("pipe_index") or match.group("plain_index")
        if raw_index is None:
            continue
        value_start = match.end()
        if value_start >= len(text):
            continue
        value = text[value_start : value_start + 1]
        if _PLACEHOLDER_PATTERN.match(text, value_start):
            continue
        fills.append(
            PlaceholderFill(
                index=int(raw_index),
                marker=match.group(0),
                value=value,
                marker_start=match.start(),
                marker_end=match.end(),
                value_start=value_start,
                value_end=value_start + len(value),
            )
        )
    return fills


def placeholder_indices(text: str) -> list[int]:
    return [fill.index for fill in extract_placeholder_fills(text)]


def placeholder_fill_by_index(
    text: str,
    placeholder_index: int,
) -> PlaceholderFill:
    for fill in extract_placeholder_fills(text):
        if fill.index == placeholder_index:
            return fill
    raise ValueError(
        f"Placeholder extra_{placeholder_index:03d} was not found with a "
        "following character."
    )


def find_module_by_name(model: Any, module_name: str) -> Any:
    modules = dict(model.named_modules())
    try:
        return modules[module_name]
    except KeyError as exc:
        raise ValueError(f"Model module not found: {module_name}") from exc


def find_default_merger_module_name(model: Any) -> str:
    modules = dict(model.named_modules())
    preferred = "base_model.model.model.visual.merger"
    if preferred in modules:
        return preferred
    for name in modules:
        lowered = name.lower()
        if "visual" in lowered and "merger" in lowered:
            return name
    raise ValueError("Could not find a visual merger module in the model.")


def find_default_visual_layer_module_names(
    model: Any,
    *,
    merger_module_name: str | None = None,
) -> list[str]:
    names: list[str] = []
    for name, _module in model.named_modules():
        lowered = name.lower()
        if "visual" not in lowered:
            continue
        has_block_container = any(
            marker in lowered
            for marker in ("blocks", "layers", "resblocks")
        )
        if has_block_container and _VISUAL_BLOCK_INDEX_PATTERN.search(name):
            names.append(name)
    if merger_module_name and merger_module_name not in names:
        names.append(merger_module_name)
    return names


def safe_module_name(module_name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", module_name)
    return safe.replace(".", "__").strip("_") or "module"


def _tokenizer(backend: Any) -> Any:
    processor = backend.processor
    return getattr(processor, "tokenizer", processor)


def _tokenize_text(tokenizer: Any, text: str) -> list[int]:
    encode = getattr(tokenizer, "encode", None)
    if callable(encode):
        return [int(token) for token in encode(text, add_special_tokens=False)]
    encoded = tokenizer(text, add_special_tokens=False)
    ids = (
        encoded["input_ids"]
        if isinstance(encoded, dict)
        else encoded.input_ids
    )
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(token) for token in ids]


def _char_span_token_indices(
    tokenizer: Any,
    text: str,
    start: int,
    end: int,
) -> list[int]:
    try:
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        input_ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]
        if input_ids and isinstance(input_ids[0], list):
            offsets = offsets[0]
        indices = [
            index
            for index, (token_start, token_end) in enumerate(offsets)
            if int(token_end) > start and int(token_start) < end
        ]
        if indices:
            return indices
    except Exception:
        pass

    before = _tokenize_text(tokenizer, text[:start])
    through = _tokenize_text(tokenizer, text[:end])
    if len(through) <= len(before):
        char_ids = _tokenize_text(tokenizer, text[start:end])
        return list(range(len(before), len(before) + len(char_ids)))
    return list(range(len(before), len(through)))


def _render_full_prompt(
    backend: Any,
    sample: InferenceSample,
    assistant_text: str,
) -> str:
    tokenizer = _tokenizer(backend)
    messages = [
        *sample.messages,
        {
            "role": "assistant",
            "content": [{"type": "text", "text": assistant_text}],
        },
    ]
    if getattr(backend, "language_model", False):
        messages = flatten_messages_for_language_model(messages)
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )


def _render_generation_prompt(
    backend: Any,
    sample: InferenceSample,
) -> str:
    render_prompt = getattr(backend, "_render_prompt", None)
    if callable(render_prompt):
        return str(render_prompt(sample))

    tokenizer = _tokenizer(backend)
    messages = sample.messages
    if getattr(backend, "language_model", False):
        messages = flatten_messages_for_language_model(messages)
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


@contextmanager
def _temporary_padding_side(processor: Any, padding_side: str):
    tokenizer = getattr(processor, "tokenizer", processor)
    targets = []
    for target in (processor, tokenizer):
        if hasattr(target, "padding_side") and not any(
            target is existing for existing, _value in targets
        ):
            targets.append((target, getattr(target, "padding_side")))
            setattr(target, "padding_side", padding_side)
    try:
        yield
    finally:
        for target, previous_value in targets:
            setattr(target, "padding_side", previous_value)


@contextmanager
def _temporary_disable_parameter_grads(model: Any):
    previous_values = []
    parameters = getattr(model, "parameters", None)
    if not callable(parameters):
        yield
        return
    for parameter in parameters():
        if getattr(parameter, "requires_grad", False):
            previous_values.append(parameter)
            parameter.requires_grad_(False)
    try:
        yield
    finally:
        for parameter in previous_values:
            parameter.requires_grad_(True)


def _move_to_device(value: Any, device: Any) -> Any:
    if hasattr(value, "to"):
        return value.to(device)
    if isinstance(value, dict):
        return {
            key: _move_to_device(item, device)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    return value


def _processor_inputs_for_text(
    backend: Any,
    sample: InferenceSample,
    text: str,
    *,
    move_to_device: bool = True,
) -> Any:
    kwargs: dict[str, Any] = {
        "text": [text],
        "return_tensors": "pt",
        "padding": True,
    }
    if not getattr(backend, "language_model", False):
        if not sample.image_path:
            raise ValueError(
                "Grad-CAM visualization requires an image-backed sample."
            )
        with Image.open(sample.image_path) as image:
            kwargs["images"] = [image.convert("RGB")]
    with _temporary_padding_side(backend.processor, "left"):
        inputs = backend.processor(**kwargs)
    device = getattr(backend.model, "device", None)
    if move_to_device and device is not None:
        inputs = _move_to_device(inputs, device)
    return inputs


def build_full_model_inputs(
    backend: Any,
    sample: InferenceSample,
    assistant_text: str,
) -> tuple[Any, int]:
    """Build full prompt+assistant inputs and prompt width."""

    prompt_text = _render_generation_prompt(backend, sample)
    full_text = _render_full_prompt(backend, sample, assistant_text)
    prompt_inputs = _processor_inputs_for_text(
        backend,
        sample,
        prompt_text,
        move_to_device=False,
    )
    full_inputs = _processor_inputs_for_text(backend, sample, full_text)
    prompt_width = int(prompt_inputs["input_ids"].shape[-1])
    return full_inputs, prompt_width


def resolve_placeholder_target(
    *,
    tokenizer: Any,
    text: str,
    placeholder_index: int,
    prompt_width: int,
    full_input_ids: Sequence[int],
) -> PlaceholderTarget:
    fill = placeholder_fill_by_index(text, placeholder_index)
    continuation_indices = _char_span_token_indices(
        tokenizer,
        text,
        fill.value_start,
        fill.value_end,
    )
    if not continuation_indices:
        raise ValueError(
            f"Could not tokenize target character for extra_"
            f"{placeholder_index:03d}."
        )
    token_positions = [prompt_width + index for index in continuation_indices]
    if max(token_positions) >= len(full_input_ids):
        raise ValueError(
            "Resolved target token position is outside the model input: "
            f"max_position={max(token_positions)} "
            f"input_length={len(full_input_ids)}."
        )
    if min(token_positions) <= 0:
        raise ValueError(
            "Autoregressive Grad-CAM requires target token positions after "
            "the first input token."
        )
    token_ids = [int(full_input_ids[position]) for position in token_positions]
    return PlaceholderTarget(
        fill=fill,
        token_positions=token_positions,
        logit_positions=[position - 1 for position in token_positions],
        token_ids=token_ids,
        continuation_token_indices=continuation_indices,
    )


def _extract_tensor(value: Any) -> torch.Tensor | None:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (list, tuple)):
        for item in value:
            tensor = _extract_tensor(item)
            if tensor is not None:
                return tensor
    for attr in ("last_hidden_state", "hidden_states"):
        item = getattr(value, attr, None)
        tensor = _extract_tensor(item)
        if tensor is not None:
            return tensor
    return None


def _extract_logits(outputs: Any) -> torch.Tensor:
    logits = getattr(outputs, "logits", None)
    if isinstance(logits, torch.Tensor):
        return logits
    if isinstance(outputs, (tuple, list)) and outputs:
        if isinstance(outputs[0], torch.Tensor):
            return outputs[0]
    raise ValueError("Model forward output did not include logits.")


def _model_forward(model: Any, inputs: Any) -> Any:
    kwargs = dict(inputs)
    kwargs["use_cache"] = False
    logits_to_keep = kwargs.pop("logits_to_keep", None)
    try:
        if logits_to_keep is not None:
            return model(**kwargs, logits_to_keep=logits_to_keep)
        return model(**kwargs)
    except TypeError:
        kwargs.pop("use_cache", None)
        return model(**kwargs)


def _capture_module_gradients(
    *,
    model: Any,
    module: Any,
    inputs: Any,
    target: PlaceholderTarget,
) -> tuple[torch.Tensor, torch.Tensor]:
    cache: dict[str, torch.Tensor] = {}

    def forward_hook(_module: Any, _args: Any, output: Any) -> None:
        tensor = _extract_tensor(output)
        if tensor is None:
            return
        if not tensor.requires_grad:
            tensor.requires_grad_(True)
        tensor.retain_grad()
        tensor.register_hook(
            lambda grad: cache.__setitem__("gradient", grad.detach())
        )
        cache["activation"] = tensor

    handle = module.register_forward_hook(forward_hook)
    try:
        zero_grad = getattr(model, "zero_grad", None)
        if callable(zero_grad):
            zero_grad(set_to_none=True)
        with _temporary_disable_parameter_grads(model), torch.enable_grad():
            logits_to_keep = torch.tensor(
                target.logit_positions,
                device=inputs["input_ids"].device,
                dtype=torch.long,
            )
            model_inputs = dict(inputs)
            model_inputs["logits_to_keep"] = logits_to_keep
            outputs = _model_forward(model, model_inputs)
            logits = _extract_logits(outputs)
            use_compact_logits = (
                logits.ndim >= 3
                and int(logits.shape[1]) == len(target.logit_positions)
            )
            score = None
            for logit_position, token_id, logit_offset in zip(
                target.logit_positions,
                target.token_ids,
                range(len(target.logit_positions)),
            ):
                sequence_index = (
                    logit_offset if use_compact_logits else logit_position
                )
                token_score = logits[0, sequence_index, int(token_id)]
                score = token_score if score is None else score + token_score
            if score is None:
                raise ValueError("No target token scores were resolved.")
            score.backward()
    finally:
        handle.remove()

    activation = cache.get("activation")
    gradient = cache.get("gradient")
    if gradient is None and activation is not None:
        gradient = activation.grad
    if activation is None or gradient is None:
        raise ValueError(
            "Target module did not produce activations with gradients."
        )
    return activation.detach().cpu(), gradient.detach().cpu()


def _normalize_heat(heat: torch.Tensor) -> np.ndarray:
    heat = torch.relu(heat.float())
    heat = heat - heat.min()
    max_value = heat.max()
    if torch.isfinite(max_value) and float(max_value) > 0:
        heat = heat / max_value
    return heat.detach().cpu().numpy()


def gradcam_from_activation(
    activation: torch.Tensor,
    gradient: torch.Tensor,
) -> tuple[np.ndarray, str, list[int]]:
    """Compute transformer-token or CNN-spatial Grad-CAM heat."""

    activation_shape = [int(value) for value in activation.shape]
    if activation.ndim == 4:
        act = activation[0].float()
        grad = gradient[0].float()
        weights = grad.mean(dim=(1, 2))
        heat = (weights[:, None, None] * act).sum(dim=0)
        return _normalize_heat(heat), "cnn", activation_shape
    if activation.ndim == 3:
        act = activation[0].float()
        grad = gradient[0].float()
        weights = grad.mean(dim=0)
        heat = (weights[None, :] * act).sum(dim=-1)
        return _normalize_heat(heat), "transformer", activation_shape
    if activation.ndim == 2:
        act = activation.float()
        grad = gradient.float()
        weights = grad.mean(dim=0)
        heat = (weights[None, :] * act).sum(dim=-1)
        return _normalize_heat(heat), "transformer", activation_shape
    raise ValueError(
        "Unsupported activation shape for Grad-CAM: "
        f"{activation_shape}. Expected [B,N,C], [N,C], or [B,C,H,W]."
    )


def _to_image_grid(value: Any) -> tuple[int, int, int] | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        items = value.detach().cpu().tolist()
    else:
        items = value
    if not items:
        return None
    if isinstance(items[0], (list, tuple)):
        items = items[0]
    if len(items) < 3:
        return None
    return int(items[0]), int(items[1]), int(items[2])


def _factor_grid_for_aspect(
    token_count: int,
    *,
    image_size: tuple[int, int],
) -> tuple[int, int]:
    width, height = image_size
    aspect = width / max(height, 1)
    best = (1, token_count)
    best_error = float("inf")
    for rows in range(1, int(math.sqrt(token_count)) + 1):
        if token_count % rows != 0:
            continue
        cols = token_count // rows
        error = abs((cols / rows) - aspect)
        if error < best_error:
            best = (rows, cols)
            best_error = error
    return best


def token_heat_to_image_grid(
    heat: np.ndarray,
    *,
    image_size: tuple[int, int],
    image_grid_thw: Any = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Map a token heat vector to a 2D image grid."""

    if heat.ndim == 2:
        return heat, {
            "source": "spatial",
            "grid_shape": [int(heat.shape[0]), int(heat.shape[1])],
        }
    if heat.ndim != 1:
        raise ValueError(f"Expected 1D or 2D heat, got shape {heat.shape}.")

    token_count = int(heat.shape[0])
    grid = _to_image_grid(image_grid_thw)
    candidates: list[tuple[str, int, int, int]] = []
    if grid is not None:
        t, h, w = grid
        for merge in (1, 2, 4, 8, 16):
            if h % merge or w % merge:
                continue
            gh = max(h // merge, 1)
            gw = max(w // merge, 1)
            candidates.append((f"image_grid_thw_merge_{merge}", t, gh, gw))
        candidates.append(("image_grid_hw", 1, h, w))

    for source, t, h, w in candidates:
        expected = int(t * h * w)
        if expected == token_count:
            grid_heat = heat.reshape(t, h, w).mean(axis=0)
            return grid_heat, {
                "source": source,
                "image_grid_thw": list(grid) if grid is not None else None,
                "token_count": token_count,
                "grid_shape": [int(h), int(w)],
                "temporal": int(t),
            }

    rows, cols = _factor_grid_for_aspect(token_count, image_size=image_size)
    return heat.reshape(rows, cols), {
        "source": "aspect_ratio_fallback",
        "image_grid_thw": list(grid) if grid is not None else None,
        "token_count": token_count,
        "grid_shape": [int(rows), int(cols)],
    }


def resize_heatmap(
    heat: np.ndarray,
    image_size: tuple[int, int],
) -> np.ndarray:
    heat_uint8 = np.clip(heat, 0, 1)
    heat_image = Image.fromarray((heat_uint8 * 255).astype(np.uint8), mode="L")
    heat_image = heat_image.resize(image_size, Image.Resampling.BICUBIC)
    return np.asarray(heat_image, dtype=np.float32) / 255.0


def apply_colormap(heat: np.ndarray, colormap: str) -> np.ndarray:
    heat = np.clip(heat.astype(np.float32), 0.0, 1.0)
    if colormap == "red":
        rgb = np.zeros((*heat.shape, 3), dtype=np.float32)
        rgb[..., 0] = heat
        return (rgb * 255).astype(np.uint8)
    if colormap != "jet":
        raise ValueError(f"Unsupported colormap {colormap!r}.")

    red = np.clip(4.0 * heat - 1.5, 0.0, 1.0)
    green = np.clip(1.0 - np.abs(4.0 * heat - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - 4.0 * heat, 0.0, 1.0)
    return (np.stack([red, green, blue], axis=-1) * 255).astype(np.uint8)


def _draw_annotations(
    image: Image.Image,
    *,
    target_box: Sequence[float] | None,
    label: str | None,
    label_color: tuple[int, int, int],
) -> None:
    draw = ImageDraw.Draw(image)
    if target_box is not None:
        box = [float(value) for value in target_box[:4]]
        draw.rectangle(box, outline=(255, 0, 0), width=3)
    if label:
        x, y = 6, 6
        text_box = draw.textbbox((x, y), label)
        padded = (
            text_box[0] - 4,
            text_box[1] - 3,
            text_box[2] + 4,
            text_box[3] + 3,
        )
        draw.rectangle(padded, fill=(0, 0, 0))
        draw.text((x, y), label, fill=label_color)


def _normalize_for_display(
    heat: np.ndarray,
    *,
    low_percentile: float = 1.0,
    high_percentile: float = 99.5,
    gamma: float = 0.75,
) -> np.ndarray:
    """
    Normalize heatmap for visualization.
    gamma < 1 makes weak/middle attention more visible.
    gamma > 1 keeps only strongest attention.
    """
    heat = np.nan_to_num(heat.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    heat = np.clip(heat, 0.0, 1.0)

    lo = np.percentile(heat, low_percentile)
    hi = np.percentile(heat, high_percentile)

    heat = (heat - lo) / max(hi - lo, 1e-6)
    heat = np.clip(heat, 0.0, 1.0)

    heat = np.power(heat, gamma)
    return np.clip(heat, 0.0, 1.0)


def _blur_heatmap(
    heat: np.ndarray,
    *,
    blur_radius: float = 18.0,
) -> np.ndarray:
    heat_img = Image.fromarray((np.clip(heat, 0, 1) * 255).astype(np.uint8), mode="L")
    heat_img = heat_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return np.asarray(heat_img, dtype=np.float32) / 255.0


def _soft_explanation_mask(
    heat: np.ndarray,
    *,
    threshold: float = 0.28,
    softness: float = 0.30,
    blur_radius: float = 24.0,
) -> np.ndarray:
    """
    Create soft black-background explanation mask.

    Lower threshold = more original image visible.
    Higher threshold = smaller visible region.
    """
    heat = _blur_heatmap(heat, blur_radius=blur_radius)
    heat = _normalize_for_display(
        heat,
        low_percentile=5.0,
        high_percentile=99.5,
        gamma=0.85,
    )

    mask = (heat - threshold) / max(softness, 1e-6)
    mask = np.clip(mask, 0.0, 1.0)

    # Smooth mask edge again
    mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
    mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=6.0))
    return np.asarray(mask_img, dtype=np.float32) / 255.0


def save_heatmap_outputs(
    *,
    image_path: str | Path,
    heat: np.ndarray,
    output_dir: str | Path,
    colormap: str = "jet",
    alpha: float = 0.45,
    target_box=None,
    label: str | None = None,
    label_color: tuple[int, int, int] = (255, 255, 255),
) -> dict[str, str]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with Image.open(image_path) as image:
        base = image.convert("RGB")

    base_array = np.asarray(base, dtype=np.float32)

    # Resize token-level heatmap to original image size
    heat_resized = resize_heatmap(heat, base.size)

    # Smooth + normalize for nicer visualization
    heat_display = _blur_heatmap(heat_resized, blur_radius=14.0)
    heat_display = _normalize_for_display(
        heat_display,
        low_percentile=1.0,
        high_percentile=99.5,
        gamma=0.75,
    )

    # -------------------------------------------------------
    # 1. Raw grayscale heatmap
    # -------------------------------------------------------
    raw_image = Image.fromarray(
        (np.clip(heat_resized, 0, 1) * 255).astype(np.uint8),
        mode="L",
    )
    raw_path = output_path / "heatmap.png"
    raw_image.save(raw_path)

    gray_image = Image.fromarray(
        (np.clip(heat_display, 0, 1) * 255).astype(np.uint8),
        mode="L",
    )
    gray_path = output_path / "heatmap_gray.png"
    gray_image.save(gray_path)

    # -------------------------------------------------------
    # 2. Attention map like dog example (b)
    # original image + colored heatmap overlay
    # -------------------------------------------------------
    color = apply_colormap(heat_display, colormap).astype(np.float32)

    # This keeps the original image visible everywhere,
    # while stronger heat areas get stronger color.
    attention_alpha = 0.20 + alpha * heat_display[..., None]
    attention_alpha = np.clip(attention_alpha, 0.0, 0.75)

    attention = (
        base_array * (1.0 - attention_alpha)
        + color * attention_alpha
    )

    attention_image = Image.fromarray(np.clip(attention, 0, 255).astype(np.uint8))

    _draw_annotations(
        attention_image,
        target_box=target_box,
        label=label,
        label_color=label_color,
    )

    attention_path = output_path / "attention_map.png"
    attention_image.save(attention_path)

    # -------------------------------------------------------
    # 3. Overlay version
    # Similar to attention_map, but weaker global color.
    # Good for checking exact text/image location.
    # -------------------------------------------------------
    overlay_alpha = alpha * heat_display[..., None]
    overlay_alpha = np.clip(overlay_alpha, 0.0, 0.65)

    overlay = (
        base_array * (1.0 - overlay_alpha)
        + color * overlay_alpha
    )

    overlay_image = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))

    _draw_annotations(
        overlay_image,
        target_box=target_box,
        label=label,
        label_color=label_color,
    )

    overlay_path = output_path / "overlay.png"
    overlay_image.save(overlay_path)

    # -------------------------------------------------------
    # 4. Visual explanation map like dog example (c)
    # black background + original image visible in attended areas
    # -------------------------------------------------------
    mask = _soft_explanation_mask(
        heat_display,
        threshold=0.28,
        softness=0.30,
        blur_radius=24.0,
    )

    explanation = base_array * mask[..., None]

    explanation_image = Image.fromarray(
        np.clip(explanation, 0, 255).astype(np.uint8)
    )

    _draw_annotations(
        explanation_image,
        target_box=target_box,
        label=label,
        label_color=label_color,
    )

    explanation_path = output_path / "visual_explanation_map.png"
    explanation_image.save(explanation_path)

    return {
        "heatmap_path": str(raw_path),
        "heatmap_gray_path": str(gray_path),
        "attention_map_path": str(attention_path),
        "overlay_path": str(overlay_path),
        "visual_explanation_path": str(explanation_path),
    }

def _input_value(inputs: Any, key: str, default: Any = None) -> Any:
    if isinstance(inputs, dict):
        return inputs.get(key, default)
    get = getattr(inputs, "get", None)
    if callable(get):
        return get(key, default)
    return getattr(inputs, key, default)


def compute_placeholder_gradcam(
    *,
    backend: Any,
    sample: InferenceSample,
    text: str,
    placeholder_index: int,
    target_module_name: str,
    output_dir: str | Path,
    colormap: str = "jet",
    alpha: float = 0.45,
    target_box: Sequence[float] | None = None,
    label: str | None = None,
    label_color: tuple[int, int, int] = (255, 255, 255),
) -> dict[str, Any]:
    """Run Grad-CAM for the first character after one placeholder."""

    if not sample.image_path:
        raise ValueError("Grad-CAM visualization requires sample.image_path.")
    fill = placeholder_fill_by_index(text, placeholder_index)
    scoring_text = text[: fill.value_end]
    inputs, prompt_width = build_full_model_inputs(
        backend,
        sample,
        scoring_text,
    )
    input_ids = _input_value(inputs, "input_ids")
    full_input_ids = [
        int(token_id) for token_id in input_ids[0].detach().cpu().tolist()
    ]
    target = resolve_placeholder_target(
        tokenizer=_tokenizer(backend),
        text=scoring_text,
        placeholder_index=placeholder_index,
        prompt_width=prompt_width,
        full_input_ids=full_input_ids,
    )
    module = find_module_by_name(backend.model, target_module_name)
    activation, gradient = _capture_module_gradients(
        model=backend.model,
        module=module,
        inputs=inputs,
        target=target,
    )
    heat, activation_kind, activation_shape = gradcam_from_activation(
        activation,
        gradient,
    )
    with Image.open(sample.image_path) as image:
        image_size = image.size
    image_heat, heatmap_metadata = token_heat_to_image_grid(
        heat,
        image_size=image_size,
        image_grid_thw=_input_value(inputs, "image_grid_thw"),
    )
    output_paths = save_heatmap_outputs(
        image_path=sample.image_path,
        heat=image_heat,
        output_dir=output_dir,
        colormap=colormap,
        alpha=alpha,
        target_box=target_box,
        label=label,
        label_color=label_color,
    )
    metadata = {
        **output_paths,
        "sample_name": sample.sample_name,
        "split": sample.split,
        "image_path": sample.image_path,
        "target_module_name": target_module_name,
        "placeholder_index": placeholder_index,
        "placeholder": f"extra_{placeholder_index:03d}",
        "target_character": fill.value,
        "target_codepoint": f"U+{ord(fill.value):04X}",
        "scoring_text_length_chars": len(scoring_text),
        "token_positions": target.token_positions,
        "logit_positions": target.logit_positions,
        "token_ids": target.token_ids,
        "continuation_token_indices": target.continuation_token_indices,
        "activation_kind": activation_kind,
        "activation_shape": activation_shape,
        "heatmap_shape": [int(value) for value in image_heat.shape],
        "heatmap_grid": heatmap_metadata,
        "target_bbox": list(target_box) if target_box is not None else None,
    }
    metadata_path = Path(output_dir) / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    metadata["metadata_path"] = str(metadata_path)
    return metadata


def _iter_jsonl(path: Path) -> Iterable[Any]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _load_json_or_jsonl(path: Path) -> Any:
    if path.suffix.lower() == ".jsonl":
        return list(_iter_jsonl(path))
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _find_sample_box_record(data: Any, sample_name: str | None) -> Any:
    if sample_name is None:
        return data
    if isinstance(data, dict):
        if (
            data.get("sample_name") == sample_name
            or data.get("name") == sample_name
        ):
            return data
        keyed = data.get(sample_name)
        if keyed is not None:
            return keyed
        for key in ("records", "samples", "data"):
            found = _find_sample_box_record(data.get(key), sample_name)
            if found is not None:
                return found
    if isinstance(data, list):
        for item in data:
            found = _find_sample_box_record(item, sample_name)
            if found is not None:
                return found
    return None


def _extract_chars(record: Any) -> list[dict[str, Any]]:
    if not isinstance(record, dict):
        return []
    for key in ("chars", "characters", "char_boxes", "boxes"):
        value = record.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return []


def _box_from_mapping(value: dict[str, Any]) -> list[float] | None:
    if {"x", "y", "w", "h"}.issubset(value):
        x, y, w, h = (float(value[key]) for key in ("x", "y", "w", "h"))
        return [x, y, x + w, y + h]
    if {"left", "top", "width", "height"}.issubset(value):
        x = float(value["left"])
        y = float(value["top"])
        return [x, y, x + float(value["width"]), y + float(value["height"])]
    for keys in (
        ("x1", "y1", "x2", "y2"),
        ("xmin", "ymin", "xmax", "ymax"),
        ("left", "top", "right", "bottom"),
    ):
        if set(keys).issubset(value):
            return [float(value[key]) for key in keys]
    return None


def _normalize_box(value: Any) -> list[float] | None:
    if isinstance(value, dict):
        return _box_from_mapping(value)
    if isinstance(value, (list, tuple)) and len(value) >= 4:
        return [float(item) for item in value[:4]]
    return None


def _char_box(entry: dict[str, Any]) -> list[float] | None:
    for key in ("bbox", "box", "bounding_box", "rect"):
        box = _normalize_box(entry.get(key))
        if box is not None:
            return box
    return _box_from_mapping(entry)


def load_target_box_for_placeholder(
    path: str | Path | None,
    *,
    sample_name: str | None,
    placeholder_index: int,
) -> tuple[list[float] | None, dict[str, Any] | None]:
    """Map ``extra_i`` to the i-th damaged char box, if available."""

    if path is None:
        return None, None
    data = _load_json_or_jsonl(Path(path))
    record = _find_sample_box_record(data, sample_name)
    chars = [
        char
        for char in _extract_chars(record)
        if char.get("grade") is not None
    ]
    if placeholder_index >= len(chars):
        return None, None
    entry = chars[placeholder_index]
    return _char_box(entry), entry
