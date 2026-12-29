"""Unsloth/Qwen inference backend."""

from __future__ import annotations

from unsloth import FastLanguageModel, FastVisionModel  # isort: skip

import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image

from src.config.schema import ExperimentConfig
from src.inference.core import InferenceResult, InferenceSample
from src.utils.logging import get_logger
from src.utils.masking import add_masking_tokens
from src.utils.messages import (
    flatten_message_content,
    flatten_messages_for_language_model,
)
from src.utils.model_loading import loads_as_language_model

_NON_PLACEHOLDER_SPECIAL_TOKEN_PATTERN = re.compile(r"<\|(?!extra_\d+\|).*?\|>")
_MASK_TOKEN_PATTERN = re.compile(r"<\|extra_\d+\|>")
_TOP5_BEAM_POOL_SIZE = 32

logger = get_logger(__name__)


def _move_to_device(value: Any, device: Any) -> Any:
    if hasattr(value, "to"):
        return value.to(device)
    if isinstance(value, dict):
        return {
            key: _move_to_device(item, device) for key, item in value.items()
        }
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    return value


def _clean_generated_text(text: str) -> str:
    cleaned = _NON_PLACEHOLDER_SPECIAL_TOKEN_PATTERN.sub("", str(text))
    return cleaned.strip()


def _first_valid_decoded_character(text: str) -> str:
    cleaned = _clean_generated_text(text)
    if not cleaned:
        return ""
    first = cleaned[0]
    if first == "\ufffd":
        return ""
    return first


def _flatten_message_content(content: Any) -> str:
    return flatten_message_content(content)


def _flatten_messages_for_language_model(
    messages: list[dict[str, Any]],
) -> list[dict[str, str]]:
    return flatten_messages_for_language_model(messages)


def _resolve_torch_dtype(dtype: str | None) -> Any:
    if dtype is None:
        return None
    normalized = dtype.lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16"}:
        return torch.float16
    if normalized in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(
        "Unsupported inference dtype "
        f"{dtype!r}; expected one of bf16, bfloat16, fp16, float16, fp32, float32."
    )


def _saves_tied_embedding_endpoint(modules_to_save: list[str]) -> bool:
    tied_embedding_modules = {
        "embed_tokens",
        "embedding",
        "word_embeddings",
        "lm_head",
    }
    return any(module in tied_embedding_modules for module in modules_to_save)


def _disable_tied_word_embeddings_for_saved_modules(
    model: Any,
    modules_to_save: list[str],
) -> None:
    model_config = getattr(model, "config", None)
    if model_config is None:
        return
    if not _saves_tied_embedding_endpoint(modules_to_save):
        return
    if getattr(model_config, "tie_word_embeddings", False) is not True:
        return

    model_config.tie_word_embeddings = False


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


class QwenUnslothInferenceBackend:
    """Inference adapter for Qwen-family SFT models trained through Unsloth."""

    def __init__(
        self,
        *,
        model: Any,
        processor: Any,
        config: ExperimentConfig,
        adapter_path: str | Path | None = None,
        manage_model_mode: bool = False,
        language_model: bool = False,
    ) -> None:
        self.model = model
        self.processor = processor
        self.config = config
        self.model_path = config.model.path
        self.adapter_path = str(adapter_path) if adapter_path else None
        self.manage_model_mode = manage_model_mode
        self.language_model = language_model
        self.last_generation_debug: list[dict[str, Any]] = []

    @classmethod
    def from_loaded(
        cls,
        *,
        model: Any,
        processor: Any,
        config: ExperimentConfig,
        adapter_path: str | Path | None = None,
        manage_model_mode: bool = False,
        language_model: bool = False,
    ) -> "QwenUnslothInferenceBackend":
        return cls(
            model=model,
            processor=processor,
            config=config,
            adapter_path=adapter_path,
            manage_model_mode=manage_model_mode,
            language_model=language_model,
        )

    @classmethod
    def from_pretrained(
        cls,
        config: ExperimentConfig,
        *,
        adapter_path: str | Path | None = None,
    ) -> "QwenUnslothInferenceBackend":
        load_path = str(adapter_path or config.model.path)
        model_path = config.model.path
        if adapter_path and not config.model.full_finetuning:
            load_path = model_path
        load_in_4bit = (
            config.inference.load_in_4bit
            if config.inference.load_in_4bit is not None
            else config.model.load_in_4bit
        )
        load_in_8bit = (
            config.inference.load_in_8bit
            if config.inference.load_in_8bit is not None
            else config.model.load_in_8bit
        )
        load_kwargs = {
            "model_name": load_path,
            "max_seq_length": config.model.max_seq_length,
            "load_in_4bit": load_in_4bit,
            "load_in_8bit": load_in_8bit,
            "full_finetuning": config.model.full_finetuning,
        }
        dtype = _resolve_torch_dtype(config.inference.dtype)
        if dtype is not None:
            load_kwargs["dtype"] = dtype
        language_model = loads_as_language_model(
            config.model.path,
            text_only=config.data.text_only,
        )
        model_loader = FastLanguageModel if language_model else FastVisionModel
        model, processor = model_loader.from_pretrained(**load_kwargs)
        tokenizer = getattr(processor, "tokenizer", processor)
        added_tokens = add_masking_tokens(tokenizer)
        if added_tokens:
            resize_embeddings = getattr(model, "resize_token_embeddings", None)
            if callable(resize_embeddings):
                resize_embeddings(len(tokenizer))
        if adapter_path and not config.model.full_finetuning:
            from peft import PeftModel

            _disable_tied_word_embeddings_for_saved_modules(
                model,
                config.lora.modules_to_save,
            )
            model = PeftModel.from_pretrained(model, str(adapter_path))
        model_loader.for_inference(model)
        return cls(
            model=model,
            processor=processor,
            config=config,
            adapter_path=adapter_path,
            manage_model_mode=False,
            language_model=language_model,
        )

    @contextmanager
    def _inference_mode(self):
        if self.manage_model_mode:
            model_loader = (
                FastLanguageModel if self.language_model else FastVisionModel
            )
            model_loader.for_inference(self.model)
            try:
                yield
            finally:
                model_loader.for_training(self.model)
            return
        yield

    def _render_prompt(self, sample: InferenceSample) -> str:
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        messages = sample.messages
        if self.language_model:
            messages = _flatten_messages_for_language_model(messages)
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def _build_inputs(
        self,
        samples: list[InferenceSample],
    ) -> tuple[Any, int]:
        prompts = [self._render_prompt(sample) for sample in samples]
        kwargs: dict[str, Any] = {
            "text": prompts,
            "return_tensors": "pt",
            "padding": True,
        }
        if not self.language_model:
            images = []
            for sample in samples:
                if not sample.image_path:
                    continue
                with Image.open(sample.image_path) as image:
                    images.append(image.convert("RGB"))
            if images:
                kwargs["images"] = images
        with _temporary_padding_side(self.processor, "left"):
            inputs = self.processor(**kwargs)
        prompt_width = int(inputs["input_ids"].shape[-1])
        device = getattr(self.model, "device", None)
        if device is not None:
            inputs = _move_to_device(inputs, device)
        return inputs, prompt_width

    def _decode_candidates(
        self, generated_ids: Any, prompt_width: int
    ) -> list[str]:
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        candidates: list[str] = []
        for row in generated_ids:
            continuation = row[prompt_width:]
            text = tokenizer.decode(
                continuation,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            candidates.append(_clean_generated_text(text))
        return candidates

    def _generation_debug_records(
        self,
        *,
        inputs: Any,
        sequences: Any,
        prompt_width: int,
    ) -> list[dict[str, Any]]:
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        input_ids = inputs["input_ids"]
        input_ids_shape = [int(value) for value in input_ids.shape]
        records: list[dict[str, Any]] = []
        for row in sequences:
            continuation = row[prompt_width:]
            continuation_token_ids = [
                int(token_id)
                for token_id in continuation.detach().cpu().tolist()
            ]
            raw_text = tokenizer.decode(
                continuation,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            cleaned_text = _clean_generated_text(raw_text)
            records.append(
                {
                    "input_ids_shape": input_ids_shape,
                    "prompt_width": prompt_width,
                    "generated_sequence_length": int(len(row)),
                    "continuation_length": int(len(continuation)),
                    "continuation_token_ids": continuation_token_ids,
                    "raw_decoded_continuation": raw_text,
                    "cleaned_decoded_continuation": cleaned_text,
                }
            )
        return records

    def _decode_token(self, token_id: int) -> str:
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        text = tokenizer.decode(
            [int(token_id)],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        return _clean_generated_text(text)

    def _decode_candidate_character_from_ids(
        self,
        token_ids: Sequence[int],
    ) -> str:
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        text = tokenizer.decode(
            [int(token_id) for token_id in token_ids],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        return _first_valid_decoded_character(text)

    def _generated_character_span(
        self,
        continuation: Any,
        start_index: int,
    ) -> list[int]:
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        token_ids: list[int] = []
        for token_index in range(start_index, int(len(continuation))):
            token_id = int(continuation[token_index])
            if eos_token_id is not None and token_id == int(eos_token_id):
                break
            decoded_token = self._decode_token(token_id)
            if _MASK_TOKEN_PATTERN.fullmatch(decoded_token):
                break
            token_ids.append(token_id)
            if self._decode_candidate_character_from_ids(token_ids):
                return token_ids
        return token_ids

    def _topk_single_token_characters(
        self,
        step_scores: Any,
        k: int,
    ) -> list[str]:
        import torch

        vocab_size = int(step_scores.shape[-1])
        candidate_count = min(vocab_size, max(k * 8, _TOP5_BEAM_POOL_SIZE))
        processed_count = 0
        characters: list[str] = []
        seen: set[str] = set()
        while processed_count < vocab_size and len(characters) < k:
            topk = torch.topk(step_scores, k=candidate_count)
            for token_id in (
                topk.indices.detach().cpu().tolist()[processed_count:]
            ):
                character = self._decode_candidate_character_from_ids(
                    [int(token_id)]
                )
                if not character or character in seen:
                    continue
                characters.append(character)
                seen.add(character)
                if len(characters) == k:
                    break
            processed_count = candidate_count
            candidate_count = min(vocab_size, candidate_count * 2)
        return characters

    def _topk_multi_token_characters_for_width(
        self,
        score_steps: Sequence[Any],
        row_index: int,
        start_score_index: int,
        span_len: int,
        k: int,
        search_width: int,
    ) -> list[str]:
        import torch

        beam_width = search_width
        beam: list[tuple[float, list[int]]] = [(0.0, [])]
        for offset in range(span_len):
            step_scores = score_steps[start_score_index + offset][row_index]
            pool_size = min(int(step_scores.shape[-1]), search_width)
            log_probs = torch.log_softmax(step_scores, dim=-1)
            topk = torch.topk(log_probs, k=pool_size)
            step_candidates = [
                (float(score), int(token_id))
                for score, token_id in zip(
                    topk.values.detach().cpu().tolist(),
                    topk.indices.detach().cpu().tolist(),
                )
            ]
            next_beam: list[tuple[float, list[int]]] = []
            for prefix_score, prefix_ids in beam:
                next_beam.extend(
                    (
                        prefix_score + token_score,
                        [*prefix_ids, token_id],
                    )
                    for token_score, token_id in step_candidates
                )
            next_beam.sort(key=lambda item: item[0], reverse=True)
            beam = next_beam[:beam_width]

        characters: list[str] = []
        seen: set[str] = set()
        for _score, token_ids in beam:
            character = self._decode_candidate_character_from_ids(token_ids)
            if not character or character in seen:
                continue
            characters.append(character)
            seen.add(character)
            if len(characters) == k:
                break
        return characters

    def _topk_multi_token_characters(
        self,
        score_steps: Sequence[Any],
        row_index: int,
        start_score_index: int,
        span_len: int,
        k: int,
    ) -> list[str]:
        vocab_size = min(
            int(score_steps[start_score_index + offset][row_index].shape[-1])
            for offset in range(span_len)
        )
        search_width = min(vocab_size, max(k * 8, _TOP5_BEAM_POOL_SIZE))
        characters: list[str] = []
        while search_width <= vocab_size:
            characters = self._topk_multi_token_characters_for_width(
                score_steps,
                row_index,
                start_score_index,
                span_len,
                k,
                search_width,
            )
            if len(characters) == k or search_width == vocab_size:
                break
            search_width = min(vocab_size, search_width * 2)
        return characters

    def _extract_top5_predictions(
        self,
        *,
        sequences: Any,
        scores: Any,
        prompt_width: int,
    ) -> list[dict[str, list[str]]]:
        top5_by_sample: list[dict[str, list[str]]] = []
        score_steps = list(scores or [])
        for row_index, row in enumerate(sequences):
            continuation = row[prompt_width:]
            sample_top5: dict[str, list[str]] = {}
            saw_duplicate_marker = False
            continuation_length = int(len(continuation))
            score_step_count = len(score_steps)
            for token_index in range(continuation_length):
                marker = self._decode_token(int(continuation[token_index]))
                if not _MASK_TOKEN_PATTERN.fullmatch(marker):
                    continue
                next_score_index = token_index + 1
                if next_score_index >= score_step_count:
                    if next_score_index >= continuation_length:
                        continue
                    raise ValueError(
                        "Top-5 inference found generated mask token "
                        f"{marker!r} for sample row {row_index} at "
                        f"continuation token index {token_index}, but no "
                        "following score step was available for its next "
                        f"character; continuation length={continuation_length}, "
                        f"score step count={score_step_count}."
                    )
                span_token_ids = self._generated_character_span(
                    continuation,
                    next_score_index,
                )
                span_len = len(span_token_ids)
                if span_len < 1:
                    continue
                if next_score_index + span_len > score_step_count:
                    raise ValueError(
                        "Top-5 inference found generated mask token "
                        f"{marker!r} for sample row {row_index} at "
                        f"continuation token index {token_index}, but only "
                        f"{score_step_count - next_score_index} score steps "
                        f"were available for its {span_len}-token generated "
                        "character span."
                    )
                step_scores = score_steps[next_score_index][row_index]
                if step_scores.shape[-1] < 5:
                    raise ValueError(
                        "Top-5 inference requires at least 5 candidate "
                        f"scores, got {step_scores.shape[-1]}."
                    )
                if span_len == 1:
                    candidates = self._topk_single_token_characters(
                        step_scores,
                        5,
                    )
                else:
                    candidates = self._topk_multi_token_characters(
                        score_steps,
                        row_index,
                        next_score_index,
                        span_len,
                        5,
                    )
                if len(candidates) != 5:
                    raise ValueError(
                        "Top-5 inference expected to find 5 unique decodable "
                        f"candidates for {marker!r} in sample row {row_index}, "
                        f"but found {len(candidates)} candidates: {candidates}. "
                        "This usually means the candidate token space decoded to "
                        "too many empty, replacement, special-token-only, or "
                        "duplicate characters."
                    )
                if marker in sample_top5:
                    saw_duplicate_marker = True
                    warning_message = (
                        "Top-5 inference encountered duplicate generated "
                        f"mask token {marker!r} for sample row {row_index}; "
                        "ignoring replacement candidates. "
                        f"Existing candidates: {sample_top5[marker]}, "
                        f"replacement candidates: {candidates}."
                    )
                    print(warning_message)
                    logger.warning(warning_message)
                    continue
                sample_top5[marker] = candidates
            if saw_duplicate_marker:
                print(
                    "Final top5_predictions for sample row "
                    f"{row_index}: {sample_top5}"
                )
            top5_by_sample.append(sample_top5)
        return top5_by_sample

    def _validate_top5_generation_config(
        self,
        generation_config: dict[str, Any],
    ) -> None:
        num_beams = int(generation_config.get("num_beams", 1))
        num_return_sequences = int(
            generation_config.get("num_return_sequences", 1)
        )
        if num_beams != 1 or num_return_sequences != 1:
            raise ValueError(
                "Top-5 inference requires num_beams=1 and "
                "num_return_sequences=1."
            )

    def predict(
        self,
        sample: InferenceSample,
        generation_config: dict[str, Any],
    ) -> InferenceResult:
        return self._generate_samples([sample], generation_config)[0]

    def predict_batch(
        self,
        samples: list[InferenceSample],
        generation_config: dict[str, Any],
    ) -> list[InferenceResult]:
        return self._generate_samples(samples, generation_config)

    def _generate_samples(
        self,
        samples: list[InferenceSample],
        generation_config: dict[str, Any],
    ) -> list[InferenceResult]:
        import torch

        self.last_generation_debug = []
        if not samples:
            return []
        inputs, prompt_width = self._build_inputs(samples)
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        generate_kwargs = dict(generation_config)
        generate_kwargs.pop("presence_penalty", None)
        self._validate_top5_generation_config(generate_kwargs)
        generate_kwargs["return_dict_in_generate"] = True
        generate_kwargs["output_scores"] = True
        for key in ("eos_token_id", "pad_token_id"):
            token_id = getattr(tokenizer, key, None)
            if token_id is not None:
                generate_kwargs.setdefault(key, token_id)
        with self._inference_mode(), torch.inference_mode():
            generated = self.model.generate(**inputs, **generate_kwargs)
        sequences = generated.sequences
        self.last_generation_debug = self._generation_debug_records(
            inputs=inputs,
            sequences=sequences,
            prompt_width=prompt_width,
        )
        candidates = self._decode_candidates(sequences, prompt_width)
        top5_predictions = self._extract_top5_predictions(
            sequences=sequences,
            scores=generated.scores,
            prompt_width=prompt_width,
        )
        num_return_sequences = int(
            generate_kwargs.get("num_return_sequences", 1)
        )
        candidate_batches = [
            candidates[index : index + num_return_sequences]
            for index in range(0, len(candidates), num_return_sequences)
        ]
        return [
            InferenceResult(
                candidates=sample_candidates,
                top5_predictions=sample_top5,
            )
            for sample_candidates, sample_top5 in zip(
                candidate_batches,
                top5_predictions,
            )
        ]
