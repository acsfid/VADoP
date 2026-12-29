"""Evaluate top-5 predictions with contextual SikuBERT similarities."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import statistics
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.evaluation.sikubert import (
    CharacterCompatibility,
    build_focal_window_from_tokens,
    encode_focal_hidden_states,
    load_character_vocabulary,
    load_sikubert,
    parse_target_characters,
    restore_input_text,
    tokenize_restored_page,
    validate_character,
    validate_vocabulary,
)

DEFAULT_INPUTS = (
    "outputs/1C-v32_predictions.jsonl",
    "outputs/3C-v313_predictions.jsonl",
    "outputs/Qwen2-1.5B_predictions.jsonl",
    "outputs/Qwen2-7B_predictions.jsonl",
)
DEFAULT_MODEL = "SIKU-BERT/sikubert"
REQUIRED_FIELDS = ("input_text", "target_text", "top5_predictions")


@dataclass(frozen=True)
class PositionWork:
    row_index: int
    sample_name: str
    marker: str
    restored_character_offset: int
    ground_truth: str
    base_input_ids: tuple[int, ...]
    focal_token_index: int
    model_candidates: dict[str, list[str]]
    random_candidates: dict[int, list[str]]


class MetricAccumulator:
    def __init__(self) -> None:
        self.count = 0
        self.max_sum = 0.0
        self.mean_sum = 0.0

    def add(self, maximum: float, mean: float) -> None:
        self.count += 1
        self.max_sum += maximum
        self.mean_sum += mean

    def result(
        self, *, empty_as_null: bool = False
    ) -> dict[str, float | int | None]:
        if not self.count and empty_as_null:
            return {
                "maxsem_at_5": None,
                "meansem_at_5": None,
                "evaluated_positions": 0,
            }
        return {
            "maxsem_at_5": self.max_sum / self.count if self.count else 0.0,
            "meansem_at_5": self.mean_sum / self.count if self.count else 0.0,
            "evaluated_positions": self.count,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", default=list(DEFAULT_INPUTS))
    parser.add_argument(
        "--vocab",
        default="outputs/fphdr_unique_characters.jsonl",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "float16", "bfloat16"),
        default="auto",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--random-seeds", nargs="+", type=int, default=list(range(5))
    )
    parser.add_argument(
        "--output",
        default="outputs/sikubert_semantic_metrics.json",
    )
    parser.add_argument(
        "--positions-output",
        default="outputs/sikubert_semantic_positions.jsonl",
    )
    return parser.parse_args()


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{line_number} is not valid JSON: {exc.msg}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} must be a JSON object.")
            missing = [field for field in REQUIRED_FIELDS if field not in row]
            if missing:
                raise ValueError(
                    f"{path}:{line_number} missing fields: {', '.join(missing)}"
                )
            rows.append(row)
    return rows


def model_label(path: str | Path) -> str:
    stem = Path(path).stem
    suffix = "_predictions"
    return stem[: -len(suffix)] if stem.endswith(suffix) else stem


def load_aligned_predictions(
    paths: Sequence[str | Path],
) -> tuple[list[str], list[list[dict[str, Any]]]]:
    if not paths:
        raise ValueError("At least one prediction JSONL is required.")
    labels = [model_label(path) for path in paths]
    if len(set(labels)) != len(labels):
        raise ValueError(
            "Prediction inputs must have unique filename-derived labels."
        )
    datasets = [_read_jsonl(path) for path in paths]
    expected_length = len(datasets[0])
    for path, rows in zip(paths[1:], datasets[1:]):
        if len(rows) != expected_length:
            raise ValueError(
                f"{path} has {len(rows)} rows; expected {expected_length}."
            )
    reference = datasets[0]
    for dataset_index, rows in enumerate(datasets[1:], start=1):
        for row_index, (left, right) in enumerate(
            zip(reference, rows), start=1
        ):
            identity_left = (
                str(left.get("sample_name", f"row-{row_index}")),
                left["input_text"],
                left["target_text"],
            )
            identity_right = (
                str(right.get("sample_name", f"row-{row_index}")),
                right["input_text"],
                right["target_text"],
            )
            if identity_left != identity_right:
                raise ValueError(
                    "Prediction JSONLs are not aligned at row "
                    f"{row_index}: {paths[0]} vs {paths[dataset_index]}."
                )
    return labels, datasets


def _compatibility_lookup(tokenizer: Any):
    cache: dict[object, CharacterCompatibility] = {}

    def lookup(character: object) -> CharacterCompatibility:
        try:
            return cache[character]
        except (KeyError, TypeError):
            result = validate_character(tokenizer, character)
            if isinstance(character, (str, int, float, bool, type(None))):
                cache[character] = result
            return result

    return lookup


def build_shared_cohort(
    tokenizer: Any,
    labels: Sequence[str],
    datasets: Sequence[Sequence[dict[str, Any]]],
    *,
    show_progress: bool = False,
) -> tuple[dict[int, list[str]], dict[str, Any]]:
    """Select positions compatible for the ground truth and every model."""

    compatible = _compatibility_lookup(tokenizer)
    eligible_by_row: dict[int, list[str]] = defaultdict(list)
    exclusion_counts: Counter[str] = Counter()
    model_counts = {
        label: Counter(
            complete_top5_positions=0,
            compatible_top5_positions=0,
            missing_top5_positions=0,
            malformed_top5_positions=0,
            incompatible_candidate_positions=0,
        )
        for label in labels
    }
    total_positions = 0
    valid_ground_truth_positions = 0

    row_iterator = tqdm(
        enumerate(datasets[0]),
        total=len(datasets[0]),
        desc="Selecting shared cohort",
        unit="page",
        disable=not show_progress,
    )
    for row_index, reference_row in row_iterator:
        target_pairs = parse_target_characters(
            str(reference_row["target_text"])
        )
        for marker, ground_truth in target_pairs:
            total_positions += 1
            reasons: set[str] = set()
            gt_result = compatible(ground_truth)
            if gt_result.compatible:
                valid_ground_truth_positions += 1
            else:
                reasons.add(f"ground_truth:{gt_result.reason}")

            for label, rows in zip(labels, datasets):
                top5 = rows[row_index].get("top5_predictions")
                candidates = (
                    top5.get(marker) if isinstance(top5, dict) else None
                )
                if candidates is None:
                    model_counts[label]["missing_top5_positions"] += 1
                    reasons.add(f"{label}:missing_top5")
                    continue
                if not isinstance(candidates, list) or len(candidates) != 5:
                    model_counts[label]["malformed_top5_positions"] += 1
                    reasons.add(f"{label}:malformed_top5")
                    continue
                model_counts[label]["complete_top5_positions"] += 1
                invalid_reasons = {
                    compatible(candidate).reason
                    for candidate in candidates
                    if not compatible(candidate).compatible
                }
                if invalid_reasons:
                    model_counts[label]["incompatible_candidate_positions"] += 1
                    reasons.update(
                        f"{label}:candidate:{reason}"
                        for reason in invalid_reasons
                    )
                else:
                    model_counts[label]["compatible_top5_positions"] += 1
            if reasons:
                exclusion_counts.update(reasons)
            else:
                eligible_by_row[row_index].append(marker)

    evaluated = sum(len(markers) for markers in eligible_by_row.values())
    coverage = {
        "total_positions": total_positions,
        "valid_ground_truth_positions": valid_ground_truth_positions,
        "evaluated_positions": evaluated,
        "excluded_positions": total_positions - evaluated,
        "retained_fraction": evaluated / total_positions
        if total_positions
        else 0.0,
        "exclusion_reason_counts": dict(sorted(exclusion_counts.items())),
        "per_model": {
            label: dict(counts) for label, counts in model_counts.items()
        },
    }
    return dict(eligible_by_row), coverage


def _candidate_ids(
    compatibility: Any,
    character: str,
) -> int:
    result = compatibility(character)
    if not result.compatible or len(result.token_ids) != 1:
        raise ValueError(f"Character {character!r} is not SikuBERT-compatible.")
    return result.token_ids[0]


def _score_work_chunk(
    works: Sequence[PositionWork],
    *,
    model: Any,
    tokenizer: Any,
    device: torch.device,
    batch_size: int,
    compatibility: Any,
) -> list[dict[str, Any]]:
    sequences: list[tuple[int, ...]] = []
    focal_indices: list[int] = []
    work_characters: list[list[str]] = []
    work_ranges: list[tuple[int, int]] = []
    for work in works:
        ordered = dict.fromkeys(
            [work.ground_truth]
            + [
                character
                for candidates in work.model_candidates.values()
                for character in candidates
            ]
            + [
                character
                for candidates in work.random_candidates.values()
                for character in candidates
            ]
        )
        characters = list(ordered)
        start = len(sequences)
        for character in characters:
            sequence = list(work.base_input_ids)
            sequence[work.focal_token_index] = _candidate_ids(
                compatibility,
                character,
            )
            sequences.append(tuple(sequence))
            focal_indices.append(work.focal_token_index)
        work_characters.append(characters)
        work_ranges.append((start, len(sequences)))

    hidden = encode_focal_hidden_states(
        model,
        sequences,
        focal_indices,
        pad_token_id=int(tokenizer.pad_token_id),
        device=device,
        batch_size=batch_size,
    )
    results: list[dict[str, Any]] = []
    for work, characters, (start, end) in zip(
        works,
        work_characters,
        work_ranges,
    ):
        vectors = F.normalize(hidden[start:end], p=2, dim=1)
        index_by_character = {
            character: index for index, character in enumerate(characters)
        }
        ground_vector = vectors[index_by_character[work.ground_truth]]
        similarities = torch.mv(vectors, ground_vector).tolist()
        similarity_by_character = {
            character: float(similarities[index])
            for index, character in enumerate(characters)
        }
        model_results = {
            label: _model_candidate_result(
                candidates,
                similarity_by_character,
                work.ground_truth,
            )
            for label, candidates in work.model_candidates.items()
        }
        random_results = {
            str(seed): _candidate_result(candidates, similarity_by_character)
            for seed, candidates in work.random_candidates.items()
        }
        results.append(
            {
                "row_index": work.row_index,
                "sample_name": work.sample_name,
                "marker": work.marker,
                "restored_character_offset": work.restored_character_offset,
                "ground_truth": work.ground_truth,
                "models": model_results,
                "random": random_results,
            }
        )
    return results


def _candidate_result(
    candidates: Sequence[str],
    similarity_by_character: dict[str, float],
) -> dict[str, Any]:
    similarities = [
        similarity_by_character[character] for character in candidates
    ]
    return {
        "candidates": list(candidates),
        "similarities": similarities,
        "maxsem_at_5": max(similarities),
        "meansem_at_5": sum(similarities) / len(similarities),
    }


def _model_candidate_result(
    candidates: Sequence[str],
    similarity_by_character: dict[str, float],
    ground_truth: str,
) -> dict[str, Any]:
    result = _candidate_result(candidates, similarity_by_character)
    top5_correct = ground_truth in candidates
    without_ground_truth = [
        similarity_by_character[character]
        for character in candidates
        if character != ground_truth
    ]
    if top5_correct and len(without_ground_truth) != 4:
        raise ValueError(
            "A correct top-5 prediction must contain ground truth exactly once."
        )
    return {
        **result,
        "top5_correct": top5_correct,
        "maxsem_without_ground_truth": (
            max(without_ground_truth) if top5_correct else None
        ),
        "meansem_without_ground_truth": (
            sum(without_ground_truth) / len(without_ground_truth)
            if top5_correct
            else None
        ),
    }


def _without_ground_truth_summary(
    accumulator: MetricAccumulator,
) -> dict[str, float | None]:
    result = accumulator.result(empty_as_null=True)
    maximum = result["maxsem_at_5"]
    mean = result["meansem_at_5"]
    return {
        "maxsem_without_ground_truth": (
            float(maximum) if maximum is not None else None
        ),
        "meansem_without_ground_truth": (
            float(mean) if mean is not None else None
        ),
    }


def _random_summary(
    accumulators: dict[int, MetricAccumulator],
) -> dict[str, Any]:
    per_seed = {
        str(seed): accumulator.result()
        for seed, accumulator in accumulators.items()
    }
    max_values = [float(result["maxsem_at_5"]) for result in per_seed.values()]
    mean_values = [
        float(result["meansem_at_5"]) for result in per_seed.values()
    ]
    return {
        "per_seed": per_seed,
        "random_maxsem_at_5_mean": statistics.fmean(max_values)
        if max_values
        else 0.0,
        "random_maxsem_at_5_std": statistics.stdev(max_values)
        if len(max_values) > 1
        else 0.0,
        "random_meansem_at_5_mean": statistics.fmean(mean_values)
        if mean_values
        else 0.0,
        "random_meansem_at_5_std": statistics.stdev(mean_values)
        if len(mean_values) > 1
        else 0.0,
    }


def _ensure_finite(payload: object) -> None:
    if isinstance(payload, float) and not math.isfinite(payload):
        raise ValueError("Semantic evaluation produced a non-finite value.")
    if isinstance(payload, dict):
        for value in payload.values():
            _ensure_finite(value)
    elif isinstance(payload, list):
        for value in payload:
            _ensure_finite(value)


def _build_summary(
    *,
    summary_base: dict[str, Any],
    model_accumulators: dict[str, MetricAccumulator],
    model_cohort_accumulators: dict[str, dict[str, MetricAccumulator]],
    model_correct_without_ground_truth_accumulators: dict[
        str, MetricAccumulator
    ],
    random_accumulators: dict[int, MetricAccumulator],
    processed_pages: int,
    total_pages: int,
) -> dict[str, Any]:
    coverage = summary_base["coverage"]
    processed_positions = next(iter(model_accumulators.values())).count
    model_results = {
        label: {
            **accumulator.result(),
            "correct": {
                **model_cohort_accumulators[label]["correct"].result(
                    empty_as_null=True
                ),
                **_without_ground_truth_summary(
                    model_correct_without_ground_truth_accumulators[label]
                ),
            },
            "incorrect": model_cohort_accumulators[label]["incorrect"].result(
                empty_as_null=True
            ),
            "shared_cohort_coverage": coverage["retained_fraction"],
        }
        for label, accumulator in model_accumulators.items()
    }
    summary = {
        **summary_base,
        "progress": {
            "processed_pages": processed_pages,
            "total_pages": total_pages,
            "processed_positions": processed_positions,
            "total_positions": coverage["evaluated_positions"],
            "completed": processed_pages == total_pages,
        },
        "models": model_results,
        "random": _random_summary(random_accumulators),
    }
    _ensure_finite(summary)
    return summary


def _write_summary_atomic(path: Path, summary: dict[str, Any]) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(
                summary, handle, ensure_ascii=False, indent=2, sort_keys=True
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def evaluate_semantics(
    *,
    input_paths: Sequence[str | Path],
    vocab_path: str | Path,
    output_path: str | Path,
    positions_output_path: str | Path,
    model_name: str = DEFAULT_MODEL,
    revision: str | None = None,
    device: str = "auto",
    dtype: str = "auto",
    batch_size: int = 16,
    random_seeds: Sequence[int] = tuple(range(5)),
    tokenizer: Any | None = None,
    model: Any | None = None,
    resolved_device: torch.device | None = None,
) -> dict[str, Any]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if not random_seeds or len(set(random_seeds)) != len(random_seeds):
        raise ValueError(
            "random_seeds must be a non-empty list of unique integers."
        )
    if tokenizer is None or model is None:
        tokenizer, model, resolved_device = load_sikubert(
            model_name,
            revision=revision,
            device=device,
            dtype=dtype,
        )
    if resolved_device is None:
        resolved_device = next(model.parameters()).device
    model.eval()

    labels, datasets = load_aligned_predictions(input_paths)
    vocabulary, _ = load_character_vocabulary(vocab_path)
    compatible_vocabulary, vocab_report = validate_vocabulary(
        tokenizer,
        vocabulary,
        show_progress=True,
    )
    if len(compatible_vocabulary) < 5:
        raise ValueError(
            "Compatible vocabulary must contain at least five characters."
        )
    eligible_by_row, coverage = build_shared_cohort(
        tokenizer,
        labels,
        datasets,
        show_progress=True,
    )
    compatibility = _compatibility_lookup(tokenizer)
    rngs = {seed: random.Random(seed) for seed in random_seeds}
    model_accumulators = {label: MetricAccumulator() for label in labels}
    model_cohort_accumulators = {
        label: {
            "correct": MetricAccumulator(),
            "incorrect": MetricAccumulator(),
        }
        for label in labels
    }
    model_correct_without_ground_truth_accumulators = {
        label: MetricAccumulator() for label in labels
    }
    random_accumulators = {seed: MetricAccumulator() for seed in random_seeds}
    max_positions = int(getattr(model.config, "max_position_embeddings", 512))
    output = Path(output_path)
    positions_output = Path(positions_output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    positions_output.parent.mkdir(parents=True, exist_ok=True)
    work_chunk: list[PositionWork] = []
    total_pages = len(datasets[0])
    summary_base = {
        "configuration": {
            "inputs": [str(path) for path in input_paths],
            "vocab": str(vocab_path),
            "model": model_name,
            "revision": revision,
            "device": str(resolved_device),
            "dtype": dtype,
            "batch_size": batch_size,
            "random_seeds": list(random_seeds),
            "max_position_embeddings": max_positions,
            "content_window_tokens": max_positions - 2,
            "hidden_state": "final_layer_focal_token",
            "cohort": "shared_strict_compatible_intersection",
        },
        "vocabulary": {
            key: value
            for key, value in vocab_report.items()
            if key != "incompatible"
        },
        "coverage": coverage,
    }
    summary = _build_summary(
        summary_base=summary_base,
        model_accumulators=model_accumulators,
        model_cohort_accumulators=model_cohort_accumulators,
        model_correct_without_ground_truth_accumulators=(
            model_correct_without_ground_truth_accumulators
        ),
        random_accumulators=random_accumulators,
        processed_pages=0,
        total_pages=total_pages,
    )

    def consume_chunk(handle: Any) -> None:
        if not work_chunk:
            return
        results = _score_work_chunk(
            work_chunk,
            model=model,
            tokenizer=tokenizer,
            device=resolved_device,
            batch_size=batch_size,
            compatibility=compatibility,
        )
        for result in results:
            for label, values in result["models"].items():
                model_accumulators[label].add(
                    values["maxsem_at_5"], values["meansem_at_5"]
                )
                cohort = "correct" if values["top5_correct"] else "incorrect"
                model_cohort_accumulators[label][cohort].add(
                    values["maxsem_at_5"], values["meansem_at_5"]
                )
                if values["top5_correct"]:
                    model_correct_without_ground_truth_accumulators[label].add(
                        values["maxsem_without_ground_truth"],
                        values["meansem_without_ground_truth"],
                    )
            for seed_text, values in result["random"].items():
                random_accumulators[int(seed_text)].add(
                    values["maxsem_at_5"], values["meansem_at_5"]
                )
            _ensure_finite(result)
            handle.write(
                json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n"
            )
        work_chunk.clear()

    total_evaluated = int(coverage["evaluated_positions"])
    with (
        tqdm(
            total=total_evaluated,
            desc="SikuBERT positions",
            unit="position",
        ) as progress,
        positions_output.open("w", encoding="utf-8") as handle,
    ):
        for row_index, reference_row in enumerate(datasets[0]):
            eligible_markers = eligible_by_row.get(row_index)
            if eligible_markers:
                target_pairs = parse_target_characters(
                    str(reference_row["target_text"])
                )
                target_map = dict(target_pairs)
                restored = restore_input_text(
                    str(reference_row["input_text"]), target_pairs
                )
                tokenized_page = tokenize_restored_page(
                    tokenizer, restored.text
                )
                sample_name = str(
                    reference_row.get("sample_name") or f"row-{row_index + 1}"
                )
                for marker in eligible_markers:
                    window = build_focal_window_from_tokens(
                        tokenizer,
                        tokenized_page,
                        restored.character_offsets[marker],
                        max_position_embeddings=max_positions,
                    )
                    model_candidates = {
                        label: list(rows[row_index]["top5_predictions"][marker])
                        for label, rows in zip(labels, datasets)
                    }
                    random_candidates = {
                        seed: rng.sample(compatible_vocabulary, 5)
                        for seed, rng in rngs.items()
                    }
                    work_chunk.append(
                        PositionWork(
                            row_index=row_index + 1,
                            sample_name=sample_name,
                            marker=marker,
                            restored_character_offset=restored.character_offsets[
                                marker
                            ],
                            ground_truth=target_map[marker],
                            base_input_ids=window.input_ids,
                            focal_token_index=window.focal_token_index,
                            model_candidates=model_candidates,
                            random_candidates=random_candidates,
                        )
                    )
                    if len(work_chunk) >= 32:
                        size = len(work_chunk)
                        consume_chunk(handle)
                        progress.update(size)
            size = len(work_chunk)
            consume_chunk(handle)
            progress.update(size)
            handle.flush()
            summary = _build_summary(
                summary_base=summary_base,
                model_accumulators=model_accumulators,
                model_cohort_accumulators=model_cohort_accumulators,
                model_correct_without_ground_truth_accumulators=(
                    model_correct_without_ground_truth_accumulators
                ),
                random_accumulators=random_accumulators,
                processed_pages=row_index + 1,
                total_pages=total_pages,
            )
            _write_summary_atomic(output, summary)
    if not total_pages:
        _write_summary_atomic(output, summary)
    return summary


def _print_summary(summary: dict[str, Any]) -> None:
    coverage = summary["coverage"]
    logging.info(
        "Shared cohort: %d/%d positions (%.2f%%)",
        coverage["evaluated_positions"],
        coverage["total_positions"],
        100.0 * coverage["retained_fraction"],
    )
    print(
        "model\tcohort\tMaxSem@5\tMeanSem@5\t"
        "MaxSem(no-GT)\tMeanSem(no-GT)\tpositions"
    )
    for label, values in summary["models"].items():
        for cohort, cohort_values in (
            ("all", values),
            ("correct", values["correct"]),
            ("incorrect", values["incorrect"]),
        ):
            maximum = cohort_values["maxsem_at_5"]
            mean = cohort_values["meansem_at_5"]
            maximum_without_ground_truth = cohort_values.get(
                "maxsem_without_ground_truth"
            )
            mean_without_ground_truth = cohort_values.get(
                "meansem_without_ground_truth"
            )
            maximum_text = "null" if maximum is None else f"{maximum:.6f}"
            mean_text = "null" if mean is None else f"{mean:.6f}"
            maximum_without_ground_truth_text = (
                "null"
                if maximum_without_ground_truth is None
                else f"{maximum_without_ground_truth:.6f}"
            )
            mean_without_ground_truth_text = (
                "null"
                if mean_without_ground_truth is None
                else f"{mean_without_ground_truth:.6f}"
            )
            print(
                f"{label}\t{cohort}\t{maximum_text}\t{mean_text}\t"
                f"{maximum_without_ground_truth_text}\t"
                f"{mean_without_ground_truth_text}\t"
                f"{cohort_values['evaluated_positions']}"
            )
    random_values = summary["random"]
    print(
        "random\tall\t"
        f"{random_values['random_maxsem_at_5_mean']:.6f} ± "
        f"{random_values['random_maxsem_at_5_std']:.6f}\t"
        f"{random_values['random_meansem_at_5_mean']:.6f} ± "
        f"{random_values['random_meansem_at_5_std']:.6f}\t"
        "null\tnull\t"
        f"{coverage['evaluated_positions']}"
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = parse_args()
    summary = evaluate_semantics(
        input_paths=args.input,
        vocab_path=args.vocab,
        output_path=args.output,
        positions_output_path=args.positions_output,
        model_name=args.model,
        revision=args.revision,
        device=args.device,
        dtype=args.dtype,
        batch_size=args.batch_size,
        random_seeds=args.random_seeds,
    )
    _print_summary(summary)


if __name__ == "__main__":
    main()
