"""First-pass metrics for inference JSONL evaluation."""

from __future__ import annotations

import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Sequence

MASK_TOKEN_PATTERN = re.compile(r"<\|extra_\d+\|>")
MASK_DAMAGE_GRADES = ("light", "medium", "severe")


@dataclass(frozen=True)
class GradeCounts:
    correct: int = 0
    total: int = 0


@dataclass(frozen=True)
class SampleMetrics:
    sample_name: str
    mask_token_precision: float
    mask_token_recall: float
    mask_token_f1: float
    mask_token_overlap: int
    target_mask_count: int
    prediction_mask_count: int
    mask_token_precision_full: float
    mask_token_recall_full: float
    mask_token_f1_full: float
    mask_token_overlap_full: int
    prediction_mask_count_full: int
    top1_accuracy: float
    top1_correct: int
    top1_total: int
    top5_accuracy: float
    top5_correct: int
    top5_total: int
    cer: float
    cer_distance: int
    cer_target_units: int
    cer_full: float
    cer_full_distance: int
    cer_full_target_units: int
    _top1_grade_counts: dict[str, GradeCounts] = field(default_factory=dict)
    _top5_grade_counts: dict[str, GradeCounts] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationSummary:
    sample_count: int
    mask_token_precision: float
    mask_token_recall: float
    mask_token_f1: float
    mask_token_overlap: int
    target_mask_count: int
    prediction_mask_count: int
    mask_token_precision_full: float
    mask_token_recall_full: float
    mask_token_f1_full: float
    mask_token_overlap_full: int
    prediction_mask_count_full: int
    top1_macro_accuracy: float
    top1_micro_accuracy: float
    top1_correct: int
    top1_total: int
    top5_macro_accuracy: float
    top5_micro_accuracy: float
    top5_correct: int
    top5_total: int
    top1_light_accuracy: float | None
    top1_light_correct: int
    top1_light_total: int
    top1_medium_accuracy: float | None
    top1_medium_correct: int
    top1_medium_total: int
    top1_severe_accuracy: float | None
    top1_severe_correct: int
    top1_severe_total: int
    top5_light_accuracy: float | None
    top5_light_correct: int
    top5_light_total: int
    top5_medium_accuracy: float | None
    top5_medium_correct: int
    top5_medium_total: int
    top5_severe_accuracy: float | None
    top5_severe_correct: int
    top5_severe_total: int
    cer: float
    cer_distance: int
    cer_target_units: int
    cer_full: float
    cer_full_distance: int
    cer_full_target_units: int


def extract_mask_tokens(text: str) -> list[str]:
    """Return all mask tokens in text, preserving duplicates and order."""

    return MASK_TOKEN_PATTERN.findall(str(text))


def tokenize_for_cer(text: str) -> list[str]:
    """Tokenize text so each mask marker is one unit and other chars are units."""

    value = str(text)
    units: list[str] = []
    cursor = 0
    for match in MASK_TOKEN_PATTERN.finditer(value):
        units.extend(value[cursor : match.start()])
        units.append(match.group(0))
        cursor = match.end()
    units.extend(value[cursor:])
    return units


def crop_prediction_for_metrics(target_text: str, prediction_text: str) -> str:
    """Crop prediction to two CER units per target mask token."""

    limit = len(extract_mask_tokens(target_text)) * 2
    return "".join(tokenize_for_cer(prediction_text)[:limit])


def levenshtein_distance(left: Sequence[str], right: Sequence[str]) -> int:
    """Compute Levenshtein distance over arbitrary token sequences."""

    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)

    previous = list(range(len(right) + 1))
    for left_index, left_item in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_item in enumerate(right, start=1):
            insert_cost = current[right_index - 1] + 1
            delete_cost = previous[right_index] + 1
            replace_cost = previous[right_index - 1] + (
                left_item != right_item
            )
            current.append(min(insert_cost, delete_cost, replace_cost))
        previous = current
    return previous[-1]


def compute_mask_token_counts(
    target_text: str,
    prediction_text: str,
) -> tuple[int, int, int]:
    """Return overlap, target mask count, and prediction mask count."""

    target_tokens = Counter(extract_mask_tokens(target_text))
    prediction_tokens = Counter(extract_mask_tokens(prediction_text))
    overlap = sum((target_tokens & prediction_tokens).values())
    return overlap, sum(target_tokens.values()), sum(prediction_tokens.values())


def compute_prf(
    overlap: int,
    target_count: int,
    prediction_count: int,
) -> tuple[float, float, float]:
    """Compute precision, recall, and F1 for mask-token overlap counts."""

    if target_count == 0 and prediction_count == 0:
        return 1.0, 1.0, 1.0
    precision = overlap / prediction_count if prediction_count else 0.0
    recall = overlap / target_count if target_count else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return precision, recall, f1


def _next_raw_character(text: str, marker_match: re.Match[str]) -> str:
    index = marker_match.end()
    if index >= len(text):
        return ""
    return text[index]


def _next_characters_by_mask(text: str) -> dict[str, deque[str]]:
    next_chars: dict[str, deque[str]] = defaultdict(deque)
    for match in MASK_TOKEN_PATTERN.finditer(str(text)):
        next_chars[match.group(0)].append(_next_raw_character(str(text), match))
    return next_chars


def _grade_by_mask_token(mask_damage_grades: object) -> dict[str, str]:
    if not isinstance(mask_damage_grades, list):
        return {}

    grades: dict[str, str] = {}
    for entry in mask_damage_grades:
        if not isinstance(entry, dict):
            continue
        token = entry.get("token")
        grade = entry.get("grade")
        if not isinstance(token, str) or not isinstance(grade, str):
            continue
        if grade not in MASK_DAMAGE_GRADES:
            continue
        grades.setdefault(token, grade)
    return grades


def _empty_grade_counts() -> dict[str, GradeCounts]:
    return {grade: GradeCounts() for grade in MASK_DAMAGE_GRADES}


def _grade_counts_from_mutable(
    counts: dict[str, list[int]],
) -> dict[str, GradeCounts]:
    return {
        grade: GradeCounts(correct=counts[grade][0], total=counts[grade][1])
        for grade in MASK_DAMAGE_GRADES
    }


def compute_top1_counts(
    target_text: str,
    prediction_text: str,
) -> tuple[int, int]:
    """Compare raw next characters for each target mask token occurrence."""

    prediction_next_chars = _next_characters_by_mask(prediction_text)
    correct = 0
    total = 0
    for target_match in MASK_TOKEN_PATTERN.finditer(str(target_text)):
        total += 1
        marker = target_match.group(0)
        target_next = _next_raw_character(str(target_text), target_match)
        prediction_next = (
            prediction_next_chars[marker].popleft()
            if prediction_next_chars[marker]
            else ""
        )
        if prediction_next == target_next:
            correct += 1
    return correct, total


def compute_top1_grade_counts(
    target_text: str,
    prediction_text: str,
    mask_damage_grades: object,
) -> dict[str, GradeCounts]:
    """Compare raw next characters for target masks grouped by damage grade."""

    token_grades = _grade_by_mask_token(mask_damage_grades)
    if not token_grades:
        return _empty_grade_counts()

    prediction_next_chars = _next_characters_by_mask(prediction_text)
    counts = {grade: [0, 0] for grade in MASK_DAMAGE_GRADES}
    for target_match in MASK_TOKEN_PATTERN.finditer(str(target_text)):
        marker = target_match.group(0)
        grade = token_grades.get(marker)
        if grade is None:
            continue
        counts[grade][1] += 1
        target_next = _next_raw_character(str(target_text), target_match)
        prediction_next = (
            prediction_next_chars[marker].popleft()
            if prediction_next_chars[marker]
            else ""
        )
        if prediction_next == target_next:
            counts[grade][0] += 1
    return _grade_counts_from_mutable(counts)


def _top5_candidates_for_marker(
    top5_predictions: dict[str, Any],
    marker: str,
) -> list[str]:
    """Return exactly five top-5 candidates for one mask token."""

    candidates = top5_predictions.get(marker)
    if not isinstance(candidates, list):
        return []
    if len(candidates) != 5:
        return []
    return [str(candidate) for candidate in candidates]


def compute_top5_counts(
    target_text: str,
    top5_predictions: object,
) -> tuple[int, int]:
    """Count top-5 hits by target mask token key."""

    entries = top5_predictions if isinstance(top5_predictions, dict) else {}
    seen_markers: set[str] = set()
    correct = 0
    total = 0
    for target_match in MASK_TOKEN_PATTERN.finditer(str(target_text)):
        total += 1
        marker = target_match.group(0)
        if marker in seen_markers:
            raise ValueError(
                "Top-5 evaluation requires unique mask tokens in target_text; "
                f"duplicate marker {marker!r} was found."
            )
        seen_markers.add(marker)
        target_next = _next_raw_character(str(target_text), target_match)
        if target_next in _top5_candidates_for_marker(entries, marker):
            correct += 1
    return correct, total


def compute_top5_grade_counts(
    target_text: str,
    top5_predictions: object,
    mask_damage_grades: object,
) -> dict[str, GradeCounts]:
    """Count top-5 hits by target mask token key grouped by damage grade."""

    entries = top5_predictions if isinstance(top5_predictions, dict) else {}
    token_grades = _grade_by_mask_token(mask_damage_grades)
    if not token_grades:
        return _empty_grade_counts()

    seen_markers: set[str] = set()
    counts = {grade: [0, 0] for grade in MASK_DAMAGE_GRADES}
    for target_match in MASK_TOKEN_PATTERN.finditer(str(target_text)):
        marker = target_match.group(0)
        if marker in seen_markers:
            raise ValueError(
                "Top-5 evaluation requires unique mask tokens in target_text; "
                f"duplicate marker {marker!r} was found."
            )
        seen_markers.add(marker)
        grade = token_grades.get(marker)
        if grade is None:
            continue
        counts[grade][1] += 1
        target_next = _next_raw_character(str(target_text), target_match)
        if target_next in _top5_candidates_for_marker(entries, marker):
            counts[grade][0] += 1
    return _grade_counts_from_mutable(counts)


def compute_cer_counts(
    target_text: str,
    prediction_text: str,
) -> tuple[int, int]:
    """Return edit distance and target unit count for placeholder-aware CER."""

    target_units = tokenize_for_cer(target_text)
    prediction_units = tokenize_for_cer(prediction_text)
    return levenshtein_distance(prediction_units, target_units), len(target_units)


def evaluate_sample(
    row: dict[str, object],
    *,
    fallback_sample_name: str,
) -> SampleMetrics:
    """Compute all first-pass metrics for one prediction JSONL row."""

    sample_name = str(row.get("sample_name") or fallback_sample_name)
    target_text = str(row["target_text"])
    prediction_text = str(row["prediction_text"])
    cropped_prediction_text = crop_prediction_for_metrics(
        target_text,
        prediction_text,
    )
    overlap, target_count, prediction_count = compute_mask_token_counts(
        target_text,
        cropped_prediction_text,
    )
    precision, recall, f1 = compute_prf(overlap, target_count, prediction_count)
    full_overlap, _, full_prediction_count = compute_mask_token_counts(
        target_text,
        prediction_text,
    )
    full_precision, full_recall, full_f1 = compute_prf(
        full_overlap,
        target_count,
        full_prediction_count,
    )
    top1_correct, top1_total = compute_top1_counts(target_text, prediction_text)
    top5_correct, top5_total = compute_top5_counts(
        target_text,
        row.get("top5_predictions", {}),
    )
    top1_grade_counts = compute_top1_grade_counts(
        target_text,
        prediction_text,
        row.get("mask_damage_grades", []),
    )
    top5_grade_counts = compute_top5_grade_counts(
        target_text,
        row.get("top5_predictions", {}),
        row.get("mask_damage_grades", []),
    )
    cer_distance, cer_target_units = compute_cer_counts(
        target_text,
        cropped_prediction_text,
    )
    cer_full_distance, cer_full_target_units = compute_cer_counts(
        target_text,
        prediction_text,
    )
    return SampleMetrics(
        sample_name=sample_name,
        mask_token_precision=precision,
        mask_token_recall=recall,
        mask_token_f1=f1,
        mask_token_overlap=overlap,
        target_mask_count=target_count,
        prediction_mask_count=prediction_count,
        mask_token_precision_full=full_precision,
        mask_token_recall_full=full_recall,
        mask_token_f1_full=full_f1,
        mask_token_overlap_full=full_overlap,
        prediction_mask_count_full=full_prediction_count,
        top1_accuracy=top1_correct / top1_total if top1_total else 1.0,
        top1_correct=top1_correct,
        top1_total=top1_total,
        top5_accuracy=top5_correct / top5_total if top5_total else 1.0,
        top5_correct=top5_correct,
        top5_total=top5_total,
        cer=cer_distance / cer_target_units if cer_target_units else 0.0,
        cer_distance=cer_distance,
        cer_target_units=cer_target_units,
        cer_full=(
            cer_full_distance / cer_full_target_units
            if cer_full_target_units
            else 0.0
        ),
        cer_full_distance=cer_full_distance,
        cer_full_target_units=cer_full_target_units,
        _top1_grade_counts=top1_grade_counts,
        _top5_grade_counts=top5_grade_counts,
    )


def _sum_grade_counts(
    samples: list[SampleMetrics],
    field_name: str,
) -> dict[str, GradeCounts]:
    totals = {grade: [0, 0] for grade in MASK_DAMAGE_GRADES}
    for sample in samples:
        sample_counts = getattr(sample, field_name)
        for grade in MASK_DAMAGE_GRADES:
            counts = sample_counts.get(grade, GradeCounts())
            totals[grade][0] += counts.correct
            totals[grade][1] += counts.total
    return _grade_counts_from_mutable(totals)


def _grade_accuracy(counts: GradeCounts) -> float | None:
    if counts.total == 0:
        return None
    return counts.correct / counts.total


def summarize_samples(samples: list[SampleMetrics]) -> EvaluationSummary:
    """Aggregate per-sample metrics into one evaluation summary."""

    overlap = sum(sample.mask_token_overlap for sample in samples)
    target_mask_count = sum(sample.target_mask_count for sample in samples)
    prediction_mask_count = sum(
        sample.prediction_mask_count for sample in samples
    )
    precision, recall, f1 = compute_prf(
        overlap,
        target_mask_count,
        prediction_mask_count,
    )
    full_overlap = sum(sample.mask_token_overlap_full for sample in samples)
    full_prediction_mask_count = sum(
        sample.prediction_mask_count_full for sample in samples
    )
    full_precision, full_recall, full_f1 = compute_prf(
        full_overlap,
        target_mask_count,
        full_prediction_mask_count,
    )
    top1_correct = sum(sample.top1_correct for sample in samples)
    top1_total = sum(sample.top1_total for sample in samples)
    top5_correct = sum(sample.top5_correct for sample in samples)
    top5_total = sum(sample.top5_total for sample in samples)
    top1_grade_counts = _sum_grade_counts(samples, "_top1_grade_counts")
    top5_grade_counts = _sum_grade_counts(samples, "_top5_grade_counts")
    cer_distance = sum(sample.cer_distance for sample in samples)
    cer_target_units = sum(sample.cer_target_units for sample in samples)
    cer_full_distance = sum(sample.cer_full_distance for sample in samples)
    cer_full_target_units = sum(
        sample.cer_full_target_units for sample in samples
    )
    return EvaluationSummary(
        sample_count=len(samples),
        mask_token_precision=precision,
        mask_token_recall=recall,
        mask_token_f1=f1,
        mask_token_overlap=overlap,
        target_mask_count=target_mask_count,
        prediction_mask_count=prediction_mask_count,
        mask_token_precision_full=full_precision,
        mask_token_recall_full=full_recall,
        mask_token_f1_full=full_f1,
        mask_token_overlap_full=full_overlap,
        prediction_mask_count_full=full_prediction_mask_count,
        top1_macro_accuracy=(
            sum(sample.top1_accuracy for sample in samples) / len(samples)
            if samples
            else 0.0
        ),
        top1_micro_accuracy=top1_correct / top1_total if top1_total else 1.0,
        top1_correct=top1_correct,
        top1_total=top1_total,
        top5_macro_accuracy=(
            sum(sample.top5_accuracy for sample in samples) / len(samples)
            if samples
            else 0.0
        ),
        top5_micro_accuracy=top5_correct / top5_total if top5_total else 1.0,
        top5_correct=top5_correct,
        top5_total=top5_total,
        top1_light_accuracy=_grade_accuracy(top1_grade_counts["light"]),
        top1_light_correct=top1_grade_counts["light"].correct,
        top1_light_total=top1_grade_counts["light"].total,
        top1_medium_accuracy=_grade_accuracy(top1_grade_counts["medium"]),
        top1_medium_correct=top1_grade_counts["medium"].correct,
        top1_medium_total=top1_grade_counts["medium"].total,
        top1_severe_accuracy=_grade_accuracy(top1_grade_counts["severe"]),
        top1_severe_correct=top1_grade_counts["severe"].correct,
        top1_severe_total=top1_grade_counts["severe"].total,
        top5_light_accuracy=_grade_accuracy(top5_grade_counts["light"]),
        top5_light_correct=top5_grade_counts["light"].correct,
        top5_light_total=top5_grade_counts["light"].total,
        top5_medium_accuracy=_grade_accuracy(top5_grade_counts["medium"]),
        top5_medium_correct=top5_grade_counts["medium"].correct,
        top5_medium_total=top5_grade_counts["medium"].total,
        top5_severe_accuracy=_grade_accuracy(top5_grade_counts["severe"]),
        top5_severe_correct=top5_grade_counts["severe"].correct,
        top5_severe_total=top5_grade_counts["severe"].total,
        cer=cer_distance / cer_target_units if cer_target_units else 0.0,
        cer_distance=cer_distance,
        cer_target_units=cer_target_units,
        cer_full=(
            cer_full_distance / cer_full_target_units
            if cer_full_target_units
            else 0.0
        ),
        cer_full_distance=cer_full_distance,
        cer_full_target_units=cer_full_target_units,
    )
