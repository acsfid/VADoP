import json
import sys
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from src.evaluation.jsonl_eval import evaluate_jsonl
from src.evaluation.metrics import (
    compute_top1_grade_counts,
    compute_cer_counts,
    crop_prediction_for_metrics,
    compute_mask_token_counts,
    compute_top1_counts,
    compute_top5_counts,
    compute_top5_grade_counts,
    compute_prf,
    evaluate_sample,
    extract_mask_tokens,
    summarize_samples,
    tokenize_for_cer,
)


def test_extract_mask_tokens_preserves_duplicates_and_order():
    assert extract_mask_tokens(
        "<|extra_1|>甲<|extra_0|><|extra_1|>"
    ) == ["<|extra_1|>", "<|extra_0|>", "<|extra_1|>"]


def test_mask_token_prf_uses_multiset_overlap():
    overlap, target_count, prediction_count = compute_mask_token_counts(
        "<|extra_0|>甲<|extra_1|><|extra_1|>",
        "<|extra_1|>乙<|extra_1|><|extra_2|>",
    )

    assert (overlap, target_count, prediction_count) == (2, 3, 3)
    assert compute_prf(overlap, target_count, prediction_count) == (
        pytest.approx(2 / 3),
        pytest.approx(2 / 3),
        pytest.approx(2 / 3),
    )


def test_top1_accuracy_compares_raw_next_character_for_target_masks():
    assert compute_top1_counts(
        "<|extra_0|>甲 <|extra_1|>乙",
        "<|extra_0|>甲 <|extra_1|>丙",
    ) == (1, 2)


def test_top1_accuracy_uses_raw_character_without_space_normalization():
    assert compute_top1_counts("<|extra_0|>甲", "<|extra_0|> 甲") == (0, 1)


def test_top1_grade_counts_group_by_mask_damage_grade():
    counts = compute_top1_grade_counts(
        (
            "<|extra_0|>甲"
            "<|extra_1|>乙"
            "<|extra_2|>丙"
            "<|extra_3|>丁"
        ),
        (
            "<|extra_0|>甲"
            "<|extra_1|>丙"
            "<|extra_2|>丙"
            "<|extra_3|>丁"
        ),
        [
            {"token": "<|extra_0|>", "char_index": 0, "grade": "light"},
            {"token": "<|extra_1|>", "char_index": 1, "grade": "medium"},
            {"token": "<|extra_2|>", "char_index": 2, "grade": "severe"},
            {"token": "<|extra_3|>", "char_index": 3, "grade": "unknown"},
            {"token": "<|extra_4|>", "char_index": 4, "grade": "light"},
            {"token": "<|extra_5|>", "grade": None},
            "bad",
        ],
    )

    assert (counts["light"].correct, counts["light"].total) == (1, 1)
    assert (counts["medium"].correct, counts["medium"].total) == (0, 1)
    assert (counts["severe"].correct, counts["severe"].total) == (1, 1)


def test_top5_accuracy_counts_ground_truth_char_at_any_top5_rank():
    assert compute_top5_counts(
        (
            "<|extra_0|>甲"
            "<|extra_1|>乙"
            "<|extra_2|>丙"
            "<|extra_3|>丁"
            "<|extra_4|>戊"
            "<|extra_5|>己"
        ),
        {
            "<|extra_0|>": ["甲", "子", "丑", "寅", "卯"],
            "<|extra_1|>": ["子", "乙", "丑", "寅", "卯"],
            "<|extra_2|>": ["子", "丑", "丙", "寅", "卯"],
            "<|extra_3|>": ["子", "丑", "寅", "丁", "卯"],
            "<|extra_4|>": ["子", "丑", "寅", "卯", "戊"],
            "<|extra_5|>": ["子", "丑", "寅", "卯", "辰"],
        },
    ) == (5, 6)


def test_top5_accuracy_looks_up_candidates_by_marker_key():
    assert compute_top5_counts(
        "<|extra_0|>甲<|extra_1|>文",
        {
            "<|extra_1|>": ["字", "文", "句", "語", "言"],
            "<|extra_0|>": ["丙", "甲", "丁", "戊", "己"],
        },
    ) == (2, 2)


def test_top5_accuracy_counts_missing_or_malformed_entries_as_incorrect():
    assert compute_top5_counts(
        (
            "<|extra_0|>甲"
            "<|extra_1|>乙"
            "<|extra_2|>丙"
            "<|extra_3|>丁"
            "<|extra_4|>戊"
        ),
        {
            "<|extra_0|>": ["甲", "子", "丑", "寅", "卯"],
            "<|extra_1|>": "乙",
            "<|extra_2|>": ["丙"],
            "<|extra_4|>": ["戊", "子", "丑", "寅", "卯", "辰"],
        },
    ) == (1, 5)


def test_top5_accuracy_rejects_duplicate_target_mask_tokens():
    with pytest.raises(ValueError, match="unique mask tokens"):
        compute_top5_counts(
            "<|extra_0|>甲<|extra_0|>乙",
            {"<|extra_0|>": ["甲", "乙", "丙", "丁", "戊"]},
        )


def test_top5_grade_counts_group_by_mask_damage_grade():
    counts = compute_top5_grade_counts(
        "<|extra_0|>甲<|extra_1|>乙<|extra_2|>丙",
        {
            "<|extra_0|>": ["甲", "子", "丑", "寅", "卯"],
            "<|extra_1|>": ["子", "丑", "寅", "卯", "辰"],
            "<|extra_2|>": ["子", "丑", "丙", "寅", "卯"],
        },
        [
            {"token": "<|extra_0|>", "char_index": 0, "grade": "light"},
            {"token": "<|extra_1|>", "char_index": 1, "grade": "medium"},
            {"token": "<|extra_2|>", "char_index": 2, "grade": "severe"},
        ],
    )

    assert (counts["light"].correct, counts["light"].total) == (1, 1)
    assert (counts["medium"].correct, counts["medium"].total) == (0, 1)
    assert (counts["severe"].correct, counts["severe"].total) == (1, 1)


def test_cer_tokenization_counts_placeholder_as_one_unit():
    assert tokenize_for_cer("甲<|extra_0|>乙") == [
        "甲",
        "<|extra_0|>",
        "乙",
    ]
    assert compute_cer_counts("甲<|extra_0|>乙", "甲<|extra_1|>乙") == (1, 3)


def test_crop_prediction_for_metrics_uses_two_cer_units_per_target_mask():
    assert crop_prediction_for_metrics(
        "<|extra_0|>甲",
        "<|extra_0|>甲丙<|extra_1|>",
    ) == "<|extra_0|>甲"


def test_crop_prediction_for_metrics_keeps_mask_markers_atomic():
    assert crop_prediction_for_metrics(
        "<|extra_0|>甲",
        "<|extra_0|><|extra_1|>甲",
    ) == "<|extra_0|><|extra_1|>"


def test_sample_metrics_use_cropped_prediction_and_keep_full_metrics():
    sample = evaluate_sample(
        {
            "sample_name": "sample",
            "input_text": "x",
            "target_text": "<|extra_0|>甲",
            "prediction_text": "<|extra_0|>甲丙<|extra_1|>",
        },
        fallback_sample_name="row-1",
    )

    assert sample.cer == pytest.approx(0.0)
    assert sample.mask_token_f1 == pytest.approx(1.0)
    assert sample.prediction_mask_count == 1
    assert sample.cer_full == pytest.approx(1.0)
    assert sample.cer_full_distance == 2
    assert sample.cer_full_target_units == 2
    assert sample.mask_token_f1_full == pytest.approx(2 / 3)
    assert sample.prediction_mask_count_full == 2


def test_sample_metrics_crop_to_empty_prediction_for_zero_mask_target():
    sample = evaluate_sample(
        {
            "sample_name": "sample",
            "input_text": "x",
            "target_text": "甲",
            "prediction_text": "<|extra_0|>甲",
        },
        fallback_sample_name="row-1",
    )

    assert sample.cer == pytest.approx(1.0)
    assert sample.mask_token_f1 == pytest.approx(1.0)
    assert sample.prediction_mask_count == 0
    assert sample.cer_full == pytest.approx(1.0)
    assert sample.mask_token_f1_full == pytest.approx(0.0)
    assert sample.prediction_mask_count_full == 1


def test_sample_and_summary_metrics_include_macro_and_micro_top1():
    rows = [
        {
            "sample_name": "first",
            "input_text": "x",
            "target_text": "<|extra_0|>甲<|extra_1|>乙",
            "prediction_text": "<|extra_0|>甲<|extra_1|>丙",
            "top5_predictions": {
                "<|extra_0|>": ["甲", "丁", "戊", "己", "庚"],
                "<|extra_1|>": ["丙", "丁", "戊", "己", "庚"],
            },
            "mask_damage_grades": [
                {"token": "<|extra_0|>", "char_index": 0, "grade": "light"},
                {"token": "<|extra_1|>", "char_index": 1, "grade": "medium"},
            ],
        },
        {
            "sample_name": "second",
            "input_text": "y",
            "target_text": "<|extra_0|>文",
            "prediction_text": "<|extra_0|>文",
            "top5_predictions": {
                "<|extra_0|>": ["字", "文", "句", "語", "言"],
            },
            "mask_damage_grades": [
                {"token": "<|extra_0|>", "char_index": 0, "grade": "light"},
            ],
        },
    ]
    samples = [
        evaluate_sample(row, fallback_sample_name=f"row-{index}")
        for index, row in enumerate(rows, start=1)
    ]
    summary = summarize_samples(samples)

    assert samples[0].top1_accuracy == pytest.approx(0.5)
    assert samples[1].top1_accuracy == pytest.approx(1.0)
    assert summary.top1_macro_accuracy == pytest.approx(0.75)
    assert summary.top1_micro_accuracy == pytest.approx(2 / 3)
    assert samples[0].top5_accuracy == pytest.approx(0.5)
    assert samples[1].top5_accuracy == pytest.approx(1.0)
    assert summary.top5_macro_accuracy == pytest.approx(0.75)
    assert summary.top5_micro_accuracy == pytest.approx(2 / 3)
    assert summary.top1_light_accuracy == pytest.approx(1.0)
    assert summary.top1_light_correct == 2
    assert summary.top1_light_total == 2
    assert summary.top1_medium_accuracy == pytest.approx(0.0)
    assert summary.top1_medium_correct == 0
    assert summary.top1_medium_total == 1
    assert summary.top1_severe_accuracy is None
    assert summary.top1_severe_correct == 0
    assert summary.top1_severe_total == 0
    assert summary.top5_light_accuracy == pytest.approx(1.0)
    assert summary.top5_medium_accuracy == pytest.approx(0.0)
    assert summary.top5_severe_accuracy is None
    assert summary.cer_full == pytest.approx(summary.cer)
    assert summary.mask_token_f1_full == pytest.approx(summary.mask_token_f1)


def test_jsonl_eval_writes_outputs_and_logs_to_wandb(monkeypatch, tmp_path):
    prediction_path = tmp_path / "predictions.jsonl"
    prediction_path.write_text(
        json.dumps(
            {
                "sample_name": "sample",
                "input_text": "input",
                "target_text": "<|extra_0|>甲",
                "prediction_text": "<|extra_0|>甲",
                "top5_predictions": {
                    "<|extra_0|>": ["甲", "乙", "丙", "丁", "戊"],
                },
                "mask_damage_grades": [
                    {
                        "token": "<|extra_0|>",
                        "char_index": 0,
                        "grade": "light",
                    }
                ],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    calls = {}

    class FakeTable:
        def __init__(self, columns):
            self.columns = columns
            self.rows = []

        def add_data(self, *values):
            self.rows.append(values)

    class FakeRun:
        def __init__(self):
            self.summary = {}
            self.logged = []
            self.finished = False

        def log(self, payload):
            self.logged.append(payload)

        def finish(self):
            self.finished = True

    fake_run = FakeRun()

    def fake_init(**kwargs):
        calls["init"] = kwargs
        return fake_run

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=fake_init, Table=FakeTable),
    )

    summary, samples, log_file, sample_metrics_path = evaluate_jsonl(
        input_path=prediction_path,
        training_run_id="train-123",
        exp_id="1b",
        run_name="1b-train-123-val",
        split="val",
    )

    assert summary.top1_micro_accuracy == pytest.approx(1.0)
    assert summary.top5_micro_accuracy == pytest.approx(1.0)
    assert summary.top1_light_accuracy == pytest.approx(1.0)
    assert summary.top5_light_accuracy == pytest.approx(1.0)
    assert summary.top1_medium_accuracy is None
    assert fake_run.summary["eval/top1_light_accuracy"] == pytest.approx(1.0)
    assert fake_run.summary["eval/top5_light_total"] == 1
    assert fake_run.summary["eval/top1_medium_accuracy"] is None
    assert samples[0].sample_name == "sample"
    assert log_file == tmp_path / "predictions_eval.log"
    assert sample_metrics_path == tmp_path / "predictions_eval_samples.jsonl"
    assert log_file.exists()
    assert sample_metrics_path.exists()
    assert calls["init"]["project"] == "hdr-eval"
    assert calls["init"]["name"] == "1b-train-123-val"
    assert calls["init"]["config"]["exp_id"] == "1b"
    assert calls["init"]["config"]["training_run_id"] == "train-123"
    assert calls["init"]["config"]["split"] == "val"
    assert "val" in calls["init"]["tags"]
    assert fake_run.summary["eval/sample_count"] == 1
    assert fake_run.summary["eval/cer-full"] == pytest.approx(0.0)
    assert fake_run.summary["eval/mask_token_f1-full"] == pytest.approx(1.0)
    assert fake_run.finished

    written = [
        json.loads(line)
        for line in sample_metrics_path.read_text(encoding="utf-8").splitlines()
    ]
    expected_sample = asdict(samples[0])
    expected_sample.pop("_top1_grade_counts")
    expected_sample.pop("_top5_grade_counts")
    assert written == [expected_sample]
    assert "_top1_grade_counts" not in written[0]
    assert "_top5_grade_counts" not in written[0]
    assert "cer_full" in written[0]
    assert "mask_token_f1_full" in written[0]


def test_jsonl_eval_rejects_rows_missing_required_fields(tmp_path):
    prediction_path = tmp_path / "bad.jsonl"
    prediction_path.write_text(
        json.dumps({"input_text": "input", "target_text": "target"}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing fields: prediction_text"):
        evaluate_jsonl(
            input_path=prediction_path,
            training_run_id="train-123",
            exp_id="1b",
        )
