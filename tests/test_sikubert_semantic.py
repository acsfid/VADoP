import json
from types import SimpleNamespace

import pytest
import torch

import src.evaluation.sikubert_semantic as semantic_module
from scripts.evaluation.validate_sikubert_vocab import validate_vocab_file
from src.evaluation.sikubert import (
    build_focal_window,
    encode_focal_hidden_states,
    load_character_vocabulary,
    parse_target_characters,
    restore_input_text,
    validate_character,
)
from src.evaluation.sikubert_semantic import (
    build_shared_cohort,
    evaluate_semantics,
    load_aligned_predictions,
)


class FakeTokenizer:
    pad_token_id = 0
    cls_token_id = 1
    sep_token_id = 2
    unk_token_id = 3
    all_special_ids = [0, 1, 2, 3, 90]

    def __init__(self):
        characters = "前中後甲乙丙丁戊己庚辛壬癸天地玄黃宇宙洪荒"
        self.ids = {
            character: index + 10 for index, character in enumerate(characters)
        }
        self.tokens = {value: key for key, value in self.ids.items()}
        self.tokens.update({0: "[PAD]", 1: "[CLS]", 2: "[SEP]", 3: "[UNK]"})

    def _encode_character(self, character):
        if character == "M":
            return [80, 81]
        if character == "S":
            return [90]
        if character == "N":
            return [91]
        return [self.ids.get(character, self.unk_token_id)]

    def __call__(
        self,
        text,
        *,
        add_special_tokens=False,
        return_offsets_mapping=False,
    ):
        assert not add_special_tokens
        input_ids = []
        offsets = []
        for offset, character in enumerate(text):
            character_ids = self._encode_character(character)
            input_ids.extend(character_ids)
            offsets.extend([(offset, offset + 1)] * len(character_ids))
        result = {"input_ids": input_ids}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result

    def convert_ids_to_tokens(self, token_ids):
        return [
            self.tokens.get(token_id, f"token-{token_id}")
            for token_id in token_ids
        ]

    def decode(self, token_ids, **kwargs):
        if token_ids == [91]:
            return "X"
        return "".join(
            self.tokens.get(token_id, "[UNK]") for token_id in token_ids
        )


class FakeModel(torch.nn.Module):
    def __init__(self, max_positions=8):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(max_position_embeddings=max_positions)
        self.seen_rows = 0

    def forward(self, input_ids, attention_mask):
        self.seen_rows += input_ids.shape[0]
        values = input_ids.float()
        context = (values * attention_mask).sum(dim=1, keepdim=True)
        hidden = torch.stack(
            (
                values,
                context.expand_as(values),
                torch.ones_like(values),
            ),
            dim=-1,
        )
        return SimpleNamespace(last_hidden_state=hidden)


@pytest.fixture
def tokenizer():
    return FakeTokenizer()


def test_parse_and_restore_all_markers_with_offsets():
    pairs = parse_target_characters("<|extra_0|>甲<|extra_1|>乙")
    restored = restore_input_text("前<|extra_0|><|extra_1|>後", pairs)

    assert pairs == [("<|extra_0|>", "甲"), ("<|extra_1|>", "乙")]
    assert restored.text == "前甲乙後"
    assert restored.character_offsets == {"<|extra_0|>": 1, "<|extra_1|>": 2}


def test_parse_and_restore_reject_malformed_markers():
    with pytest.raises(ValueError, match="no following character"):
        parse_target_characters("<|extra_0|>")
    with pytest.raises(ValueError, match="Duplicate"):
        parse_target_characters("<|extra_0|>甲<|extra_0|>乙")
    with pytest.raises(ValueError, match="absent from target_text"):
        restore_input_text("<|extra_1|>", [("<|extra_0|>", "甲")])
    with pytest.raises(ValueError, match="absent from input_text"):
        restore_input_text("前後", [("<|extra_0|>", "甲")])


@pytest.mark.parametrize(
    ("character", "reason"),
    [
        ("?", "unknown_token"),
        ("M", "multiple_tokens"),
        ("S", "special_token"),
        ("N", "round_trip_mismatch"),
        ("甲乙", "not_one_character"),
        ("", "not_one_character"),
    ],
)
def test_character_compatibility_reasons(tokenizer, character, reason):
    result = validate_character(tokenizer, character)
    assert not result.compatible
    assert result.reason == reason


def test_character_compatibility_accepts_round_tripping_single_token(tokenizer):
    result = validate_character(tokenizer, "甲")
    assert result.compatible
    assert result.token_ids == (tokenizer.ids["甲"],)


def test_focal_window_is_centered_and_adjusted_at_boundaries(tokenizer):
    text = "天地玄黃宇宙洪荒"
    left = build_focal_window(tokenizer, text, 0, max_position_embeddings=6)
    middle = build_focal_window(tokenizer, text, 4, max_position_embeddings=6)
    right = build_focal_window(tokenizer, text, 7, max_position_embeddings=6)

    assert (left.content_start, left.content_end, left.focal_token_index) == (
        0,
        4,
        1,
    )
    assert (
        middle.content_start,
        middle.content_end,
        middle.focal_token_index,
    ) == (3, 7, 2)
    assert (
        right.content_start,
        right.content_end,
        right.focal_token_index,
    ) == (4, 8, 4)
    assert all(len(window.input_ids) == 6 for window in (left, middle, right))


def test_encode_focal_hidden_states_uses_requested_token(tokenizer):
    model = FakeModel()
    hidden = encode_focal_hidden_states(
        model,
        [(1, 10, 11, 2), (1, 12, 2)],
        [2, 1],
        pad_token_id=tokenizer.pad_token_id,
        device=torch.device("cpu"),
        batch_size=1,
    )

    assert hidden[:, 0].tolist() == [11.0, 12.0]
    assert hidden[:, 1].tolist() == [24.0, 15.0]


def _write_predictions(path, second_top5):
    rows = [
        {
            "sample_name": "page-1",
            "input_text": "前<|extra_0|>中<|extra_1|>後",
            "target_text": "<|extra_0|>甲<|extra_1|>乙",
            "top5_predictions": {
                "<|extra_0|>": ["甲", "丙", "丁", "戊", "己"],
                **(
                    {"<|extra_1|>": second_top5}
                    if second_top5 is not None
                    else {}
                ),
            },
        }
    ]
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _write_page_predictions(path, page_candidates):
    rows = [
        {
            "sample_name": f"page-{page_index}",
            "input_text": "前<|extra_0|>後",
            "target_text": "<|extra_0|>甲",
            "top5_predictions": (
                {"<|extra_0|>": candidates} if candidates is not None else {}
            ),
        }
        for page_index, candidates in enumerate(page_candidates, start=1)
    ]
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _write_vocab(path):
    characters = "甲乙丙丁戊己庚辛壬癸"
    path.write_text(
        json.dumps(
            {
                "total_unique_characters": len(characters),
                "characters": characters,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def test_shared_cohort_filters_missing_and_incompatible_candidates(
    tmp_path, tokenizer
):
    first = tmp_path / "first_predictions.jsonl"
    second = tmp_path / "second_predictions.jsonl"
    _write_predictions(first, ["甲", "丙", "丁", "戊", "?"])
    _write_predictions(second, None)
    labels, datasets = load_aligned_predictions([first, second])

    eligible, coverage = build_shared_cohort(tokenizer, labels, datasets)

    assert eligible == {0: ["<|extra_0|>"]}
    assert coverage["total_positions"] == 2
    assert coverage["evaluated_positions"] == 1
    assert (
        coverage["exclusion_reason_counts"]["first:candidate:unknown_token"]
        == 1
    )
    assert coverage["exclusion_reason_counts"]["second:missing_top5"] == 1


def test_vocab_loader_rejects_count_and_duplicate_mismatches(tmp_path):
    vocab = tmp_path / "vocab.jsonl"
    vocab.write_text(
        json.dumps({"total_unique_characters": 3, "characters": "甲乙"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="declared count"):
        load_character_vocabulary(vocab)

    vocab.write_text(
        json.dumps({"total_unique_characters": 2, "characters": "甲甲"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_character_vocabulary(vocab)


def test_validator_writes_report_and_filtered_vocab(tmp_path, tokenizer):
    source = tmp_path / "vocab.jsonl"
    report = tmp_path / "report.json"
    filtered = tmp_path / "filtered.jsonl"
    source.write_text(
        json.dumps(
            {"total_unique_characters": 3, "characters": "甲?乙"},
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    result = validate_vocab_file(
        vocab_path=source,
        report_path=report,
        compatible_vocab_path=filtered,
        tokenizer=tokenizer,
    )

    assert result["compatible_characters"] == 2
    assert json.loads(filtered.read_text(encoding="utf-8")) == {
        "characters": "甲乙",
        "total_unique_characters": 2,
    }
    assert json.loads(report.read_text(encoding="utf-8"))["reason_counts"] == {
        "compatible": 2,
        "unknown_token": 1,
    }


def test_end_to_end_semantic_outputs_are_seeded_and_deduplicated(
    tmp_path, tokenizer
):
    first = tmp_path / "first_predictions.jsonl"
    second = tmp_path / "second_predictions.jsonl"
    candidates = ["丙", "丁", "戊", "己", "庚"]
    _write_predictions(first, candidates)
    _write_predictions(second, candidates)
    vocab = tmp_path / "vocab.jsonl"
    vocab_characters = "甲乙丙丁戊己庚辛壬癸"
    vocab.write_text(
        json.dumps(
            {
                "total_unique_characters": len(vocab_characters),
                "characters": vocab_characters,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    summary_path = tmp_path / "summary.json"
    positions_path = tmp_path / "positions.jsonl"
    model = FakeModel()

    summary = evaluate_semantics(
        input_paths=[first, second],
        vocab_path=vocab,
        output_path=summary_path,
        positions_output_path=positions_path,
        batch_size=3,
        random_seeds=[3, 7],
        tokenizer=tokenizer,
        model=model,
        resolved_device=torch.device("cpu"),
    )

    assert summary["coverage"]["evaluated_positions"] == 2
    assert summary["models"]["first"]["evaluated_positions"] == 2
    assert summary["models"]["first"]["correct"]["evaluated_positions"] == 1
    assert summary["models"]["first"]["incorrect"]["evaluated_positions"] == 1
    assert summary["models"]["first"]["correct"][
        "maxsem_at_5"
    ] == pytest.approx(1.0)
    assert summary["random"]["random_maxsem_at_5_std"] >= 0.0
    assert summary["progress"] == {
        "processed_pages": 1,
        "total_pages": 1,
        "processed_positions": 2,
        "total_positions": 2,
        "completed": True,
    }
    assert summary == json.loads(summary_path.read_text(encoding="utf-8"))
    positions = [
        json.loads(line)
        for line in positions_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(positions) == 2
    assert positions[0]["row_index"] == 1
    assert positions[0]["models"]["first"]["top5_correct"] is True
    assert positions[1]["models"]["first"]["top5_correct"] is False
    for label in ("first", "second"):
        correct_position = positions[0]["models"][label]
        incorrect_position = positions[1]["models"][label]
        without_ground_truth = [
            similarity
            for candidate, similarity in zip(
                correct_position["candidates"],
                correct_position["similarities"],
            )
            if candidate != positions[0]["ground_truth"]
        ]
        assert len(without_ground_truth) == 4
        assert correct_position["maxsem_without_ground_truth"] == pytest.approx(
            max(without_ground_truth)
        )
        assert correct_position[
            "meansem_without_ground_truth"
        ] == pytest.approx(sum(without_ground_truth) / 4)
        assert incorrect_position["maxsem_without_ground_truth"] is None
        assert incorrect_position["meansem_without_ground_truth"] is None
        model_summary = summary["models"][label]
        assert model_summary["correct"]["maxsem_at_5"] == pytest.approx(
            correct_position["maxsem_at_5"]
        )
        assert model_summary["correct"]["meansem_at_5"] == pytest.approx(
            correct_position["meansem_at_5"]
        )
        assert model_summary["correct"][
            "maxsem_without_ground_truth"
        ] == pytest.approx(correct_position["maxsem_without_ground_truth"])
        assert model_summary["correct"][
            "meansem_without_ground_truth"
        ] == pytest.approx(correct_position["meansem_without_ground_truth"])
        assert model_summary["incorrect"]["maxsem_at_5"] == pytest.approx(
            incorrect_position["maxsem_at_5"]
        )
        assert model_summary["incorrect"]["meansem_at_5"] == pytest.approx(
            incorrect_position["meansem_at_5"]
        )
        assert (
            model_summary["correct"]["evaluated_positions"]
            + model_summary["incorrect"]["evaluated_positions"]
            == model_summary["evaluated_positions"]
        )
    assert set(positions[0]["random"]) == {"3", "7"}
    assert len(set(positions[0]["random"]["3"]["candidates"])) == 5
    # Each position can encode no more than the ten characters in the vocab,
    # despite duplicated candidates across models and random seeds.
    assert model.seen_rows <= 20


def test_summary_snapshots_advance_after_every_page(
    tmp_path, tokenizer, monkeypatch
):
    first = tmp_path / "first_predictions.jsonl"
    second = tmp_path / "second_predictions.jsonl"
    candidates = ["乙", "丙", "丁", "戊", "己"]
    pages = [candidates, None, candidates]
    _write_page_predictions(first, pages)
    _write_page_predictions(second, pages)
    vocab = tmp_path / "vocab.jsonl"
    _write_vocab(vocab)
    summary_path = tmp_path / "summary.json"
    snapshots = []
    write_summary = semantic_module._write_summary_atomic

    def capture_snapshot(path, summary):
        snapshots.append(json.loads(json.dumps(summary)))
        write_summary(path, summary)

    monkeypatch.setattr(
        semantic_module, "_write_summary_atomic", capture_snapshot
    )
    summary = evaluate_semantics(
        input_paths=[first, second],
        vocab_path=vocab,
        output_path=summary_path,
        positions_output_path=tmp_path / "positions.jsonl",
        random_seeds=[3, 7],
        tokenizer=tokenizer,
        model=FakeModel(),
        resolved_device=torch.device("cpu"),
    )

    assert [item["progress"]["processed_pages"] for item in snapshots] == [
        1,
        2,
        3,
    ]
    assert [item["progress"]["processed_positions"] for item in snapshots] == [
        1,
        1,
        2,
    ]
    assert [item["progress"]["completed"] for item in snapshots] == [
        False,
        False,
        True,
    ]
    assert snapshots[0]["models"]["first"]["evaluated_positions"] == 1
    assert snapshots[-1] == summary
    assert summary == json.loads(summary_path.read_text(encoding="utf-8"))


def test_without_ground_truth_metrics_average_over_correct_positions(
    tmp_path,
    tokenizer,
):
    first = tmp_path / "first_predictions.jsonl"
    _write_page_predictions(
        first,
        [
            ["甲", "乙", "丙", "丁", "戊"],
            ["己", "庚", "甲", "辛", "壬"],
        ],
    )
    vocab = tmp_path / "vocab.jsonl"
    _write_vocab(vocab)
    positions_path = tmp_path / "positions.jsonl"

    summary = evaluate_semantics(
        input_paths=[first],
        vocab_path=vocab,
        output_path=tmp_path / "summary.json",
        positions_output_path=positions_path,
        random_seeds=[3],
        tokenizer=tokenizer,
        model=FakeModel(),
        resolved_device=torch.device("cpu"),
    )

    positions = [
        json.loads(line)
        for line in positions_path.read_text(encoding="utf-8").splitlines()
    ]
    correct = summary["models"]["first"]["correct"]
    assert correct["evaluated_positions"] == 2
    for metric in (
        "maxsem_without_ground_truth",
        "meansem_without_ground_truth",
    ):
        expected = (
            sum(position["models"]["first"][metric] for position in positions)
            / 2
        )
        assert correct[metric] == pytest.approx(expected)


def test_empty_semantic_cohort_uses_null_metrics_and_prints(
    tmp_path,
    tokenizer,
    capsys,
):
    first = tmp_path / "first_predictions.jsonl"
    candidates = ["乙", "丙", "丁", "戊", "己"]
    _write_page_predictions(first, [candidates])
    vocab = tmp_path / "vocab.jsonl"
    _write_vocab(vocab)

    summary = evaluate_semantics(
        input_paths=[first],
        vocab_path=vocab,
        output_path=tmp_path / "summary.json",
        positions_output_path=tmp_path / "positions.jsonl",
        random_seeds=[3],
        tokenizer=tokenizer,
        model=FakeModel(),
        resolved_device=torch.device("cpu"),
    )

    assert summary["models"]["first"]["correct"] == {
        "maxsem_at_5": None,
        "meansem_at_5": None,
        "evaluated_positions": 0,
        "maxsem_without_ground_truth": None,
        "meansem_without_ground_truth": None,
    }
    assert summary["models"]["first"]["incorrect"]["evaluated_positions"] == 1

    semantic_module._print_summary(summary)
    output = capsys.readouterr().out
    assert "first\tcorrect\tnull\tnull\tnull\tnull\t0" in output


def test_completed_page_summary_survives_later_scoring_failure(
    tmp_path,
    tokenizer,
    monkeypatch,
):
    first = tmp_path / "first_predictions.jsonl"
    second = tmp_path / "second_predictions.jsonl"
    candidates = ["乙", "丙", "丁", "戊", "己"]
    _write_page_predictions(first, [candidates, candidates])
    _write_page_predictions(second, [candidates, candidates])
    vocab = tmp_path / "vocab.jsonl"
    _write_vocab(vocab)
    summary_path = tmp_path / "summary.json"
    score_work_chunk = semantic_module._score_work_chunk

    def fail_on_second_page(works, **kwargs):
        if works[0].row_index == 2:
            raise RuntimeError("second page failed")
        return score_work_chunk(works, **kwargs)

    monkeypatch.setattr(
        semantic_module, "_score_work_chunk", fail_on_second_page
    )
    with pytest.raises(RuntimeError, match="second page failed"):
        evaluate_semantics(
            input_paths=[first, second],
            vocab_path=vocab,
            output_path=summary_path,
            positions_output_path=tmp_path / "positions.jsonl",
            random_seeds=[3, 7],
            tokenizer=tokenizer,
            model=FakeModel(),
            resolved_device=torch.device("cpu"),
        )

    snapshot = json.loads(summary_path.read_text(encoding="utf-8"))
    assert snapshot["progress"] == {
        "processed_pages": 1,
        "total_pages": 2,
        "processed_positions": 1,
        "total_positions": 2,
        "completed": False,
    }
    assert snapshot["models"]["first"]["evaluated_positions"] == 1


@pytest.mark.sikubert_integration
@pytest.mark.skip(reason="Requires downloading the SikuBERT checkpoint.")
def test_real_sikubert_smoke():
    from src.evaluation.sikubert import load_sikubert

    tokenizer, model, device = load_sikubert("SIKU-BERT/sikubert", device="cpu")
    encoded = tokenizer("天地玄黃", return_tensors="pt")
    with torch.inference_mode():
        result = model(
            **{key: value.to(device) for key, value in encoded.items()}
        )
    assert result.last_hidden_state.shape[-1] == 768
