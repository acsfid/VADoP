import json

import pytest

from src.config import load_experiment_config
from src.utils.datasets import (
    IMAGE_PREP_MESSAGE,
    SftRecord,
    load_sft_records,
    preflight_sft_images,
    record_to_messages,
    resolve_image_path,
    resolve_jsonl_path,
)

SHARED_CONFIG = "configs/shared_v2.yaml"


def load_config(config_path: str):
    return load_experiment_config(config_path, SHARED_CONFIG)


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def sample_rows(count=5):
    return [
        {
            "sample_name": f"sample-{index}",
            "input_text": f"input-{index}",
            "target_text": f"target-{index}",
        }
        for index in range(count)
    ]


def test_multimodal_record_includes_image_and_target_text():
    config = load_config("configs/1a.yaml")
    record = SftRecord(
        sample_name="sample",
        input_text="broken <|extra_0|>",
        target_text="<|extra_0|>文",
        image="images/train/sample.jpg",
    )

    item = record_to_messages(config, record)

    system_content = item["messages"][0]["content"]
    user_content = item["messages"][1]["content"]
    assistant_content = item["messages"][2]["content"]
    assert system_content == [{"type": "text", "text": config.data.instruction}]
    assert user_content[0]["type"] == "image"
    assert user_content[0]["image"].endswith(
        "data/nhut-synth-7k/images/train/sample.jpg"
    )
    assert user_content[1]["type"] == "text"
    assert user_content[1]["text"] == "broken <|extra_0|>"
    assert assistant_content == [{"type": "text", "text": "<|extra_0|>文"}]


def test_text_only_record_omits_image_content():
    config = load_config("configs/1b-text.yaml")
    record = SftRecord(
        sample_name="sample",
        input_text="text only",
        target_text="answer",
        image="images/train/sample.png",
    )

    item = record_to_messages(config, record)

    system_content = item["messages"][0]["content"]
    user_content = item["messages"][1]["content"]
    assert system_content == [{"type": "text", "text": config.data.instruction}]
    assert [part["type"] for part in user_content] == ["text"]
    assert user_content[0]["text"] == "text only"
    assert item["messages"][2]["content"] == [{"type": "text", "text": "answer"}]


@pytest.mark.parametrize(
    ("config_path", "expected_train_source"),
    [
        ("configs/1a.yaml", "origin"),
        ("configs/2a.yaml", "origin"),
        ("configs/1b.yaml", "synthetic"),
        ("configs/2b.yaml", "synthetic"),
        ("configs/1c.yaml", "synthetic"),
        ("configs/1d.yaml", "synthetic_aug2"),
        ("configs/3c.yaml", "synthetic_aug4"),
        ("configs/3c-llm.yaml", "synthetic_aug4"),
        ("configs/3d.yaml", "synthetic_aug2"),
    ],
)
def test_experiments_resolve_expected_train_source(config_path, expected_train_source):
    config = load_config(config_path)

    assert config.data.train_source == expected_train_source


def test_resolve_image_path_uses_jsonl_path_relative_to_data_root():
    config = load_config("configs/1b.yaml")
    record = SftRecord(
        sample_name="sample",
        input_text="broken",
        target_text="fixed",
        image="images/train/sample.jpg",
    )

    image_path = resolve_image_path(config, record)

    assert str(image_path).endswith(
        "data/nhut-synth-7k/images/train/sample.jpg"
    )


def test_resolve_image_path_rejects_absolute_jsonl_image_path(tmp_path):
    config = load_config("configs/1a.yaml")
    config.data.root = str(tmp_path)
    record = SftRecord(
        sample_name="absolute",
        input_text="x",
        target_text="y",
        image="/tmp/images/train/sample.jpg",
    )

    with pytest.raises(ValueError, match="relative to data.root"):
        resolve_image_path(config, record)


def test_image_preflight_reports_new_layout_for_missing_images(tmp_path):
    config = load_config("configs/1a.yaml")
    config.data.root = str(tmp_path)
    record = SftRecord(
        sample_name="missing",
        input_text="x",
        target_text="y",
        image="images/train/missing.jpg",
    )

    with pytest.raises(FileNotFoundError) as exc_info:
        preflight_sft_images(config, [record])

    assert str(tmp_path / "images" / "train" / "missing.jpg") in str(
        exc_info.value
    )
    assert IMAGE_PREP_MESSAGE in str(exc_info.value)


def test_resolve_jsonl_path_uses_train_source_for_train_split(tmp_path):
    config = load_config("configs/1b.yaml")
    config.data.root = str(tmp_path)

    assert resolve_jsonl_path(config, "train") == (
        tmp_path / "train" / "synthetic.jsonl"
    )


@pytest.mark.parametrize(
    ("train_source", "expected_filename"),
    [
        ("synthetic_aug4", "synthetic_aug4.jsonl"),
        ("synthetic_aug2", "synthetic_aug2.jsonl"),
    ],
)
def test_resolve_jsonl_path_accepts_augmented_train_sources(
    tmp_path, train_source, expected_filename
):
    config = load_config("configs/1b.yaml")
    config.data.root = str(tmp_path)
    config.data.train_source = train_source

    assert resolve_jsonl_path(config, "train") == (
        tmp_path / "train" / expected_filename
    )


@pytest.mark.parametrize(
    ("split", "expected_path"),
    [
        ("val", "val.jsonl"),
        ("test", "test.jsonl"),
    ],
)
def test_resolve_jsonl_path_uses_root_files_for_eval_splits(
    tmp_path, split, expected_path
):
    config = load_config("configs/1a.yaml")
    config.data.root = str(tmp_path)

    assert resolve_jsonl_path(config, split) == tmp_path / expected_path


def test_load_sft_records_preserves_jsonl_order_by_default(tmp_path):
    config = load_config("configs/1a.yaml")
    config.data.root = str(tmp_path)
    write_jsonl(tmp_path / "train" / "origin.jsonl", sample_rows())

    records = load_sft_records(config, "train")

    assert [record.sample_name for record in records] == [
        "sample-0",
        "sample-1",
        "sample-2",
        "sample-3",
        "sample-4",
    ]


def test_load_sft_records_preserves_mask_damage_grades(tmp_path):
    config = load_config("configs/1a.yaml")
    config.data.root = str(tmp_path)
    grades = [
        {"token": "<|extra_0|>", "char_index": 47, "grade": "light"},
        {"token": "<|extra_1|>", "char_index": 201, "grade": "medium"},
    ]
    write_jsonl(
        tmp_path / "train" / "origin.jsonl",
        [
            {
                "sample_name": "sample",
                "input_text": "<|extra_0|>",
                "target_text": "<|extra_0|>甲",
                "mask_damage_grades": grades,
            }
        ],
    )

    records = load_sft_records(config, "train")

    assert records[0].mask_damage_grades == grades


def test_load_sft_records_shuffles_train_order_deterministically(
    monkeypatch, tmp_path
):
    config = load_config("configs/1a.yaml")
    config.data.root = str(tmp_path)
    config.data.sample_order = "shuffle"
    config.runtime.seed = 3407
    write_jsonl(tmp_path / "train" / "origin.jsonl", sample_rows())
    infos: list[tuple[object, ...]] = []

    def _capture_info(message, *args, **kwargs):
        infos.append((message, *args))

    monkeypatch.setattr("src.utils.datasets.logger.info", _capture_info)

    first = load_sft_records(config, "train")
    second = load_sft_records(config, "train")

    expected_order = ["sample-2", "sample-1", "sample-4", "sample-3", "sample-0"]
    assert [record.sample_name for record in first] == expected_order
    assert [record.sample_name for record in second] == expected_order
    assert expected_order != [
        "sample-0",
        "sample-1",
        "sample-2",
        "sample-3",
        "sample-4",
    ]
    assert infos
    assert "Shuffled SFT samples before training" in str(infos[0][0])
    assert infos[0][1:] == ("shuffle", "train", "origin", 3407, 5)


@pytest.mark.parametrize(
    ("split", "path"),
    [
        ("val", "val.jsonl"),
        ("test", "test.jsonl"),
    ],
)
def test_load_sft_records_does_not_shuffle_eval_splits(tmp_path, split, path):
    config = load_config("configs/1a.yaml")
    config.data.root = str(tmp_path)
    config.data.sample_order = "shuffle"
    write_jsonl(tmp_path / path, sample_rows())

    records = load_sft_records(config, split)

    assert [record.sample_name for record in records] == [
        "sample-0",
        "sample-1",
        "sample-2",
        "sample-3",
        "sample-4",
    ]


def test_load_sft_records_rejects_unknown_sample_order(tmp_path):
    config = load_config("configs/1a.yaml")
    config.data.root = str(tmp_path)
    config.data.sample_order = "reverse"
    write_jsonl(tmp_path / "train" / "origin.jsonl", sample_rows())

    with pytest.raises(ValueError, match="Unsupported data.sample_order"):
        load_sft_records(config, "train")


def test_load_sft_records_warns_when_masked_positions_exceed_budget(
    monkeypatch, tmp_path
):
    config = load_config("configs/1a.yaml")
    train_dir = tmp_path / "train"
    train_dir.mkdir(parents=True)
    split_path = train_dir / "origin.jsonl"
    split_path.write_text(
        '{"sample_name":"sample","input_text":"'
        + " ".join(f"<|extra_{index}|>" for index in range(301))
        + '","target_text":"answer"}\n',
        encoding="utf-8",
    )
    config.data.root = str(tmp_path)

    warnings: list[tuple[object, ...]] = []

    def _capture_warning(message, *args, **kwargs):
        warnings.append((message, *args))

    monkeypatch.setattr("src.utils.datasets.logger.warning", _capture_warning)

    records = load_sft_records(config, "train")

    assert len(records) == 1
    assert warnings
    assert "exceeds the 300-token masking budget" in str(warnings[0][0])
