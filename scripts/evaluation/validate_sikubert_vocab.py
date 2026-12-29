#!/usr/bin/env python3
"""Validate a character vocabulary against the SikuBERT tokenizer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.sikubert import (  # noqa: E402
    load_character_vocabulary,
    validate_vocabulary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vocab",
        default="outputs/fphdr_unique_characters.jsonl",
    )
    parser.add_argument("--model", default="SIKU-BERT/sikubert")
    parser.add_argument("--revision", default=None)
    parser.add_argument(
        "--report",
        default="outputs/fphdr_sikubert_compatibility.json",
    )
    parser.add_argument(
        "--compatible-vocab",
        default="outputs/fphdr_sikubert_compatible_characters.jsonl",
    )
    return parser.parse_args()


def validate_vocab_file(
    *,
    vocab_path: str | Path,
    report_path: str | Path,
    compatible_vocab_path: str | Path,
    model_name: str = "SIKU-BERT/sikubert",
    revision: str | None = None,
    tokenizer: object | None = None,
) -> dict[str, object]:
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    characters, source = load_character_vocabulary(vocab_path)
    compatible, validation = validate_vocabulary(
        tokenizer,
        characters,
        show_progress=True,
    )
    report = {
        "model": model_name,
        "revision": revision,
        "source_vocab": str(vocab_path),
        "declared_total_unique_characters": source["total_unique_characters"],
        **validation,
    }
    report_file = Path(report_path)
    compatible_file = Path(compatible_vocab_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    compatible_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    compatible_file.write_text(
        json.dumps(
            {
                "total_unique_characters": len(compatible),
                "characters": "".join(compatible),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    args = parse_args()
    report = validate_vocab_file(
        vocab_path=args.vocab,
        report_path=args.report,
        compatible_vocab_path=args.compatible_vocab,
        model_name=args.model,
        revision=args.revision,
    )
    print(
        "SikuBERT-compatible characters: "
        f"{report['compatible_characters']}/{report['total_characters']}"
    )
    print(json.dumps(report["reason_counts"], ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
