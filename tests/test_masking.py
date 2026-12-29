from src.utils.masking import build_mask_tokens, count_masked_positions


def test_build_mask_tokens_creates_three_hundred_tokens():
    tokens = build_mask_tokens()

    assert len(tokens) == 300
    assert tokens[0] == "<|extra_0|>"
    assert tokens[-1] == "<|extra_299|>"


def test_count_masked_positions_counts_placeholder_tokens():
    text = "start <|extra_0|> middle <|extra_12|> end"

    assert count_masked_positions(text) == 2
