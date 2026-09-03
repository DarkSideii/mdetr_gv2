from __future__ import annotations

import os

import pytest
import torch

from src.data.captions import find_phrase_spans
from src.data.phrase_token_targets import (
    build_batch_token_targets,
    char_spans_to_token_mask,
)


def _expected_overlap_mask(
    spans: torch.Tensor,
    offsets: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    starts = offsets[:, 0].unsqueeze(0)
    ends = offsets[:, 1].unsqueeze(0)
    return (
        (ends > spans[:, 0].unsqueeze(1))
        & (starts < spans[:, 1].unsqueeze(1))
        & (ends > starts)
        & valid.unsqueeze(0)
    )


def test_phrase_spans_handle_hyphens_plurals_and_repeated_phrases():
    caption = "A dry-cargo-ship is beside another dry cargo ship and two motorboats."
    ship_spans = find_phrase_spans(caption, "dry cargo ship")
    boat_spans = find_phrase_spans(caption, "motorboat")

    assert [caption[start:end].casefold() for start, end in ship_spans] == [
        "dry-cargo-ship",
        "dry cargo ship",
    ]
    assert [caption[start:end].casefold() for start, end in boat_spans] == [
        "motorboats"
    ]


def test_target_span_map_matches_tokenizer_offsets_end_to_end():
    caption = "A dry cargo ship is beside a motorboat."
    spans = torch.tensor(
        find_phrase_spans(caption, "dry cargo ship")
        + find_phrase_spans(caption, "motorboat"),
        dtype=torch.long,
    )

    # Tokenizer-style metadata, including start/end special tokens.
    offsets = torch.tensor(
        [
            [0, 0],
            [0, 1],
            [2, 5],
            [6, 11],
            [12, 16],
            [17, 19],
            [20, 26],
            [27, 28],
            [28, 37],
            [37, 38],
            [0, 0],
        ],
        dtype=torch.long,
    )
    valid = torch.tensor(
        [False, True, True, True, True, True, True, True, True, True, False]
    )

    targets = [{"phrase_spans": spans}]
    actual = build_batch_token_targets(
        targets,
        offsets.unsqueeze(0),
        valid.unsqueeze(0),
    )[0]
    expected = _expected_overlap_mask(spans, offsets, valid)

    assert torch.equal(actual, expected)
    assert not actual[:, ~valid].any()
    assert actual.all(dim=1).logical_not().all()  # each phrase uses only part of the caption
    assert actual.any(dim=1).all()


def test_target_span_map_matches_real_clip_bpe_when_available():
    transformers = pytest.importorskip("transformers")
    tokenizer_name = os.environ.get(
        "MDETR_GV2_CLIP_TOKENIZER",
        "openai/clip-vit-base-patch32",
    )
    try:
        tokenizer = transformers.CLIPTokenizerFast.from_pretrained(
            tokenizer_name,
            local_files_only=True,
        )
    except (OSError, ValueError) as exc:
        pytest.skip(f"CLIP tokenizer is not cached locally: {exc}")

    caption = "A dry-cargo-ship is beside another dry cargo ship and two motorboats."
    spans = torch.tensor(
        find_phrase_spans(caption, "dry cargo ship")
        + find_phrase_spans(caption, "motorboat"),
        dtype=torch.long,
    )
    encoded = tokenizer(
        caption,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
        return_tensors="pt",
        truncation=True,
        max_length=77,
    )
    offsets = encoded["offset_mapping"][0]
    valid = encoded["attention_mask"][0].bool() & ~encoded["special_tokens_mask"][0].bool()

    actual = build_batch_token_targets(
        [{"phrase_spans": spans}],
        offsets.unsqueeze(0),
        valid.unsqueeze(0),
    )[0]
    expected = _expected_overlap_mask(spans, offsets, valid)

    assert torch.equal(actual, expected)
    assert actual.any(dim=1).all()
    assert not actual[:, ~valid].any()


def test_span_outside_retained_tokens_is_rejected():
    spans = torch.tensor([[50, 60]])
    offsets = torch.tensor([[0, 0], [0, 4], [5, 9], [0, 0]])
    valid = torch.tensor([False, True, True, False])
    with pytest.raises(ValueError, match="did not map"):
        char_spans_to_token_mask(spans, offsets, valid)
