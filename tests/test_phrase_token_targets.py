"""Test character-span mapping and caption selection across both datasets. Run additional real-data
and CLIP checks when local resources are available.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
import torch
import yaml

from src.data.captions import find_phrase_spans
from src.data.phrase_token_targets import (
    build_batch_token_targets,
    build_span_targets,
    char_spans_to_token_mask,
    decode_candidate_spans,
    decode_spans,
    match_candidate_spans,
    pool_spans,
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


def _require_real_grounding_dataset(config_name: str):
    """Build directly from the user's local YAML/data; skip on portable machines."""
    from src.data.dataset import GroundingChipDataset
    from src.data.transforms import GroundingTransforms

    required = os.environ.get("MDETR_GV2_REQUIRE_REAL_DATA_TESTS") == "1"
    config_path = Path(__file__).resolve().parents[1] / "configs" / config_name
    if not config_path.is_file():
        message = f"Local config is unavailable: {config_path}"
        if required:
            pytest.fail(message)
        pytest.skip(message)

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = Path(config["data"]["root"]).expanduser().resolve()
    if not root.is_dir():
        message = f"Dataset root is unavailable: {root}"
        if required:
            pytest.fail(message)
        pytest.skip(message)

    split = config["data"]["splits"]["train"]
    csv_path = Path(split["captions"])
    if not csv_path.is_absolute():
        csv_path = root / csv_path
    if not csv_path.is_file():
        message = f"Caption CSV is unavailable: {csv_path}"
        if required:
            pytest.fail(message)
        pytest.skip(message)

    image_size = int(config["data"].get("image_size", 704))
    dataset = GroundingChipDataset(
        root=root,
        split=str(split.get("directory", "train")),
        dataset_type=str(config["data"]["dataset_type"]),
        caption_csv=split["captions"],
        image_size=image_size,
        annotation_dir=split.get("annotation_dir"),
        caption_policy="random",
        strict_caption_phrases=bool(config["data"].get("strict_caption_phrases", True)),
        transforms=GroundingTransforms(image_size=image_size, train=False),
    )
    assert dataset.records
    assert all(len(record.captions) == 5 for record in dataset.records)
    return dataset


@pytest.mark.parametrize("config_name", ["gv2_dota.yaml", "gv2_fair1m.yaml"])
def test_real_data_caption_selection_rebuilds_spans_and_token_slots(config_name, monkeypatch):
    """Real CSV -> five alternatives -> selected clean caption -> spans -> token slots."""
    dataset = _require_real_grounding_dataset(config_name)
    index = 0
    record = dataset.records[index]
    seen = []

    for choice in range(5):
        def draw(high, size, *, generator, selected=choice):
            assert high == 5 and size == (1,)
            return torch.tensor([selected])

        with monkeypatch.context() as patch:
            patch.setattr(torch, "randint", draw)
            dataset.set_epoch(choice)
            _, target = dataset[index]

        caption = target["caption"]
        seen.append(caption)
        assert caption == record.captions[choice]
        assert not re.search(r"(?:^|\s)[1-5][.)](?=\s|$)", caption)

        # GT spans must be rebuilt against this selected caption, not the original joined cell.
        for label, (start, end) in zip(target["class_names"], target["phrase_spans"].tolist()):
            assert 0 <= start < end <= len(caption)
            text = caption[start:end].casefold().replace("-", " ").replace("_", " ")
            canonical = label.casefold()
            assert text == canonical or text == canonical + "s" or (
                canonical == "bus" and text == "buses"
            )

        # Mandatory offline slot regression using tokenizer-style character offsets.
        pieces = list(re.finditer(r"\w+|[^\w\s]", caption))
        offsets = torch.tensor(
            [[0, 0], *[list(match.span()) for match in pieces], [0, 0]],
            dtype=torch.long,
        )
        valid = torch.tensor([False, *([True] * len(pieces)), False])
        actual = build_batch_token_targets([target], offsets[None], valid[None])[0]
        expected = _expected_overlap_mask(target["phrase_spans"], offsets, valid)
        assert torch.equal(actual, expected)
        assert actual.any(dim=1).all()
        assert not actual[:, ~valid].any()

    assert seen == list(record.captions)
    assert len(set(seen)) == 5


def test_target_span_map_matches_real_clip_bpe_when_available(tmp_path):
    required = os.environ.get("MDETR_GV2_REQUIRE_CLIP_TEST") == "1"
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        if required:
            pytest.fail(f"Real CLIP regression required, but transformers is unavailable: {exc}")
        pytest.skip("transformers is unavailable; CSV/selection/slot regression still runs.")
    tokenizer_name = os.environ.get("MDETR_GV2_CLIP_TOKENIZER", "openai/clip-vit-base-patch32")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name, use_fast=True, local_files_only=True,
        )
    except (OSError, ValueError) as exc:
        if required:
            pytest.fail(f"Real CLIP regression required, but tokenizer is not cached: {exc}")
        pytest.skip(f"CLIP tokenizer is not cached locally: {exc}")
    assert tokenizer.is_fast, "Character offsets require the same fast tokenizer as the model."

    repeated = "A dry-cargo-ship is beside another dry cargo ship and two motorboats."
    samples = [(repeated, {"phrase_spans": torch.tensor(
        find_phrase_spans(repeated, "dry cargo ship") + find_phrase_spans(repeated, "motorboat")
    )})]

    # If the local real datasets are available, also validate one real selected
    # caption from each dataset with the actual CLIP fast tokenizer.
    for config_name in ("gv2_dota.yaml", "gv2_fair1m.yaml"):
        try:
            dataset = _require_real_grounding_dataset(config_name)
        except pytest.skip.Exception:
            continue
        _, target = dataset[0]
        samples.append((target["caption"], target))

    for caption, target in samples:
        encoded = tokenizer(
            caption, return_offsets_mapping=True, return_special_tokens_mask=True,
            return_tensors="pt", padding="max_length", truncation=True, max_length=77,
        )
        offsets = encoded["offset_mapping"][0]
        valid = encoded["attention_mask"][0].bool() & ~encoded["special_tokens_mask"][0].bool()
        actual = build_batch_token_targets([target], offsets[None], valid[None])[0]
        expected = _expected_overlap_mask(target["phrase_spans"], offsets, valid)
        assert torch.equal(actual, expected)
        assert actual.any(dim=1).all() and not actual[:, ~valid].any()
        for row, (start, end) in zip(actual, target["phrase_spans"].tolist()):
            assert offsets[row, 0].min().item() <= start
            assert offsets[row, 1].max().item() >= end
        # The entire selected short fixture caption fits, not just its first GT phrase.
        assert offsets[valid, 1].max().item() == len(caption)


def test_span_outside_retained_tokens_is_rejected():
    spans = torch.tensor([[50, 60]])
    offsets = torch.tensor([[0, 0], [0, 4], [5, 9], [0, 0]])
    valid = torch.tensor([False, True, True, False])
    with pytest.raises(ValueError, match="did not map"):
        char_spans_to_token_mask(spans, offsets, valid)


def test_bio_targets_preserve_object_order_and_repeated_phrase_instances():
    caption = "red orbs near a red orb and blue cubes"
    red = find_phrase_spans(caption, "red orb")
    blue = find_phrase_spans(caption, "blue cube")
    targets = [{"phrase_spans": torch.tensor([blue[0], red[0], red[0], red[1]])}]
    offsets = torch.tensor([[[0, 0], *[list(m.span()) for m in re.finditer(r"\w+", caption)],
                              [0, 0]]])
    valid = torch.ones(offsets.shape[:2], dtype=torch.bool)
    valid[:, [0, -1]] = False
    labels, spans = build_span_targets(targets, offsets, valid)
    assert labels.tolist() == [[-100, 1, 2, 0, 0, 1, 2, 0, 1, 2, -100]]
    assert spans[0].tolist() == [[8, 10], [1, 3], [1, 3], [5, 7]]
    logits = _tag_logits(labels.clamp_min(0))
    assert decode_spans(logits, valid)[0].tolist() == [[1, 3], [5, 7], [8, 10]]


def _tag_logits(tags):
    return torch.nn.functional.one_hot(tags, num_classes=3).float() * 8


def test_subword_offsets_map_unicode_phrase_without_neighboring_text():
    offsets = torch.tensor([[0, 0], [0, 2], [0, 2], [2, 4], [5, 8], [8, 12], [0, 0]])
    valid = torch.tensor([False, True, True, True, True, True, False])
    labels, spans = build_span_targets(
        [{"phrase_spans": torch.tensor([[0, 4], [5, 12]])}], offsets[None], valid[None],
    )
    assert spans[0].tolist() == [[1, 4], [4, 6]]
    assert labels.tolist() == [[-100, 1, 2, 2, 1, 2, -100]]


@pytest.mark.parametrize("spans,offsets,valid,message", [
    ([[0, 7]], [[0, 3], [4, 6]], [True, True], "truncated"),
    ([[0, 7]], [[0, 3], [3, 4], [4, 7]], [True, False, True], "contiguous"),
    ([[0, 7], [4, 7]], [[0, 3], [4, 7]], [True, True], "Overlapping"),
    ([[0, 3], [1, 3]], [[0, 3]], [True], "Distinct character spans"),
])
def test_invalid_ground_truth_span_boundaries_fail_before_training(spans, offsets, valid, message):
    with pytest.raises(ValueError, match=message):
        build_span_targets([{"phrase_spans": torch.tensor(spans)}],
                           torch.tensor([offsets]), torch.tensor([valid]))


def test_empty_annotations_keep_valid_tokens_as_background():
    offsets = torch.tensor([[[0, 0], [0, 5], [6, 10], [0, 0]]])
    valid = torch.tensor([[False, True, True, False]])
    labels, spans = build_span_targets(
        [{"phrase_spans": torch.empty(0, 2, dtype=torch.long)}], offsets, valid,
    )
    assert labels.tolist() == [[-100, 0, 0, -100]]
    assert spans[0].shape == (0, 2)
    logits = _tag_logits(labels.clamp_min(0))
    assert decode_spans(logits, valid)[0].numel() == 0
    candidates = decode_candidate_spans(logits, valid, max_candidate_spans=4, min_span_confidence=0.25)
    assert candidates[0].numel() == 0


def test_bio_decoding_restarts_at_orphan_inside_tags_and_padding_gaps():
    tags = torch.tensor([[0, 2, 2, 1, 2, 2, 2, 0]])
    valid = torch.tensor([[False, True, True, True, False, True, True, False]])
    assert decode_spans(_tag_logits(tags), valid)[0].tolist() == [[1, 3], [3, 4], [5, 7]]


def _reference_candidates(probabilities, valid, count, threshold):
    candidates = []
    for start in range(len(valid)):
        score = probabilities[start][1]
        for end in range(start + 1, len(valid) + 1):
            if not valid[end - 1]:
                break
            if end > start + 1:
                score *= probabilities[end - 1][2]
            stop = 1 if end == len(valid) or not valid[end] else sum(probabilities[end][:2])
            if score * stop >= threshold:
                candidates.append((score * stop, start, end))
    selected = []
    for _, start, end in sorted(candidates, key=lambda item: -item[0]):
        if not any(start < right and left < end for left, right in selected):
            selected.append([start, end])
        if len(selected) == count:
            break
    return selected


@pytest.mark.parametrize("maximum,threshold", [(1, 0.2), (4, 0.2), (4, 0.7), (4, 0.99)])
def test_candidate_ranking_matches_joint_boundary_probability(maximum, threshold):
    probabilities = torch.tensor([[
        [0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.05, 0.05, 0.9],
        [0.85, 0.1, 0.05], [0.1, 0.75, 0.15], [0.9, 0.05, 0.05], [0.9, 0.05, 0.05],
    ]])
    valid = torch.tensor([[False, True, True, True, True, True, False]])
    expected = _reference_candidates(probabilities[0].tolist(), valid[0].tolist(), maximum, threshold)
    actual = decode_candidate_spans(probabilities.log(), valid, max_candidate_spans=maximum,
                                    min_span_confidence=threshold)[0]
    assert actual.tolist() == expected
    if maximum == 4 and threshold == 0.2:
        assert actual.tolist() == [[4, 5], [1, 3]]


def test_candidates_recover_confident_alternatives_to_argmax_without_caption_fallback():
    probabilities = torch.tensor([[[0.50, 0.45, 0.05], [0.9, 0.05, 0.05]]])
    valid = torch.ones(1, 2, dtype=torch.bool)
    assert decode_spans(probabilities.log(), valid)[0].numel() == 0
    candidates = decode_candidate_spans(probabilities.log(), valid, max_candidate_spans=2,
                                        min_span_confidence=0.3)
    assert candidates[0].tolist() == [[0, 1]]
    empty = decode_candidate_spans(probabilities.log(), valid, max_candidate_spans=2,
                                   min_span_confidence=0.8)
    assert empty[0].numel() == 0


def test_candidates_cannot_cross_invalid_tokens_and_ignore_invalid_logits():
    logits = _tag_logits(torch.tensor([[1, 2, 2, 1, 2]]))
    valid = torch.tensor([[True, True, False, True, True]])
    logits[:, 2] = torch.nan
    result = decode_candidate_spans(logits, valid, max_candidate_spans=3, min_span_confidence=0.5)
    assert sorted(result[0].tolist()) == [[0, 2], [3, 5]]
    logits[:, 1] = torch.nan
    with pytest.raises(FloatingPointError, match="Non-finite"):
        decode_candidate_spans(logits, valid, max_candidate_spans=3, min_span_confidence=0.5)


def test_candidate_matching_requires_exact_boundaries_and_preserves_repeated_objects():
    candidates = [torch.tensor([[5, 7], [1, 3]])]
    objects = [torch.tensor([[1, 3], [1, 3], [5, 7], [1, 2], [8, 10]])]
    assert match_candidate_spans(candidates, objects)[0].tolist() == [1, 1, 0, -1, -1]
    empty = [torch.empty(0, 2, dtype=torch.long)]
    assert match_candidate_spans(empty, objects)[0].tolist() == [-1] * 5
    assert match_candidate_spans(candidates, empty)[0].numel() == 0


def test_pooling_uses_only_selected_tokens_with_exact_gradient_weights():
    features = torch.arange(36, dtype=torch.float32).reshape(2, 6, 3).requires_grad_()
    spans = [torch.tensor([[1, 3], [4, 5]]), torch.empty(0, 2, dtype=torch.long)]
    pooled, mask = pool_spans(features, spans)
    assert mask.tolist() == [[True, True], [False, False]]
    torch.testing.assert_close(pooled[0, 0], features[0, 1:3].mean(0))
    torch.testing.assert_close(pooled[0, 1], features[0, 4])
    assert torch.count_nonzero(pooled[1]) == 0
    changed = features.detach().clone()
    changed[:, [0, 3, 5]] += 1.e5
    changed[1] -= 1.e5
    torch.testing.assert_close(pool_spans(changed, spans)[0], pooled)
    pooled.sum().backward()
    expected_gradient = torch.zeros_like(features)
    expected_gradient[0, 1:3] = 0.5
    expected_gradient[0, 4] = 1
    torch.testing.assert_close(features.grad, expected_gradient)


@pytest.mark.parametrize("span", [[-1, 2], [3, 3], [2, 7]])
def test_pooling_rejects_out_of_caption_or_empty_spans(span):
    with pytest.raises(ValueError, match="nonempty and within"):
        pool_spans(torch.ones(1, 6, 2), [torch.tensor([span])])

