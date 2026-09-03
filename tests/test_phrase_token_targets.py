import torch

from mdetr_gv2.data.captions import find_object_phrase_spans
from mdetr_gv2.data.phrase_token_targets import char_spans_to_token_mask


def test_hyphenated_plural_phrase_is_found():
    caption = "Dry-cargo-ships and small-vehicles are visible near the port."
    spans = find_object_phrase_spans(caption, ["dry cargo ship", "small vehicle"])
    assert caption[slice(*spans[0])].casefold() == "dry-cargo-ships"
    assert caption[slice(*spans[1])].casefold() == "small-vehicles"


def test_character_span_maps_to_bpe_offsets():
    spans = torch.tensor([[2, 8]])
    offsets = torch.tensor([[0, 0], [0, 4], [4, 8], [0, 0]])
    valid = torch.tensor([False, True, True, False])
    mask = char_spans_to_token_mask(spans, offsets, valid)
    assert mask.tolist() == [[False, True, True, False]]
