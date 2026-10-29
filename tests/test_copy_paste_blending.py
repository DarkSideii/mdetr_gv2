"""Pixel, geometry and determinism contracts for Copy-Paste composition."""
import numpy as np
import pytest
from PIL import Image

from tools import copy_paste as cp
from tools.synthetic_common import Box


def _sample(side, seed=19):
    rng = np.random.default_rng(seed)
    recipient = rng.integers(30, 190, size=(160, 160, 3), dtype=np.uint8)
    margin = 9
    crop_size = side + 2*margin + 2
    donor = rng.integers(50, 170, size=(crop_size, crop_size, 3), dtype=np.uint8)
    donor[margin:margin+side+1, margin:margin+side+1] = rng.integers(
        150, 255, size=(side+1, side+1, 3), dtype=np.uint8
    )
    box = Box(margin, margin, margin+side, margin+side, "plane", 0)
    return recipient, donor, box, 17, 19


def _paste(recipient, donor, box, x, y, **kwargs):
    return cp.paste_crop(Image.fromarray(recipient), [], Image.fromarray(donor),
                         box, x, y, **kwargs)


@pytest.mark.parametrize("side", [10, 12, 23, 24, 27, 42, 64])
def test_paste_changes_only_annotated_hbb(side):
    recipient, donor, box, x, y = _sample(side)
    result, boxes = _paste(recipient, donor, box, x, y)
    output = np.asarray(result)
    left, top, right, bottom = cp.raster_box(box)
    mask = np.zeros(recipient.shape[:2], dtype=bool)
    mask[y+top:y+bottom, x+left:x+right] = True
    assert np.array_equal(output[~mask], recipient[~mask])
    assert np.any(output[mask] != recipient[mask])
    assert boxes[0].xyxy == (box.x0+x, box.y0+y, box.x1+x, box.y1+y)


@pytest.mark.parametrize("side,expected", [(8, False), (10, False), (23, False),
                                            (24, True), (48, True)])
def test_poisson_used_only_for_large_objects(monkeypatch, side, expected):
    recipient, donor, box, x, y = _sample(side)
    calls = []
    original = cp._poisson_patch

    def inspect(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(cp, "_poisson_patch", inspect)
    _paste(recipient, donor, box, x, y)
    assert bool(calls) is expected


def test_repeated_compositing_is_identical():
    recipient, donor, box, x, y = _sample(48)
    first, _ = _paste(recipient, donor, box, x, y)
    second, _ = _paste(recipient, donor, box, x, y)
    assert np.array_equal(np.asarray(first), np.asarray(second))


def test_existing_box_blocks_paste():
    recipient, donor, box, x, y = _sample(30)
    existing = [Box(x+20, y+20, x+30, y+30, "ship", 0)]
    with pytest.raises(ValueError, match="overlapping"):
        cp.paste_crop(Image.fromarray(recipient), existing,
                      Image.fromarray(donor), box, x, y)


def test_previous_crop_blocks_paste():
    recipient, donor, box, x, y = _sample(30)
    with pytest.raises(ValueError, match="overlapping"):
        _paste(recipient, donor, box, x, y,
               previous_crops=[(x-1, y-1, x+4, y+4)])


def test_tiny_object_retains_buffer():
    recipient, donor, box, x, y = _sample(8)
    output, _ = _paste(recipient, donor, box, x, y)
    result = np.asarray(output)
    left, top, right, bottom = cp.raster_box(box)
    mask = np.zeros(recipient.shape[:2], dtype=bool)
    mask[y+top:y+bottom, x+left:x+right] = True
    assert np.any(result[~mask] != recipient[~mask])


def test_color_correction_is_bounded():
    recipient = np.full((80, 80, 3), 100, dtype=np.uint8)
    donor = np.full((34, 34, 3), (210, 120, 70), dtype=np.uint8)
    box = Box(10, 10, 22, 22, "plane", 0)
    result, _ = _paste(recipient, donor, box, 12, 12)
    np.testing.assert_array_equal(np.asarray(result)[28, 28], [198, 108, 82])


def test_generation_commands_do_not_include_refine():
    parser = cp.parser()
    subparsers = next(action for action in parser._actions
                      if hasattr(action, "choices") and isinstance(action.choices, dict))
    assert set(subparsers.choices) == {"generate", "approve", "sheets"}
