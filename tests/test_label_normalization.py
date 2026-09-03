import pytest

from mdetr_gv2.data.label_normalization import normalize_label, validate_label


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("small-vehicle", "small vehicle"),
        ("small_vehicle", "small vehicle"),
        (" SmallVehicle ", "small vehicle"),
        ("dry-cargo-ship", "dry cargo ship"),
        ("motor-boat", "motorboat"),
        ("cargo truck", "cargo truck"),
    ],
)
def test_normalization(raw, expected):
    assert normalize_label(raw) == expected


def test_unknown_label_rejected():
    with pytest.raises(ValueError):
        validate_label("new-class", {"ship"})
