import inspect

import pytest

from mdetr_gv2.ops.official_ms_deform_attn import (
    OfficialMultiScaleDeformableAttention,
    require_mmcv_operator,
)


def test_wrapper_uses_mmcv_only():
    source = inspect.getsource(OfficialMultiScaleDeformableAttention)
    assert "MultiScaleDeformableAttention" in source
    assert "grid_sample" not in source
    assert "custom" not in source.casefold()


def test_mmcv_operator_available_or_skipped():
    try:
        operator = require_mmcv_operator()
    except ImportError:
        pytest.skip("Compiled MMCV operator is not installed in this test environment.")
    assert operator.__module__.startswith("mmcv.")
