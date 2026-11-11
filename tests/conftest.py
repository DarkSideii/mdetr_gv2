import pytest
import torch
from torch.nn import functional as F

from src.ops import rope_ms_deform_attn


def deformable_value_reference(value, spatial_shapes, locations, weights):
    """Independent bilinear aggregation, one batch and head at a time."""
    batches, _, heads, channels = value.shape
    outputs = []
    for batch in range(batches):
        head_outputs = []
        for head in range(heads):
            result = value.new_zeros(locations.shape[1], channels)
            start = 0
            for level, (height, width) in enumerate(spatial_shapes.tolist()):
                stop = start + height * width
                image = value[batch, start:stop, head].T.reshape(1, channels, height, width)
                grid = locations[batch, :, head, level].unsqueeze(0) * 2 - 1
                sampled = F.grid_sample(image, grid, align_corners=False)[0].permute(1, 2, 0)
                result = result + (sampled * weights[batch, :, head, level, :, None]).sum(1)
                start = stop
            head_outputs.append(result)
        outputs.append(torch.cat(head_outputs, dim=-1))
    return torch.stack(outputs)


@pytest.fixture
def cpu_deformable(monkeypatch):
    """Replace only MMCV aggregation; retain the model's sampling and RoPE."""
    monkeypatch.setattr(
        rope_ms_deform_attn, "require_mmcv_primitives",
        lambda: (None, deformable_value_reference),
    )
    return deformable_value_reference
