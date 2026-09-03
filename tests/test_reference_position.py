import torch

from mdetr_gv2.models.position.reference_position import ReferencePositionAdapter


def test_reference_rope_shape_and_gradient():
    module = ReferencePositionAdapter(256, mode="reference_rope")
    content = torch.randn(2, 9, 256, requires_grad=True)
    refs = torch.rand(2, 9, 4)
    output = module(content, refs)
    assert output.shape == content.shape
    output.sum().backward()
    assert content.grad is not None


def test_sine_fallback_shape():
    module = ReferencePositionAdapter(256, mode="sine_2d")
    content = torch.randn(1, 4, 256)
    refs = torch.rand(1, 4, 2)
    assert module(content, refs).shape == content.shape
