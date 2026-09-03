import torch

from mdetr_gv2.losses.gsiou import aligned_gsiou_loss, pairwise_gsiou


def test_identical_boxes_have_zero_loss():
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    assert torch.allclose(aligned_gsiou_loss(boxes, boxes), torch.zeros(1), atol=1e-6)


def test_pairwise_shape():
    a = torch.tensor([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 8.0, 8.0]])
    b = torch.tensor([[0.0, 0.0, 4.0, 4.0]])
    assert pairwise_gsiou(a, b).shape == (2, 1)
