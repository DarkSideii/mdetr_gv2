from __future__ import annotations

import inspect

import torch

from src.losses.criterion import SetCriterion
from src.losses.matcher import HungarianMatcher
from src.models.grounding import PredictedPhraseFusion


class _UnusedMatcher:
    pass


def test_predicted_phrase_fusion_has_end_to_end_gradient_flow():
    module = PredictedPhraseFusion(32, dropout=0.0)
    visual = torch.randn(2, 5, 32, requires_grad=True)
    text = torch.randn(2, 7, 32, requires_grad=True)
    valid = torch.tensor(
        [
            [False, True, True, True, True, True, False],
            [False, True, True, True, True, False, False],
        ]
    )
    query_mask = torch.tensor(
        [[True, True, True, False, False], [True, True, True, True, False]]
    )

    output = module(visual, text, valid, query_mask=query_mask)
    output.token_weights.retain_grad()

    # A downstream visual loss must flow through:
    # fused feature <- predicted phrase <- soft token weights <- Q/K relevance.
    downstream_direction = torch.randn_like(output.features)
    loss = (output.features[query_mask] * downstream_direction[query_mask]).mean()
    loss.backward()

    assert output.token_weights.grad is not None
    assert output.token_weights.grad[query_mask].abs().sum() > 0
    assert visual.grad is not None and visual.grad.abs().sum() > 0
    assert text.grad is not None and text.grad.abs().sum() > 0
    for parameter in (
        module.visual_query.weight,
        module.text_key.weight,
        module.text_value.weight,
        module.phrase_projection.weight,
    ):
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0
    assert torch.all(output.token_weights[:, :, 0] == 0)
    assert torch.all(output.token_weights[0, :, 6] == 0)


def test_dense_objectness_is_supervised_before_selection_and_not_used_for_matching():
    criterion = SetCriterion(_UnusedMatcher())
    logits = torch.zeros(1, 6, requires_grad=True)
    encoder = {
        "pred_objectness": logits,
        "query_mask": torch.tensor([[True, True, True, True, True, False]]),
    }
    dense_matches = [(torch.tensor([3]), torch.tensor([0]))]

    loss = criterion._objectness_loss(encoder, dense_matches)
    loss.backward()

    # Matched and unmatched valid dense candidates are trained; padding is ignored.
    assert logits.grad is not None
    assert logits.grad[0, :5].abs().min() > 0
    assert logits.grad[0, 5] == 0

    matcher_source = inspect.getsource(HungarianMatcher.forward)
    assert "pred_objectness" not in matcher_source
    assert "token_cost" in matcher_source
    assert "l1_cost" in matcher_source
    assert "gsiou_cost" in matcher_source
