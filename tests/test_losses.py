# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Numerical and gradient contracts for span, region, and decoder supervision."""
import math
from itertools import permutations

import pytest
import torch
import torch.nn.functional as F

from src.data.phrase_token_targets import build_span_targets
from src.losses.criterion import SetCriterion
from src.losses.giou import aligned_giou_loss, pairwise_giou
from src.losses.matcher import HungarianMatcher


def _decoder_case():
    targets = [{
        "caption": "red orb beside blue cube.",
        "class_names": ["red orb", "blue cube"],
        "phrase_spans": torch.tensor([[0, 7], [15, 24]]),
        "boxes": torch.tensor([[0.25, 0.5, 0.25, 0.5], [0.75, 0.5, 0.25, 0.5]]),
    }]
    outputs = {
        "span_logits": torch.zeros(1, 8, 3, requires_grad=True),
        "text_offsets": torch.tensor([[
            [0, 0], [0, 3], [4, 7], [8, 14], [15, 19], [20, 24], [24, 25], [0, 0],
        ]]),
        "valid_token_mask": torch.tensor([[False, True, True, True, True, True, True, False]]),
        "candidate_spans": [torch.tensor([[1, 3], [4, 6]])],
        "pred_boxes": torch.tensor([[
            [0.25, 0.5, 0.25, 0.5], [0.75, 0.5, 0.25, 0.5], [0.5, 0.8, 0.1, 0.1],
        ]], requires_grad=True),
        "pred_phrase_logits": torch.tensor([[[4., -4.], [-4., 4.], [-4., -4.]]],
                                           requires_grad=True),
        "query_mask": torch.ones(1, 3, dtype=torch.bool),
        "phrase_mask": torch.ones(1, 2, dtype=torch.bool),
    }
    return outputs, targets


def _scalar_focal(logit, positive, alpha=0.25, gamma=2.0):
    probability = 1 / (1 + math.exp(-logit))
    if positive:
        return -alpha * (1 - probability) ** gamma * math.log(probability)
    return -(1 - alpha) * probability ** gamma * math.log1p(-probability)


def _scalar_giou(first, second):
    area_a = (first[2] - first[0]) * (first[3] - first[1])
    area_b = (second[2] - second[0]) * (second[3] - second[1])
    intersection = max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0, min(first[3], second[3]) - max(first[1], second[1]),
    )
    union = area_a + area_b - intersection
    enclosing = (max(first[2], second[2]) - min(first[0], second[0])) * (
        max(first[3], second[3]) - min(first[1], second[1])
    )
    return intersection / union - (enclosing - union) / enclosing


def _xyxy(box, image_size):
    x, y, width, height = box
    return [image_size * value for value in (
        x - width / 2, y - height / 2, x + width / 2, y + height / 2,
    )]


def test_giou_matches_independent_scalar_reference():
    first = [[0., 0., 10., 10.], [4., 8., 28., 24.]]
    second = [[0., 0., 10., 10.], [3., 2., 9., 7.], [40., 40., 56., 56.]]
    expected = torch.tensor([
        [_scalar_giou(a, b) for b in second] for a in first
    ])
    actual = pairwise_giou(torch.tensor(first), torch.tensor(second))
    torch.testing.assert_close(actual, expected)
    assert actual[0, 0] == 1
    assert actual[0, 1] > 0 > actual[0, 2]


def test_overlap_and_aligned_gradients_are_invariant_to_coordinate_scale():
    first = torch.tensor([[0.1, 0.1, 0.4, 0.5], [0.5, 0.4, 0.8, 0.7]],
                         dtype=torch.float64, requires_grad=True)
    second = torch.tensor([[0.2, 0.2, 0.5, 0.6], [0.1, 0.1, 0.3, 0.2]], dtype=torch.float64)
    reference_loss = aligned_giou_loss(first, second)
    reference_grad, = torch.autograd.grad(reference_loss.sum(), first)
    for scale in (64., 704.):
        scaled_loss = aligned_giou_loss(first * scale, second * scale)
        scaled_grad, = torch.autograd.grad(scaled_loss.sum(), first)
        torch.testing.assert_close(scaled_loss, reference_loss)
        torch.testing.assert_close(scaled_grad, reference_grad)


def test_perfect_boxes_have_zero_geometry_loss_and_exact_focal_loss():
    outputs, targets = _decoder_case()
    criterion = SetCriterion(HungarianMatcher(image_size=64), image_size=64)
    losses = criterion(outputs, targets, loss_scales={"encoder": 0})
    expected = sum(_scalar_focal(logit, index in (0, 3))
                   for index, logit in enumerate([4., -4., -4., 4., -4., -4.])) / 2
    assert losses["decoder_l1"].item() == 0
    assert losses["decoder_giou"].item() == pytest.approx(0, abs=1e-6)
    assert losses["decoder_phrase"].item() == pytest.approx(expected, rel=1e-5)
    assert losses["loss_total"].item() == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("image_size", [64, 704])
def test_box_losses_push_centers_toward_targets_at_each_image_scale(image_size):
    outputs, targets = _decoder_case()
    shifted = outputs["pred_boxes"].detach().clone()
    shifted[:, :2, 0] += 0.05
    outputs["pred_boxes"] = shifted.requires_grad_()
    criterion = SetCriterion(HungarianMatcher(image_size=image_size), image_size=image_size)
    losses = criterion(outputs, targets, loss_scales={"encoder": 0})
    expected = sum(1 - _scalar_giou(_xyxy(prediction, image_size), _xyxy(target, image_size))
                   for prediction, target in zip(shifted[0, :2].tolist(), targets[0]["boxes"].tolist())) / 2
    assert losses["decoder_l1"].item() == pytest.approx(0.05)
    assert losses["decoder_giou"].item() == pytest.approx(expected, abs=1e-6)
    losses["loss_total"].backward()
    assert torch.isfinite(shifted.grad).all()
    assert (shifted.grad[0, :2, 0] > 0).all()
    assert torch.count_nonzero(shifted.grad[0, 2]) == 0


@pytest.mark.parametrize("weights", [(1., 0., 0.), (0., 5., 2.), (1., 5., 2.)])
def test_hungarian_matches_exhaustive_assignment_and_ignores_disabled_queries(weights):
    boxes = torch.tensor([[
        [0.25, 0.5, 0.2, 0.3], [0.72, 0.5, 0.2, 0.3],
        [0.3, 0.6, 0.3, 0.2], [0.75, 0.5, 0.2, 0.3],
    ]])
    logits = torch.tensor([[[4., -3.], [-2., 5.], [-1., 1.], [20., 20.]]])
    target_boxes = [[0.25, 0.5, 0.2, 0.3], [0.75, 0.5, 0.2, 0.3]]
    phrase_ids = [1, 0]
    outputs = {"pred_boxes": boxes, "pred_phrase_logits": logits,
               "query_mask": torch.tensor([[True, True, True, False]]),
               "phrase_mask": torch.ones(1, 2, dtype=torch.bool)}
    costs = []
    for box, scores in zip(boxes[0, :3].tolist(), logits[0, :3].tolist()):
        row = []
        for target, phrase_id in zip(target_boxes, phrase_ids):
            focal = _scalar_focal(scores[phrase_id], True) - _scalar_focal(scores[phrase_id], False)
            l1 = sum(abs(a - b) for a, b in zip(box, target))
            giou = -_scalar_giou(_xyxy(box, 64), _xyxy(target, 64))
            row.append(sum(weight * cost for weight, cost in zip(weights, (focal, l1, giou))))
        costs.append(row)
    expected = min(permutations(range(3), 2), key=lambda pair: costs[pair[0]][0] + costs[pair[1]][1])
    matcher = HungarianMatcher(image_size=64, phrase_cost=weights[0],
                               l1_cost=weights[1], giou_cost=weights[2])
    source, destination = matcher(outputs, [{"boxes": torch.tensor(target_boxes)}],
                                  phrase_targets=[torch.tensor(phrase_ids)])[0]
    assert dict(zip(destination.tolist(), source.tolist())) == dict(enumerate(expected))


@pytest.mark.parametrize("gamma", [0., 2.])
def test_focal_supervises_unmatched_queries_but_not_masked_queries_or_phrases(gamma):
    logits = torch.zeros(1, 4, 3, requires_grad=True)
    outputs = {"pred_phrase_logits": logits,
               "query_mask": torch.tensor([[True, True, True, False]]),
               "phrase_mask": torch.tensor([[True, True, False]])}
    criterion = SetCriterion(HungarianMatcher(), focal_gamma=gamma)
    loss = criterion._phrase_loss(outputs, [(torch.tensor([0, 1]), torch.tensor([0, 1]))],
                                  [torch.tensor([0, 1])])
    expected = (2 * _scalar_focal(0, True, gamma=gamma)
                + 4 * _scalar_focal(0, False, gamma=gamma)) / 2
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert logits.grad[0, 0, 0] < 0 and logits.grad[0, 1, 1] < 0
    assert (logits.grad[0, 2, :2] > 0).all()
    assert torch.count_nonzero(logits.grad[..., 2]) == 0
    assert torch.count_nonzero(logits.grad[:, 3]) == 0


def test_correct_phrase_logits_reduce_loss_without_changing_geometry():
    outputs, targets = _decoder_case()
    criterion = SetCriterion(HungarianMatcher(phrase_cost=0))
    correct = criterion(outputs, targets, loss_scales={"encoder": 0})
    outputs["pred_phrase_logits"] = -outputs["pred_phrase_logits"]
    incorrect = criterion(outputs, targets, loss_scales={"encoder": 0})
    assert correct["decoder_phrase"] < incorrect["decoder_phrase"]
    torch.testing.assert_close(correct["decoder_l1"], incorrect["decoder_l1"])
    torch.testing.assert_close(correct["decoder_giou"], incorrect["decoder_giou"])


def test_missing_candidate_retains_box_loss_without_false_background_supervision():
    outputs, targets = _decoder_case()
    outputs["candidate_spans"] = [torch.tensor([[1, 3]])]
    outputs["phrase_mask"] = torch.ones(1, 1, dtype=torch.bool)
    logits = torch.zeros(1, 3, 1, requires_grad=True)
    outputs["pred_phrase_logits"] = logits
    boxes = outputs["pred_boxes"].detach().clone()
    boxes[0, 1, 0] += 0.04
    outputs["pred_boxes"] = boxes.requires_grad_()
    criterion = SetCriterion(HungarianMatcher(image_size=64), image_size=64)
    losses = criterion(outputs, targets, loss_scales={"encoder": 0}, return_matches=True)
    assert losses["_phrase_targets"][0].tolist() == [0, -1]
    assert losses["_matches"]["decoder"][0][0].tolist() == [0, 1]
    assert losses["decoder_l1"].item() == pytest.approx(0.02)
    expected = _scalar_focal(0, True) + _scalar_focal(0, False)
    assert losses["decoder_phrase"].item() == pytest.approx(expected)
    losses["loss_total"].backward()
    assert boxes.grad[0, 1, 0] > 0
    assert logits.grad[0, 0, 0] < 0 < logits.grad[0, 2, 0]
    assert logits.grad[0, 1, 0] == 0


def test_empty_ground_truth_has_only_negative_phrase_supervision():
    outputs, targets = _decoder_case()
    targets[0].update(boxes=torch.empty(0, 4), phrase_spans=torch.empty(0, 2, dtype=torch.long))
    criterion = SetCriterion(HungarianMatcher())
    losses = criterion(outputs, targets, loss_scales={"encoder": 0})
    expected = sum(_scalar_focal(value, False) for value in outputs["pred_phrase_logits"].flatten().tolist())
    assert losses["decoder_l1"].item() == losses["decoder_giou"].item() == 0
    assert losses["loss_total"].item() == pytest.approx(expected)
    losses["loss_total"].backward()
    assert (outputs["pred_phrase_logits"].grad > 0).all()
    assert torch.count_nonzero(outputs["pred_boxes"].grad) == 0


@pytest.mark.parametrize("auxiliary_scale", [0., 0.5, 1.])
def test_auxiliary_and_phase_weights_apply_to_each_decoder_layer(auxiliary_scale):
    outputs, targets = _decoder_case()
    auxiliary, _ = _decoder_case()
    auxiliary["pred_boxes"] = (auxiliary["pred_boxes"].detach()[:, [1, 0, 2]] + 0.02).requires_grad_()
    auxiliary["pred_phrase_logits"] = torch.zeros(1, 3, 2, requires_grad=True)
    outputs["aux_outputs"] = [auxiliary]
    criterion = SetCriterion(HungarianMatcher(), decoder_phrase_weight=2.5,
                             decoder_l1_weight=3, decoder_giou_weight=7,
                             decoder_auxiliary_weight=0.4)
    losses = criterion(outputs, targets, loss_scales={
        "encoder": 0, "decoder": 0.7, "auxiliary": auxiliary_scale,
    })
    expected_giou = sum(
        1 - _scalar_giou(_xyxy(box, 704), _xyxy(target, 704))
        for box, target in zip(auxiliary["pred_boxes"][0, :2].tolist(),
                               targets[0]["boxes"][[1, 0]].tolist())
    ) / 2
    assert losses["aux_0_l1"].item() == pytest.approx(0.08)
    assert losses["aux_0_giou"].item() == pytest.approx(expected_giou, abs=1e-6)
    assert losses["aux_0_phrase"].item() == pytest.approx(
        _scalar_focal(0, True) + 2 * _scalar_focal(0, False),
    )

    def weighted(prefix):
        return (2.5 * losses[prefix + "phrase"] + 3 * losses[prefix + "l1"]
                + 7 * losses[prefix + "giou"])
    expected = 0.7 * (weighted("decoder_") + auxiliary_scale * 0.4 * weighted("aux_0_"))
    torch.testing.assert_close(losses["loss_total"], expected)
    losses["loss_total"].backward()
    gradient = auxiliary["pred_phrase_logits"].grad
    assert torch.isfinite(gradient).all()
    assert bool(gradient.abs().sum() > 0) == (auxiliary_scale > 0)


def test_bio_loss_excludes_special_tokens_and_background_remains_supervised():
    outputs, targets = _decoder_case()
    labels, _ = build_span_targets(targets, outputs["text_offsets"], outputs["valid_token_mask"])
    assert labels.tolist() == [[-100, 1, 2, 0, 1, 2, 0, -100]]
    logits = torch.zeros(1, 8, 3)
    logits[:, [0, 7]] = torch.tensor([1.e4, -1.e4, 0.])
    logits.requires_grad_()
    loss = SetCriterion._span_loss(logits, labels)
    assert loss.item() == pytest.approx(math.log(3))
    loss.backward()
    assert torch.count_nonzero(logits.grad[:, [0, 7]]) == 0
    assert logits.grad[0, 3, 0] < 0
    assert logits.grad[0, 1, 1] < 0 and logits.grad[0, 2, 2] < 0
    ignored = SetCriterion._span_loss(logits, torch.full_like(labels, -100))
    assert ignored.item() == 0 and ignored.requires_grad


def _region_case(padded=False):
    outputs, targets = _decoder_case()
    text = torch.tensor([[[0., 0.], [1., 0.], [1., 0.], [0., 0.],
                          [0., 1.], [0., 1.], [0., 0.], [0., 0.]]], requires_grad=True)
    feature = torch.zeros(1, 2, 4, 8)
    feature[:, 0, :, :4] = 1
    feature[:, 1, :, 4:] = 1
    ratio = 1.
    if padded:
        feature = F.pad(feature, (0, 8, 0, 4), value=100.)
        ratio = 0.5
    outputs.update(text_features=text, region_text_scale=torch.tensor(3., requires_grad=True),
                   pan_outputs={"features": [feature.requires_grad_()],
                                "valid_ratios": torch.full((1, 1, 2), ratio)})
    _, spans = build_span_targets(targets, outputs["text_offsets"], outputs["valid_token_mask"])
    return outputs, targets, spans


@pytest.mark.parametrize("padded", [False, True])
def test_pan_region_loss_uses_gt_regions_and_valid_image_extent(padded):
    outputs, targets, spans = _region_case(padded)
    loss, metric = SetCriterion._region_text_loss(outputs, targets, spans)
    expected = (math.log1p(math.exp(-3)) + math.log(2)) / 2
    assert loss.item() == pytest.approx(expected)
    assert int(metric["correct"]) == metric["count"] == 2
    loss.backward()
    feature = outputs["pan_outputs"]["features"][0]
    assert torch.isfinite(feature.grad).all() and feature.grad.abs().sum() > 0
    assert outputs["text_features"].grad.abs().sum() > 0
    assert outputs["region_text_scale"].grad < 0
    if padded:
        assert torch.count_nonzero(feature.grad[..., 4:, :]) == 0
        assert torch.count_nonzero(feature.grad[..., 8:]) == 0
    outputs["pan_outputs"]["features"] = [feature.flip(1)]
    misplaced, metric = SetCriterion._region_text_loss(outputs, targets, spans)
    assert misplaced.item() == pytest.approx((math.log(2) + math.log1p(math.exp(3))) / 2)
    assert misplaced > loss and int(metric["correct"]) == 0


def test_pan_region_loss_treats_repeated_aliases_as_positives():
    features = torch.ones(2, 2, 4, 4, requires_grad=True)
    text = torch.ones(2, 2, 2, requires_grad=True)
    targets = [{"boxes": torch.tensor([[0.5, 0.5, 0.5, 0.5]]), "class_names": [name]}
               for name in ("red-orb", "RED_ORB")]
    outputs = {"pan_outputs": {"features": [features], "valid_ratios": torch.ones(2, 1, 2)},
               "text_features": text, "region_text_scale": torch.tensor(3., requires_grad=True)}
    loss, metric = SetCriterion._region_text_loss(outputs, targets, [torch.tensor([[0, 2]])] * 2)
    assert loss.item() == pytest.approx(math.log1p(math.exp(-3)), rel=1e-5)
    assert int(metric["correct"]) == metric["count"] == 2


def test_phase_one_combines_positive_span_and_pan_losses_without_decoder():
    outputs, targets, _ = _region_case()
    for key in ("pred_boxes", "pred_phrase_logits", "phrase_mask", "query_mask"):
        outputs.pop(key)
    criterion = SetCriterion(HungarianMatcher(), encoder_span_weight=2,
                             pan_region_text_weight=0.3)
    losses = criterion(outputs, targets, loss_scales={"encoder": 0.5, "decoder": 0})
    expected = 0.5 * (2 * math.log(3) + 0.3 * (math.log1p(math.exp(-3)) + math.log(2)) / 2)
    assert losses["loss_total"].item() == pytest.approx(expected)
    assert losses["loss_encoder_total"] > 0 and losses["loss_decoder_total"] == 0
    losses["loss_total"].backward()
    assert outputs["span_logits"].grad.abs().sum() > 0
    assert outputs["pan_outputs"]["features"][0].grad.abs().sum() > 0


def test_empty_pan_regions_produce_differentiable_zero():
    outputs, targets, _ = _region_case()
    targets[0].update(boxes=torch.empty(0, 4), class_names=[])
    loss, metric = SetCriterion._region_text_loss(outputs, targets, [torch.empty(0, 2, dtype=torch.long)])
    assert loss.item() == 0 and metric == {"correct": 0, "count": 0}
    loss.backward()
    for tensor in (outputs["text_features"], outputs["pan_outputs"]["features"][0],
                   outputs["region_text_scale"]):
        assert tensor.grad is not None and torch.count_nonzero(tensor.grad) == 0
