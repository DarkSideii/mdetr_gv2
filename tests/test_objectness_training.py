"""Test dense objectness gradients and a tiny real trainer loop. Use inline fixtures without an
external diagnostic module.
"""
from types import SimpleNamespace

import torch
from torch import nn

from src.data.collate import NestedTensor
from src.losses.criterion import SetCriterion
from src.losses.matcher import HungarianMatcher
from src.models.heads import EncoderProposalHead


def test_objectness_focal_split_signs_padding_and_upstream_gradients():
    from src.losses.criterion import sigmoid_focal_loss

    torch.manual_seed(7)
    head = EncoderProposalHead(8)
    memory = torch.randn(1, 9, 8, requires_grad=True)
    logits, boxes = head(memory, torch.full((1, 9, 2), 0.5))
    logits.retain_grad()
    outputs = {'pred_objectness': logits, 'pred_boxes': boxes,
               'query_mask': torch.tensor([[True]*8 + [False]])}
    criterion = SetCriterion(HungarianMatcher())
    matches = [(torch.tensor([2, 6]), torch.tensor([0, 1]))]
    pos_mask = torch.zeros_like(outputs["query_mask"])
    pos_mask[0, matches[0][0]] = True
    neg_mask = outputs["query_mask"] & ~pos_mask
    terms = sigmoid_focal_loss(logits, pos_mask.to(logits.dtype), reduction="none")
    positive = terms[pos_mask].sum() / pos_mask.sum()
    negative = terms[neg_mask].sum() / pos_mask.sum()
    total = criterion._objectness_loss(outputs, matches)
    torch.testing.assert_close(positive + negative, total)
    total.backward()
    assert (logits.grad[pos_mask] < 0).all()  # descent raises positive logits
    assert (logits.grad[neg_mask] > 0).all()  # descent lowers negative logits
    assert logits.grad[0, -1] == 0
    assert torch.isfinite(memory.grad).all() and memory.grad.abs().sum() > 0
    assert torch.equal(memory.grad[0, -1], torch.zeros(8))
    assert head.objectness.weight.grad.abs().sum() > 0
    # Objectness alone must not secretly train box-regression parameters.
    assert all(p.grad is None for p in head.box.parameters())


class _TinyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(8, 8)
        self.proposal_head = EncoderProposalHead(8)
        self.token = nn.Linear(8, 6)
        self.decoder = nn.Linear(8, 8)

    def forward(self, samples, captions, *, encoder_only=False):
        assert encoder_only, 'Phase 1 must never execute the decoder.'
        memory = self.encoder(samples.tensors)
        obj, boxes = self.proposal_head(memory, torch.full((*memory.shape[:2], 2), .5))
        logits = self.token(memory)
        valid = torch.tensor([[False, True, True, True, False]])
        logits = torch.cat((logits[..., :5].masked_fill(~valid[:, None, :], -1e9), logits[..., -1:]), -1)
        return {'encoder_outputs': {'pred_objectness': obj, 'pred_boxes': boxes,
                                    'pred_token_logits': logits,
                                    'query_mask': torch.ones(memory.shape[:2], dtype=torch.bool)},
                'text_offsets': torch.tensor([[[0, 0], [0, 1], [2, 6], [7, 11], [0, 0]]]),
                'valid_token_mask': valid, 'encoder_grounding_aux': []}


def test_real_phase_one_trainer_updates_objectness_and_keeps_decoder_frozen(tmp_path, monkeypatch):
    from src.data.holdout import PROTOCOL
    from src.engine import trainer

    torch.manual_seed(19)
    model = _TinyDetector()
    before_head = model.proposal_head.objectness.weight.detach().clone()
    before_encoder = model.encoder.weight.detach().clone()
    before_decoder = model.decoder.weight.detach().clone()
    metadata = {'protocol': PROTOCOL, 'fingerprint': 'inline-cpu-regression'}
    sample = NestedTensor(torch.randn(1, 12, 8), torch.zeros(1, 12, dtype=torch.bool))
    target = {'image_id': torch.tensor(1), 'boxes': torch.tensor([[.45, .55, .2, .15]]),
              'phrase_spans': torch.tensor([[2, 6]])}

    class Loader:
        def __init__(self, role, count):
            self.dataset = SimpleNamespace(role=role, split_metadata=metadata)
            self.count = count
        def __len__(self):
            return self.count
        def __iter__(self):
            for _ in range(self.count):
                yield sample, [target], ['A ship here']

    steps = []
    real_builder = trainer.build_optimizer
    def observed_builder(model, config):
        optimizer = real_builder(model, config)
        head = model.proposal_head.objectness.weight
        assert sum(any(p is head for p in g['params']) for g in optimizer.param_groups) == 1
        assert all(not any(p is q for p in model.decoder.parameters())
                   for g in optimizer.param_groups for q in g['params'])
        optimizer.register_step_post_hook(lambda opt, args, kwargs: steps.append(1))
        return optimizer
    monkeypatch.setattr(trainer, 'build_optimizer', observed_builder)
    config = {'data': {'dataset_type': 'dota', 'image_size': 704},
              'optimizer': {'lr_main': 1e-4, 'lr_heads': 2e-4},
              'scheduler': {'warmup_fraction': 0.0, 'min_lr_ratio': 0.1},
              'training': {'device': 'cpu', 'precision': 'fp32', 'accumulation_steps': 2,
                           'gradient_clip_norm': .1, 'print_every': 100,
                           'metrics': {'seed_topk': [3], 'iou_threshold': .5},
                           'phases': {'encoder_pretrain': {'epochs': 1, 'encoder_lr_scale': 1.0}}}}
    trainer.train(model=model, criterion=SetCriterion(HungarianMatcher()),
                  train_loader=Loader('train', 4), val_loader=Loader('val', 1),
                  config=config, output_dir=tmp_path, phase_name='encoder_pretrain')
    assert len(steps) == 2  # four microbatches / accumulation two
    assert not torch.equal(before_head, model.proposal_head.objectness.weight)
    assert not torch.equal(before_encoder, model.encoder.weight)
    assert torch.equal(before_decoder, model.decoder.weight)
    assert all(p.grad is None and not p.requires_grad for p in model.decoder.parameters())
    assert (tmp_path / 'encoder_pretrain' / 'checkpoint_last.pt').is_file()
