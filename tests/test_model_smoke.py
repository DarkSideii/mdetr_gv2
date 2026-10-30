"""Phase, optimizer, scheduler and resume regressions without pretrained weights."""
from copy import deepcopy

import pytest
import torch
from torch import nn

from conftest import make_model


def optimizer():
    return torch.optim.AdamW([
        dict(params=[nn.Parameter(torch.ones(1))], lr=1e-4, base_lr=1e-4, side='encoder'),
        dict(params=[nn.Parameter(torch.ones(1))], lr=2e-4, base_lr=2e-4, side='decoder'),
    ], weight_decay=0.)


@pytest.mark.parametrize('epochs,tail', [(200, 20), (100, 10), (10, 1)])
@pytest.mark.parametrize('updates', [1, 3, 91])
def test_step_recipe_drops_only_for_final_ten_percent(modules, epochs, tail, updates):
    opt = optimizer()
    scheduler = modules.optim.build_scheduler(
        opt, total_steps=epochs * updates, warmup_steps=0, scheduler_type='step',
        steps_per_epoch=updates, step_drop_last_epochs=tail, step_gamma=.1)
    scheduler.set_phase_scales(encoder=.25, decoder=1.)
    for step in range((epochs + 2) * updates):
        scale = 1. if step < (epochs - tail) * updates else .1
        assert opt.param_groups[0]['lr'] == pytest.approx(1e-4 * .25 * scale)
        assert opt.param_groups[1]['lr'] == pytest.approx(2e-4 * scale)
        opt.step()
        scheduler.step()


@pytest.mark.parametrize('kind', ['cosine', 'step'])
@pytest.mark.parametrize('pause', [1, 179, 180, 199])
def test_scheduler_resume_keeps_saved_curve(modules, kind, pause):
    opt = optimizer()
    schedule = modules.optim.build_scheduler(
        opt, total_steps=200, warmup_steps=10, scheduler_type=kind,
        steps_per_epoch=2, step_drop_last_epochs=10)
    for _ in range(pause):
        opt.step()
        schedule.step()
    restored_opt = optimizer()
    restored = modules.optim.build_scheduler(
        restored_opt, total_steps=240, warmup_steps=12, scheduler_type=kind,
        steps_per_epoch=2, step_drop_last_epochs=5, step_gamma=.2)
    restored_opt.load_state_dict(deepcopy(opt.state_dict()))
    restored.load_state_dict(deepcopy(schedule.state_dict()))
    for _ in range(pause, 220):
        assert [g['lr'] for g in opt.param_groups] == [g['lr'] for g in restored_opt.param_groups]
        opt.step()
        schedule.step()
        restored_opt.step()
        restored.step()
    assert schedule.state_dict() == restored.state_dict()


def test_scheduler_rejects_changed_type_and_update_count(modules):
    build = modules.optim.build_scheduler
    cosine = build(optimizer(), total_steps=200, warmup_steps=0)
    step = build(optimizer(), total_steps=200, warmup_steps=0,
                 scheduler_type='step', steps_per_epoch=2)
    with pytest.raises(ValueError, match='non-cosine'):
        cosine.load_state_dict(step.state_dict())
    with pytest.raises(ValueError, match='non-step'):
        step.load_state_dict(cosine.state_dict())
    other = build(optimizer(), total_steps=100, warmup_steps=0,
                  scheduler_type='step', steps_per_epoch=1)
    with pytest.raises(ValueError, match='updates per epoch changed'):
        other.load_state_dict(step.state_dict())


def test_optimizer_includes_encoder_and_queries_in_phase_two(modules):
    model = make_model(modules, num_queries=17)
    opt = modules.optim.build_optimizer(model, {})
    assert {g['side'] for g in opt.param_groups} == {'encoder', 'decoder'}
    included = {id(p) for g in opt.param_groups for p in g['params']}
    assert id(model.decoder.learned_queries.query_pos.weight) in included
    assert id(model.decoder.ref_point_head.weight) in included
    assert id(model.decoder.box_heads[0].layers[-1].weight) in included
    assert all(id(p) in included for p in model.encoder.parameters())


