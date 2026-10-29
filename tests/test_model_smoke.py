"""Phase, optimizer, scheduler and resume regressions without pretrained weights."""
from copy import deepcopy
from types import SimpleNamespace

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
    phase = modules.trainer.build_training_phase({}, 'joint')
    modules.trainer._set_phase_trainability(model, phase, modules.trainer._capture_base_trainability(model))
    opt = modules.optim.build_optimizer(model, {})
    assert {g['side'] for g in opt.param_groups} == {'encoder', 'decoder'}
    included = {id(p) for g in opt.param_groups for p in g['params']}
    assert id(model.decoder.learned_queries.query_pos.weight) in included
    assert id(model.decoder.ref_point_head.weight) in included
    assert id(model.decoder.box_heads[0].layers[-1].weight) in included
    assert all(id(p) in included for p in model.encoder.parameters())


@pytest.mark.parametrize('kind', ['cosine', 'step'])
def test_real_training_loop_accumulation_and_resume(modules, tmp_path, monkeypatch, kind):
    t = modules.trainer
    metadata = {'fingerprint': 'toy-training'}
    class Loader:
        def __init__(self, role):
            self.dataset = SimpleNamespace(role=role, split_metadata=metadata)
        def __len__(self):
            return 3
        def __iter__(self):
            for _ in range(3):
                yield torch.ones(1, 2), [], ['ship']
    class Model(nn.Module):
        load_checkpoint_weights = modules.model.MDETRGv2.load_checkpoint_weights

        def __init__(self):
            super().__init__()
            self.encoder, self.decoder = nn.Linear(2, 1), nn.Linear(1, 1)
            self.decoder.query_design = modules.common['LearnedPointDecoder'].query_design
        def forward(self, samples, captions, encoder_only=False):
            assert encoder_only
            return self.encoder(samples)
    class Criterion(nn.Module):
        def forward(self, output, targets, **kwargs):
            return {'loss_total': output.square().mean()}
    config = dict(
        data={'dataset_type': 'dota', 'image_size': 704},
        optimizer={'lr_main': .01, 'weight_decay': 0.},
        scheduler={'type': kind, 'warmup_fraction': .25, 'step_drop_last_epochs': 1, 'step_gamma': .1},
        training={'device': 'cpu', 'precision': 'fp32', 'accumulation_steps': 2,
                  'print_every': 1000, 'gradient_clip_norm': 1.,
                  'phases': {'encoder_pretrain': {'epochs': 4}}})
    monkeypatch.setattr(t, 'validation_summary', lambda *a, **k: {'val_loss': 1., 'encoder_span_mass': .5})
    def run(root, resume=None):
        torch.manual_seed(12)
        t.train(model=Model(), criterion=Criterion(), train_loader=Loader('train'),
                val_loader=Loader('val'), config=deepcopy(config), output_dir=root,
                phase_name='encoder_pretrain', resume=resume)
    run(tmp_path / 'full')
    expected = torch.load(tmp_path / 'full/encoder_pretrain/checkpoint_last.pt', weights_only=True)
    real_save = torch.save
    class Interrupted(Exception):
        pass
    def interrupt(state, path, *a, **k):
        real_save(state, path, *a, **k)
        if str(path).endswith('checkpoint_last.pt') and state.get('phase_epoch') == 1:
            raise Interrupted
    with monkeypatch.context() as patch:
        patch.setattr(torch, 'save', interrupt)
        with pytest.raises(Interrupted):
            run(tmp_path / 'resumed')
    path = tmp_path / 'resumed/encoder_pretrain/checkpoint_last.pt'
    run(tmp_path / 'resumed', resume=path)
    actual = torch.load(path, weights_only=True)
    assert actual['global_step'] == expected['global_step'] == 8
    assert actual['scheduler'] == expected['scheduler']
    assert actual['primary_metric'] == {'name': 'negative_val_loss', 'value': -1.}
    for key in expected['model']:
        torch.testing.assert_close(actual['model'][key], expected['model'][key], rtol=0, atol=0)
    if kind == 'step':
        assert actual['scheduler']['drop_step'] == 6
    with pytest.raises(ValueError, match='already contains a run'):
        run(tmp_path / 'resumed')
