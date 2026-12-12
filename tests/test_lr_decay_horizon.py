import math
import pytest
import torch
from omegaconf import OmegaConf
from alter.components.lr_scheduler import LRScheduler
from alter.dataset.dataloader import init_dataloader, init_stratified_dataloader


@pytest.mark.parametrize('mode', ['cos', 'linear', 'poly'])
def test_short_horizon_reaches_target_and_stays_there(mode):
    cfg = OmegaConf.create({'steps_per_epoch': 45, 'total_steps': 9000})
    opt_cfg = OmegaConf.load('alter/conf/optimizer/adam.yaml')[0]
    opt_cfg.lr_scheduler.mode = mode
    opt_cfg.lr_scheduler.decay_epochs = 30
    scheduler = LRScheduler(cfg, opt_cfg)
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=1.)
    values = []
    for step in (0, 45*10, 45*30, 45*40, 9000):
        scheduler.update(optimizer, step)
        values.append(scheduler.lr)
    assert values[0] == pytest.approx(1e-4)
    assert values[0] > values[1] > values[2]
    assert values[2:] == pytest.approx([1e-5]*3)
    assert optimizer.param_groups[0]['lr'] == pytest.approx(1e-5)


def test_default_schedule_and_warmup():
    cfg = OmegaConf.create({'steps_per_epoch': 45, 'total_steps': 9000})
    opt_cfg = OmegaConf.load('alter/conf/optimizer/adam.yaml')[0]
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=1.)
    scheduler = LRScheduler(cfg, opt_cfg)
    scheduler.update(optimizer, 450)
    assert scheduler.lr == pytest.approx(1e-5 + 9e-5*(1+math.cos(math.pi*450/9000))/2)
    opt_cfg.lr_scheduler.decay_epochs = 30
    opt_cfg.lr_scheduler.warm_up_steps = 90
    scheduler.update(optimizer, 45)
    assert scheduler.lr == pytest.approx(5e-5)
    scheduler.update(optimizer, 1350)
    assert scheduler.lr == pytest.approx(1e-5)
    opt_cfg.lr_scheduler.decay_epochs = 2
    with pytest.raises(ValueError, match='warm-up'):
        scheduler.update(optimizer, 100)


@pytest.mark.parametrize('stratified', [False, True])
@pytest.mark.parametrize('drop_last', [False, True])
def test_step_count_matches_actual_batches(stratified, drop_last):
    cfg = OmegaConf.create({'seed': 0, 'dataset': {
        'train_set': .7, 'val_set': .1, 'batch_size': 8, 'drop_last': drop_last},
        'datasz': {'percentage': 1.}, 'training': {'epochs': 200}})
    y = torch.arange(40) % 2
    factory = init_stratified_dataloader if stratified else init_dataloader
    train, _, _ = factory(cfg, torch.randn(40, 12, 40), torch.randn(40, 12, 12), y, y.numpy())
    expected = 3 if drop_last else 4
    assert len(train) == cfg.steps_per_epoch == expected
    assert cfg.total_steps == expected*200
    if not drop_last:
        ids = torch.cat([batch[3] for batch in train])
        assert len(ids) == len(set(ids.tolist())) == 28
