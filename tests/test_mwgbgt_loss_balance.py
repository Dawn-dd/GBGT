import logging
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from alter.training.training import Train
from alter.dataset.dataloader import init_dataloader


class MeanAuxModel(torch.nn.Module):
    loss_reference_batch_size = 16

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([.3, -.2]))

    def forward(self, x, fc, sample_ids=None):
        return x*self.weight, None, [(x*self.weight).square().mean()]

    def loss(self, aux):
        return aux[0]


def run(batch_size, count):
    model = MeanAuxModel()
    x = torch.tensor([[1., 2.]]).repeat(count, 1)
    y = torch.tensor([[1., 0.]]).repeat(count, 1)
    loader = DataLoader(TensorDataset(x, x, y, torch.arange(count)), batch_size=batch_size)
    cfg = OmegaConf.create({'training': {'epochs': 1}, 'total_steps': len(loader),
                           'log_path': '.', 'unique_id': 'unused', 'save_learnable_graph': False,
                           'dataset': {}, 'model': {'dec_loss_weight': 1.},
                           'preprocess': {'continus': False}})
    trainer = Train(cfg, model, [], [], [loader]*3, logging.getLogger('test'))
    trainer.current_step = 0
    optimizer = torch.optim.SGD(model.parameters(), lr=0.)
    trainer.train_per_epoch(optimizer, SimpleNamespace(update=lambda **kwargs: None))
    return model.weight.grad.clone(), trainer.train_loss.avg


@pytest.mark.parametrize('batch_size,count', [(2, 2), (16, 18), (8, 8), (32, 32)])
def test_repeated_records_have_same_gradient_and_loss(batch_size, count):
    expected_gradient, expected_loss = run(16, 16)
    gradient, loss = run(batch_size, count)
    torch.testing.assert_close(gradient, expected_gradient)
    assert loss == pytest.approx(expected_loss, abs=1e-7)


def test_full_reference_batch_preserves_original_objective():
    gradient, loss = run(16, 16)
    model = MeanAuxModel()
    x = torch.tensor([[1., 2.]]).repeat(16, 1)
    y = torch.tensor([[1., 0.]]).repeat(16, 1)
    logits, _, aux = model(x, x)
    original = torch.nn.functional.cross_entropy(logits, y, reduction='sum') + model.loss(aux)
    original.backward()
    torch.testing.assert_close(gradient, model.weight.grad)
    assert loss == pytest.approx(original.item()/16)


def test_nonstratified_split_obeys_seed():
    x = torch.randn(40, 12, 40)
    fc = torch.randn(40, 12, 12)
    y = torch.arange(40) % 2
    def split(seed):
        cfg = OmegaConf.create({'seed': seed, 'dataset': {
            'train_set': .7, 'val_set': .1, 'batch_size': 8, 'drop_last': False},
            'datasz': {'percentage': 1.}, 'training': {'epochs': 1}})
        loaders = init_dataloader(cfg, x, fc, y)
        return [set(int(row[3]) for row in loader.dataset) for loader in loaders]
    a, b, c = split(0), split(0), split(1)
    assert a == b
    assert a != c
    assert set.union(*a) == set(range(40))
    assert not any(a[i] & a[j] for i in range(3) for j in range(i))
