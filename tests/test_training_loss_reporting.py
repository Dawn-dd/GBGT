import logging
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from alter.training.training import Train
from alter.utils import TotalMeter


class FixedLogits(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.zeros(2))

    def forward(self, x, fc, sample_ids=None):
        return x + self.offset


@pytest.mark.parametrize('batch_size', [2, 3, 5])
def test_reported_cross_entropy_is_sample_mean(batch_size):
    x = torch.tensor([[2., -1.], [-1., 1.], [0., 0.], [1., 2.], [-2., 2.]])
    labels = torch.nn.functional.one_hot(torch.tensor([0, 1, 1, 0, 1]), 2).float()
    loader = DataLoader(TensorDataset(x, x, labels, torch.arange(5)), batch_size=batch_size)
    cfg = OmegaConf.create({'training': {'epochs': 1}, 'total_steps': len(loader),
                           'log_path': '.', 'unique_id': 'unused', 'save_learnable_graph': False,
                           'dataset': {}, 'model': {}, 'preprocess': {'continus': False}})
    model = FixedLogits()
    trainer = Train(cfg, model, [], [], [loader]*3, logging.getLogger('test'))
    meter, accuracy = TotalMeter(), TotalMeter()
    trainer.test_per_epoch(loader, meter, accuracy)
    expected = torch.nn.functional.cross_entropy(x, labels).item()
    assert meter.avg == pytest.approx(expected, abs=1e-7)
    trainer.current_step = 0
    optimizer = torch.optim.SGD(model.parameters(), lr=0.)
    trainer.train_per_epoch(optimizer, SimpleNamespace(update=lambda **kwargs: None))
    assert trainer.train_loss.avg == pytest.approx(expected, abs=1e-7)
    # Reporting changes must not silently change the original summed objective.
    start = ((len(x)-1)//batch_size)*batch_size
    offset = torch.zeros(2, requires_grad=True)
    torch.nn.functional.cross_entropy(x[start:] + offset, labels[start:], reduction='sum').backward()
    torch.testing.assert_close(model.offset.grad, offset.grad)


def test_balance_uses_training_counts_only_and_keeps_eval_unweighted():
    def loader(ids):
        y = torch.nn.functional.one_hot(torch.tensor(ids), 4).float()
        data = torch.zeros(len(ids), 4)
        return DataLoader(TensorDataset(data, data, y, torch.arange(len(ids))), batch_size=8)

    train = loader([0, 1, 2, 2, 3, 3, 3, 3])
    val = loader([0, 1, 2, 3])
    cfg = OmegaConf.create({'training': {'epochs': 1, 'balance_classes': True},
                           'total_steps': 1, 'log_path': '.', 'unique_id': 'unused',
                           'save_learnable_graph': False, 'dataset': {'num_classes': 4},
                           'model': {}, 'preprocess': {'continus': False}})
    model = FixedLogits()
    model.offset = torch.nn.Parameter(torch.zeros(4))
    trainer = Train(cfg, model, [], [], [train, val, val], logging.getLogger('test'))
    torch.testing.assert_close(trainer.train_loss_fn.weight, torch.tensor([2., 2., 1., .5]))
    assert trainer.loss_fn.weight is None
    trainer.current_step = 0
    trainer.train_per_epoch(torch.optim.SGD(model.parameters(), lr=0.),
                            SimpleNamespace(update=lambda **kwargs: None))
    torch.testing.assert_close(model.offset.grad, torch.zeros(4))
    # Predicting only class zero gives macro specificity .75 and sensitivity .25.
    result = trainer.test_per_epoch(val, TotalMeter(), TotalMeter())
    assert result[-2:] == pytest.approx([.75, .25])
