import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from alter.training.training import Train
from alter.models.MWGBGT import MWGBGT
from alter.utils import accuracy


@pytest.mark.parametrize('patience,expected_epochs', [(2, 4), (0, 6)])
@pytest.mark.parametrize('test_once', [True, False])
def test_stopping_uses_validation_and_restores_best(tmp_path, monkeypatch, patience, expected_epochs, test_once):
    monkeypatch.setattr('alter.training.training.wandb.log', lambda *a, **k: None)
    model = torch.nn.Linear(1, 1, bias=False)
    cfg = OmegaConf.create({
        'training': {'epochs': 6}, 'total_steps': 6,
        'log_path': str(tmp_path), 'unique_id': 'run', 'save_learnable_graph': False,
        'model': {'early_stopping_patience': patience, 'progress_every': 0,
                  'test_best_only': test_once}, 'dataset': {},
    })
    loaders = [object(), object(), object()]
    trainer = Train(cfg, model, [None], [SimpleNamespace(lr=1e-4)], loaders, logging.getLogger('test'))
    val_auc = [.6, .7, .69, .68, .67, .66]
    calls = []
    tested_weights = []

    def train_epoch(*args):
        calls.append(1)
        with torch.no_grad():
            model.weight.fill_(len(calls))
        trainer.train_loss.update_with_weight(.1, 1)
        trainer.train_accuracy.update_with_weight(100., 1)

    def evaluate(loader, loss_meter, acc_meter):
        if loader is loaders[2]:
            tested_weights.append(model.weight.item())
        loss_meter.update_with_weight(.8, 1)
        acc_meter.update_with_weight(60., 1)
        # Test AUC improves every epoch; it must not affect stopping or selection.
        auc = val_auc[len(calls)-1] if loader is loaders[1] else .5 + len(calls)*.05
        return [auc, .6, .6, .6, None, .6, .6]

    trainer.train_per_epoch = train_epoch
    trainer.test_per_epoch = evaluate
    trainer.train()
    assert len(calls) == expected_epochs
    assert model.weight.item() == 2.
    for filename in ['best_model.pt', 'model.pt']:
        saved = torch.load(tmp_path / 'run' / filename, weights_only=True)
        assert saved['weight'].item() == 2.
    history = np.load(tmp_path / 'run/training_process.npy', allow_pickle=True)
    assert len(history) == expected_epochs
    assert tested_weights == ([2.] if test_once else list(range(1, expected_epochs + 1)))
    assert [row['Epoch'] for row in history if 'Test AUC' in row] == (
        [1] if test_once else list(range(expected_epochs)))


def test_accuracy_matches_manual_count():
    logits = torch.tensor([[3., 1.], [0., 2.], [4., 1.], [0., 1.]])
    targets = torch.tensor([0, 1, 1, 1])
    assert accuracy(logits, targets)[0] == 75.
    assert accuracy(logits, logits.argmax(1))[0] == 100.


def test_default_progress_is_quiet(caplog):
    defaults = OmegaConf.load('alter/conf/model/mwgbgt.yaml')
    assert defaults.progress_every == 0
    assert defaults.early_stopping_patience == 15
    model = MWGBGT(OmegaConf.create({
        'dataset': {'node_sz': 12, 'num_classes': 2},
        'model': {'dyn_min_granule_size': 2, 'cpu_threads': 2, 'progress_every': 0},
    }))
    x = torch.randn(2, 12, 40)
    loader = DataLoader(TensorDataset(x, torch.zeros(2, 12, 12),
                                     torch.eye(2), torch.arange(2)), batch_size=2)
    with caplog.at_level(logging.INFO):
        model.fit_training_data(loader)
    assert not [r for r in caplog.records if r.name.endswith('mwgbgt') and r.levelno >= logging.INFO]
