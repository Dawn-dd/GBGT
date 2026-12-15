import numpy as np
import torch
from alter.dataset.dataloader import group_exact_series
from alter.dataset.dataloader import init_stratified_dataloader
from omegaconf import OmegaConf


def test_duplicate_grouping_preserves_every_record_and_is_deterministic():
    x = torch.arange(24).reshape(6, 2, 2).float()
    x[4] = x[0]
    original = [np.array([0, 1, 2]), np.array([3]), np.array([4, 5])]
    grouped = group_exact_series(x, original)
    assert sorted(np.concatenate(grouped).tolist()) == list(range(6))
    assert 0 in grouped[0] and 4 in grouped[0]
    assert len(grouped[1]) and len(grouped[2])
    for a, b in zip(grouped, group_exact_series(x, original)):
        np.testing.assert_array_equal(a, b)


def test_nonduplicate_splits_are_unchanged():
    x = torch.arange(24).reshape(6, 2, 2).float()
    original = [np.array([2, 0, 1]), np.array([3]), np.array([5, 4])]
    for a, b in zip(original, group_exact_series(x, original)):
        np.testing.assert_array_equal(a, b)


def test_loader_grouping_keeps_ids_labels_and_all_samples_aligned():
    x = torch.arange(160).reshape(40, 2, 2).float()
    x[30] = x[0]
    labels = torch.arange(40) % 2
    fc = torch.arange(160).reshape(40, 2, 2).float()
    cfg = OmegaConf.create({'seed': 1, 'dataset': {'train_set': .7, 'val_set': .1,
                           'batch_size': 8, 'drop_last': False, 'group_exact_duplicates': True},
                           'datasz': {'percentage': 1.}, 'training': {'epochs': 2}})
    loaders = init_stratified_dataloader(cfg, x, fc, labels, np.zeros(40))
    owners = {}
    for split, loader in enumerate(loaders):
        for series, corr, label, row_id in loader.dataset:
            i = int(row_id)
            assert i not in owners
            owners[i] = split
            torch.testing.assert_close(series, x[i])
            torch.testing.assert_close(corr, fc[i])
            assert label.argmax() == labels[i]
    assert set(owners) == set(range(40))
    assert owners[0] == owners[30]
    assert cfg.steps_per_epoch == len(loaders[0])


def test_scaling_ignores_held_out_values():
    cfg = OmegaConf.create({'seed': 0, 'model': {'train_only_scaling': True},
                           'dataset': {'train_set': .7, 'val_set': .1,
                                       'batch_size': 8, 'drop_last': False,
                                       'group_exact_duplicates': True},
                           'datasz': {'percentage': 1.}, 'training': {'epochs': 2}})
    x = torch.arange(240).reshape(40, 2, 3).float()
    def split():
        return init_stratified_dataloader(cfg, x, torch.zeros(40, 2, 2),
                                          torch.arange(40) % 2, np.zeros(40))
    train, val, test = split()
    scaled, _, _, ids = train.dataset.tensors
    mean, std = x[ids].mean(), x[ids].std(unbiased=False)
    for loader in (train, val, test):
        series, _, _, indices = loader.dataset.tensors
        torch.testing.assert_close(series, (x[indices] - mean) / std)
    x[test.dataset.tensors[3]] += 10000
    torch.testing.assert_close(split()[0].dataset.tensors[0], scaled)
