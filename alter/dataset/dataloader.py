import torch
import torch.utils.data as utils
from omegaconf import DictConfig, open_dict
from typing import List
from sklearn.model_selection import StratifiedShuffleSplit
import numpy as np
import torch.nn.functional as F
import hashlib


def _training_stats(series):
    std, mean = torch.std_mean(series, unbiased=False)
    if not torch.isfinite(std) or std <= 0:
        raise ValueError('Training series must have finite, nonzero standard deviation')
    return mean, std


def group_exact_series(series, split_indices):
    """Keep identical series together, retaining every row and its original ID.

    Assign a duplicate group to the split containing most of its rows; ties use
    train/validation/test order. This uses neither labels nor model performance.
    Split sizes may change slightly. Near duplicates are not detected.
    """
    owners = {int(i): split for split, ids in enumerate(split_indices) for i in ids}
    groups = {}
    for i in sorted(owners):
        row = series[i].detach().cpu().contiguous().numpy()
        digest = hashlib.sha256(row.tobytes()).hexdigest()
        groups.setdefault(digest, []).append(i)
    for ids in groups.values():
        counts = [sum(owners[i] == split for i in ids) for split in range(len(split_indices))]
        target = max(range(len(counts)), key=lambda split: counts[split])
        for i in ids:
            owners[i] = target
    # Preserve original row ordering wherever possible.
    order = [int(i) for indices in split_indices for i in indices]
    return [np.array([i for i in order if owners[i] == split], dtype=np.int64)
            for split in range(len(split_indices))]


def init_dataloader(cfg: DictConfig,
                    final_timeseires: torch.tensor,
                    final_pearson: torch.tensor,
                    labels: torch.tensor,
                    stratified=None) -> List[utils.DataLoader]:
    labels = F.one_hot(labels.to(torch.int64))
    length = final_timeseires.shape[0]
    train_length = int(length*cfg.dataset.train_set*cfg.datasz.percentage)
    val_length = int(length*cfg.dataset.val_set)
    if cfg.datasz.percentage == 1.0:
        test_length = length-train_length-val_length
    else:
        test_length = int(length*(1-cfg.dataset.val_set-cfg.dataset.train_set))

    # 新增：为每个样本保留原始下标作为 sample_id
    all_indices = torch.arange(length, dtype=torch.long)

    dataset = utils.TensorDataset(
        final_timeseires[:train_length+val_length+test_length],
        final_pearson[:train_length+val_length+test_length],
        labels[:train_length+val_length+test_length],
        all_indices[:train_length+val_length+test_length],  # sample_id
    )

    train_dataset, val_dataset, test_dataset = utils.random_split(
        dataset, [train_length, val_length, test_length],
        generator=torch.Generator().manual_seed(cfg.get('seed', 42)))
    if cfg.get('model', {}).get('train_only_scaling', False):
        mean, std = _training_stats(dataset.tensors[0][train_dataset.indices])
        # All three Subsets reference this same TensorDataset.
        dataset.tensors = ((dataset.tensors[0] - mean) / std, *dataset.tensors[1:])
    train_dataloader = utils.DataLoader(
        train_dataset, batch_size=cfg.dataset.batch_size, shuffle=True, drop_last=cfg.dataset.drop_last)

    val_dataloader = utils.DataLoader(
        val_dataset, batch_size=cfg.dataset.batch_size, shuffle=True, drop_last=False)

    test_dataloader = utils.DataLoader(
        test_dataset, batch_size=cfg.dataset.batch_size, shuffle=True, drop_last=False)

    with open_dict(cfg):
        cfg.steps_per_epoch = len(train_dataloader)
        cfg.total_steps = cfg.steps_per_epoch * cfg.training.epochs
    if not cfg.steps_per_epoch:
        raise ValueError('Empty training loader; reduce batch size or disable drop_last')
    return [train_dataloader, val_dataloader, test_dataloader]


def init_stratified_dataloader(cfg: DictConfig,
                               final_timeseires: torch.tensor,
                               final_pearson: torch.tensor,
                               labels: torch.tensor,
                               stratified: np.array) -> List[utils.DataLoader]:
    # ADHD/ADNI supply a constant placeholder when site metadata is absent.
    # Keep historical splits reproducible unless duplicate grouping is enabled.
    if cfg.dataset.get('group_exact_duplicates', False) and np.unique(stratified).size == 1:
        stratified = labels.detach().cpu().numpy().reshape(-1)
    labels = F.one_hot(labels.to(torch.int64))
    length = final_timeseires.shape[0]
    train_length = int(length*cfg.dataset.train_set*cfg.datasz.percentage)
    val_length = int(length*cfg.dataset.val_set)
    if cfg.datasz.percentage == 1.0:
        test_length = length-train_length-val_length
    else:
        test_length = int(length*(1-cfg.dataset.val_set-cfg.dataset.train_set))

    all_indices = np.arange(length)  # numpy 用于sklearn

    split = StratifiedShuffleSplit(
        n_splits=1, test_size=val_length+test_length, train_size=train_length, random_state=cfg.get('seed', 42))
    for train_index, test_valid_index in split.split(final_timeseires, stratified):
        final_timeseires_train, final_pearson_train, labels_train = final_timeseires[
            train_index], final_pearson[train_index], labels[train_index]
        final_timeseires_val_test, final_pearson_val_test, labels_val_test = final_timeseires[
            test_valid_index], final_pearson[test_valid_index], labels[test_valid_index]
        stratified = stratified[test_valid_index]
        indices_train = all_indices[train_index]
        indices_val_test = all_indices[test_valid_index]

    split2 = StratifiedShuffleSplit(
        n_splits=1, test_size=test_length, random_state=cfg.get('seed', 42))
    for valid_index, test_index in split2.split(final_timeseires_val_test, stratified):
        final_timeseires_test, final_pearson_test, labels_test = final_timeseires_val_test[
            test_index], final_pearson_val_test[test_index], labels_val_test[test_index]
        final_timeseires_val, final_pearson_val, labels_val = final_timeseires_val_test[
            valid_index], final_pearson_val_test[valid_index], labels_val_test[valid_index]
        indices_test = indices_val_test[test_index]
        indices_val = indices_val_test[valid_index]

    if cfg.dataset.get('group_exact_duplicates', False):
        indices_train, indices_val, indices_test = group_exact_series(
            final_timeseires, [indices_train, indices_val, indices_test])
        final_timeseires_train, final_pearson_train, labels_train = (
            final_timeseires[indices_train], final_pearson[indices_train], labels[indices_train])
        final_timeseires_val, final_pearson_val, labels_val = (
            final_timeseires[indices_val], final_pearson[indices_val], labels[indices_val])
        final_timeseires_test, final_pearson_test, labels_test = (
            final_timeseires[indices_test], final_pearson[indices_test], labels[indices_test])

    if cfg.get('model', {}).get('train_only_scaling', False):
        mean, std = _training_stats(final_timeseires_train)
        for split in (final_timeseires_train, final_timeseires_val, final_timeseires_test):
            split.sub_(mean).div_(std)

    train_dataset = utils.TensorDataset(
        final_timeseires_train,
        final_pearson_train,
        labels_train,
        torch.from_numpy(indices_train).long(),   # sample_id
    )

    val_dataset = utils.TensorDataset(
        final_timeseires_val, final_pearson_val, labels_val,
        torch.from_numpy(indices_val).long(),
    )

    test_dataset = utils.TensorDataset(
        final_timeseires_test, final_pearson_test, labels_test,
        torch.from_numpy(indices_test).long(),
    )

    train_dataloader = utils.DataLoader(
        train_dataset, batch_size=cfg.dataset.batch_size, shuffle=True, drop_last=cfg.dataset.drop_last)

    val_dataloader = utils.DataLoader(
        val_dataset, batch_size=cfg.dataset.batch_size, shuffle=True, drop_last=False)

    test_dataloader = utils.DataLoader(
        test_dataset, batch_size=cfg.dataset.batch_size, shuffle=True, drop_last=False)

    with open_dict(cfg):
        cfg.steps_per_epoch = len(train_dataloader)
        cfg.total_steps = cfg.steps_per_epoch * cfg.training.epochs
    if not cfg.steps_per_epoch:
        raise ValueError('Empty training loader; reduce batch size or disable drop_last')
    return [train_dataloader, val_dataloader, test_dataloader]
