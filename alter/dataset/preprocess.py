import numpy as np
from omegaconf import DictConfig


class StandardScaler:
    """
    Standard the input
    """

    def __init__(self, mean: np.array, std: np.array):
        self.mean = mean
        self.std = std

    def transform(self, data: np.array):
        return (data - self.mean) / self.std

    def inverse_transform(self, data: np.array):
        return (data * self.std) + self.mean


def prepare_series(cfg, series):
    # MWGBGT defers scaling until duplicate grouping and splitting are complete.
    if cfg.get('model', {}).get('train_only_scaling', False):
        return series
    return StandardScaler(mean=np.mean(series), std=np.std(series)).transform(series)


def reduce_sample_size(config: DictConfig, *args):
    sz = args[0].shape[0]
    used_sz = int(sz * config.datasz.percentage)
    return [d[:used_sz] for d in args]
