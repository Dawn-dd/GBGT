from omegaconf import DictConfig, open_dict
from .abide import load_abide_data
from .adni import load_adni_data
from .adhd import load_adhd_data
from .dataloader import init_dataloader, init_stratified_dataloader
from typing import List
import torch.utils as utils


def dataset_factory(cfg: DictConfig) -> List[utils.data.DataLoader]:

    # 支持的数据集名称
    assert cfg.dataset.name in ['abide', 'abide_granular', 'adni', 'adhd']

    # 为 abide_granular 复用 abide 的 loader
    if cfg.dataset.name == 'abide_granular':
        datasets = load_abide_data(cfg)
    else:
        datasets = eval(f"load_{cfg.dataset.name}_data")(cfg)
        
    dataloaders = init_stratified_dataloader(cfg, *datasets) \
        if cfg.dataset.stratified \
        else init_dataloader(cfg, *datasets)

    return dataloaders