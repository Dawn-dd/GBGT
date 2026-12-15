import numpy as np
import torch
from .preprocess import prepare_series
from omegaconf import DictConfig, open_dict

def load_adni_data(cfg: DictConfig):
    data = np.load(cfg.dataset.path, allow_pickle=True).item()

    final_timeseires = data.get("timeseires", data.get("timeseries"))
    final_pearson = data.get("corr", data.get("adj"))
    labels = data.get("label")
    if labels.ndim > 1:
        labels = labels.squeeze()
    
    # 如果没有site信息，创建一个默认值
    site = data.get('site', np.zeros(len(labels)))
    
    # 标准化时间序列
    final_timeseires = prepare_series(cfg, final_timeseires)
    
    # 转换为PyTorch张量
    final_timeseires, final_pearson, labels = [torch.from_numpy(data).float() 
                                              for data in (final_timeseires, final_pearson, labels)]
    
    # 更新配置
    with open_dict(cfg):
        cfg.dataset.node_sz, cfg.dataset.node_feature_sz = final_pearson.shape[1:]
        cfg.dataset.timeseries_sz = final_timeseires.shape[1] if final_timeseires.shape[2] == cfg.dataset.node_sz else final_timeseires.shape[2]
    
    return final_timeseires, final_pearson, labels, site
