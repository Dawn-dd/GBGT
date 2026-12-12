import bisect
import math
from typing import List
from omegaconf import DictConfig
import torch


class LRScheduler:
    def __init__(self, cfg: DictConfig,  optimizer_cfg: DictConfig):
        self.lr_config = optimizer_cfg.lr_scheduler
        self.training_config = cfg
        self.lr = optimizer_cfg.lr

        assert self.lr_config.mode in [
            'step', 'poly', 'cos', 'linear', 'decay']

    def update(self, optimizer: torch.optim.Optimizer, step: int):
        lr_config = self.lr_config
        lr_mode = lr_config.mode
        base_lr = lr_config.base_lr
        target_lr = lr_config.target_lr

        warm_up_from = lr_config.warm_up_from
        warm_up_steps = lr_config.warm_up_steps
        total_steps = self.training_config.total_steps

        assert 0 <= step <= total_steps
        # Optional decay horizon independent of the maximum training duration.
        # Clamp at its endpoint so cosine does not rise again after the horizon.
        decay_epochs = lr_config.get('decay_epochs', None)
        if decay_epochs is None:
            decay_epochs = self.training_config.get('model', {}).get('lr_decay_epochs', None)
        decay_steps = total_steps
        if decay_epochs is not None:
            if lr_mode not in ('cos', 'linear', 'poly'):
                raise ValueError('decay_epochs requires cos, linear or poly scheduling')
            decay_steps = float(decay_epochs) * self.training_config.steps_per_epoch
            if not math.isfinite(decay_steps) or decay_steps <= 0:
                raise ValueError('decay_epochs must be positive and finite')
        if decay_steps <= warm_up_steps:
            raise ValueError('Decay horizon must exceed warm-up steps')
        if step < warm_up_steps:
            current_ratio = step / warm_up_steps
            self.lr = warm_up_from + (base_lr - warm_up_from) * current_ratio
        else:
            current_ratio = min(1.0, (step - warm_up_steps) / \
                (decay_steps - warm_up_steps))
            if lr_mode == 'step':
                count = bisect.bisect_left(lr_config.milestones, current_ratio)
                self.lr = base_lr * pow(lr_config.decay_factor, count)
            elif lr_mode == 'poly':
                poly = pow(1 - current_ratio, lr_config.poly_power)
                self.lr = target_lr + (base_lr - target_lr) * poly
            elif lr_mode == 'cos':
                cosine = math.cos(math.pi * current_ratio)
                self.lr = target_lr + (base_lr - target_lr) * (1 + cosine) / 2
            elif lr_mode == 'linear':
                self.lr = target_lr + \
                    (base_lr - target_lr) * (1 - current_ratio)
            elif lr_mode == 'decay':
                epoch = step // self.training_config.steps_per_epoch
                self.lr = base_lr * lr_config.lr_decay ** epoch

        for param_group in optimizer.param_groups:
            param_group['lr'] = self.lr


def lr_scheduler_factory(lr_configs: List[DictConfig], cfg: DictConfig) -> List[LRScheduler]:
    return [LRScheduler(cfg=cfg, optimizer_cfg=lr_config) for lr_config in lr_configs]
