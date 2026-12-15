from alter.utils import accuracy, TotalMeter, count_params
import torch
import numpy as np
from pathlib import Path
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from alter.utils import continus_mixup_data
import wandb
from omegaconf import DictConfig
from typing import List
import torch.utils.data as utils
from alter.components import LRScheduler
import logging


class Train:

    def __init__(self, cfg: DictConfig,
                 model: torch.nn.Module,
                 optimizers: List[torch.optim.Optimizer],
                 lr_schedulers: List[LRScheduler],
                 dataloaders: List[utils.DataLoader],
                 logger: logging.Logger) -> None:

        self.config = cfg
        self.logger = logger
        self.model = model
        self.device = next(model.parameters()).device
        self.logger.debug(f'#model params: {count_params(self.model)}')
        self.train_dataloader, self.val_dataloader, self.test_dataloader = dataloaders
        self.epochs = cfg.training.epochs
        self.early_stopping_patience = int(cfg.training.get(
            'early_stopping_patience', cfg.model.get('early_stopping_patience', 0)))
        if self.early_stopping_patience < 0:
            raise ValueError('early_stopping_patience must be nonnegative')
        self.total_steps = cfg.total_steps
        self.optimizers = optimizers
        self.lr_schedulers = lr_schedulers
        label_smoothing = getattr(cfg.training, 'label_smoothing', 0.0)
        self.loss_fn = torch.nn.CrossEntropyLoss(reduction='sum', label_smoothing=label_smoothing)
        self.train_loss_fn = self.loss_fn
        if cfg.training.get('balance_classes', False):
            # Count one-hot labels once, before mixup. Keep evaluation unweighted.
            counts = self.train_dataloader.dataset.tensors[2].float().sum(dim=0)
            if counts.ndim != 1 or (counts <= 0).any():
                raise ValueError('Class balancing requires every class in the training split')
            weights = counts.sum() / (counts.numel() * counts)
            self.train_loss_fn = torch.nn.CrossEntropyLoss(
                weight=weights.to(self.device), reduction='sum', label_smoothing=label_smoothing)
        self.loss_reference_batch_size = getattr(model, 'loss_reference_batch_size', None)
        if self.loss_reference_batch_size is not None and self.loss_reference_batch_size <= 0:
            raise ValueError('loss_reference_batch_size must be positive')
        self.save_path = Path(cfg.log_path) / cfg.unique_id
        self.save_learnable_graph = cfg.save_learnable_graph
        self.num_classes = getattr(cfg.dataset, 'num_classes', 2)

        if hasattr(self.model, 'fit_training_data'):
            self.model.fit_training_data(self.train_dataloader)

        self.init_meters()

    def init_meters(self):
        self.train_loss, self.val_loss,\
            self.test_loss, self.train_accuracy,\
            self.val_accuracy, self.test_accuracy = [
                TotalMeter() for _ in range(6)]

    def reset_meters(self):
        for meter in [self.train_accuracy, self.val_accuracy,
                      self.test_accuracy, self.train_loss,
                      self.val_loss, self.test_loss]:
            meter.reset()

    def train_per_epoch(self, optimizer, lr_scheduler):
        self.model.train()

        for batch_index, (time_series, node_feature, label, sample_id) in enumerate(self.train_dataloader, 1):
            label = label.float()
            self.current_step += 1

            lr_scheduler.update(optimizer=optimizer, step=self.current_step)

            time_series, node_feature, label, sample_id = \
                time_series.to(self.device), node_feature.to(self.device), label.to(self.device), sample_id.to(self.device)

            # 保留原始标签用于计算准确率
            label_orig = label.clone()

            if self.config.preprocess.continus:
                time_series, node_feature, label = continus_mixup_data(
                    time_series, node_feature, y=label, device=self.device)

            # 前向传播：兼容返回 (logits,) / (logits, assignments) / (logits, x, assignments) 等格式
            output = self.model(
                time_series, node_feature, sample_ids=sample_id
            )
            if isinstance(output, tuple):
                logits = output[0]
                assignments = output[-1] if len(output) >= 2 else []
            else:
                logits = output
                assignments = []

            # 分类损失
            cls_loss = self.train_loss_fn(logits, label)

            # DEC 聚类损失 (仅支持该接口的模型)
            if hasattr(self.model, 'loss') and assignments:
                dec_loss = self.model.loss(assignments)
                dec_w = getattr(self.config.model, "dec_loss_weight", 1.0)
            else:
                dec_loss = torch.tensor(0.0, device=cls_loss.device)
                dec_w = 0.0

            if self.loss_reference_batch_size is not None:
                # MWGBGT returns a per-record/window mean DEC loss. Both terms
                # must have a fixed relative weight, even on a short final batch.
                reference = self.loss_reference_batch_size
                mean_loss = cls_loss / label.shape[0] + dec_w * dec_loss / reference
                # Retain historical full-batch gradient magnitude and Adam's
                # weight-decay balance instead of silently rescaling by 16.
                loss = reference * mean_loss
                reported_loss = mean_loss
            else:
                # Preserve other models' existing loss contracts.
                loss = cls_loss + dec_w * dec_loss
                reported_loss = loss / label.shape[0]

            self.train_loss.update_with_weight(reported_loss.item(), label.shape[0])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            top1 = accuracy(logits, label_orig.argmax(dim=1))[0]
            self.train_accuracy.update_with_weight(top1, label.shape[0])
            interval = self.config.model.get('progress_every', 0)
            if interval and (batch_index % interval == 0 or batch_index == len(self.train_dataloader)):
                self.logger.info('Train batch %s/%s | Loss %.4f | Accuracy %.2f%%',
                                 batch_index, len(self.train_dataloader), self.train_loss.avg, self.train_accuracy.avg)
            # wandb.log({"LR": lr_scheduler.lr,
            #            "Iter loss": loss.item()})

    def test_per_epoch(self, dataloader, loss_meter, acc_meter):
        labels = []
        result = []

        self.model.eval()

        for time_series, node_feature, label, sample_id in dataloader:
            time_series, node_feature, label, sample_id = \
                time_series.to(self.device), node_feature.to(self.device), label.to(self.device), sample_id.to(self.device)

            with torch.no_grad():
                output_raw = self.model(
                    time_series, node_feature, sample_ids=sample_id
                )
                if isinstance(output_raw, tuple):
                    output = output_raw[0]
                else:
                    output = output_raw

                label = label.float()
                loss = self.loss_fn(output, label)
                loss_meter.update_with_weight(loss.item() / label.shape[0], label.shape[0])

                top1 = accuracy(output, label.argmax(dim=1))[0]
                acc_meter.update_with_weight(top1, label.shape[0])

                probs = F.softmax(output, dim=1)
                result.append(probs.cpu())
                labels += label.argmax(dim=1).cpu().tolist()

        result = torch.cat(result, dim=0).numpy()  # (N, C)
        labels = np.array(labels)                    # (N,)

        # AUC: binary vs multi-class
        if self.num_classes == 2:
            auc = roc_auc_score(labels, result[:, 1])
        else:
            try:
                auc = roc_auc_score(labels, result, multi_class='ovr', average='macro')
            except ValueError:
                auc = 0.0

        preds = result.argmax(axis=1)
        metric = precision_recall_fscore_support(
            labels, preds, average='macro', zero_division=0)

        # Binary: class 1 is positive. Multiclass: macro one-vs-rest rates.
        cm = confusion_matrix(labels, preds, labels=np.arange(self.num_classes))
        positives = cm.sum(axis=1)
        negatives = cm.sum() - positives
        tp = cm.diagonal()
        tn = negatives - (cm.sum(axis=0) - tp)
        sen = tp / positives.clip(min=1)
        spe = tn / negatives.clip(min=1)
        if self.num_classes == 2:
            return [auc] + list(metric) + [spe[1], sen[1]]
        return [auc] + list(metric) + [spe.mean(), sen.mean()]

    def generate_save_learnable_matrix(self):

        # wandb.log({'heatmap_with_text': wandb.plots.HeatMap(x_labels, y_labels, matrix_values, show_text=False)})
        learable_matrixs = []

        labels = []

        for time_series, node_feature, label, sample_id in self.test_dataloader:
            label = label.long()
            time_series, node_feature, label, sample_id = \
                time_series.to(self.device), node_feature.to(self.device), label.to(self.device), sample_id.to(self.device)
            output_raw = self.model(time_series, node_feature, sample_ids=sample_id)
            if isinstance(output_raw, tuple) and len(output_raw) >= 2:
                learable_matrix = output_raw[1]
            else:
                learable_matrix = output_raw if not isinstance(output_raw, tuple) else output_raw[0]

            learable_matrixs.append(learable_matrix.cpu().detach().numpy())
            labels += label.tolist()

        self.save_path.mkdir(exist_ok=True, parents=True)
        np.save(self.save_path/"learnable_matrix.npy", {'matrix': np.vstack(
            learable_matrixs), "label": np.array(labels)}, allow_pickle=True)

    def save_result(self, results: torch.Tensor):
        self.save_path.mkdir(exist_ok=True, parents=True)
        np.save(self.save_path/"training_process.npy",
                results, allow_pickle=True)

        torch.save(self.model.state_dict(), self.save_path/"model.pt")

    def train(self):
        training_process = []
        self.current_step = 0
        best_val_auc = float('-inf')
        best_test_result = None
        best_test_accuracy = 0.0
        best_epoch = 0
        best_model_state = None
        epochs_without_improvement = 0

        for epoch in range(self.epochs):
            self.reset_meters()
            if self.config.model.get('progress_every', 0):
                self.logger.info('Epoch %s/%s: training started', epoch+1, self.epochs)

            # Anneal Gumbel-Softmax temperature for soft granule assignment
            if hasattr(self.model, 'anneal_tau'):
                self.model.anneal_tau(epoch, self.epochs)

            # Reset dynamic granule cache each epoch (allows recomputation)
            if hasattr(self.model, 'dynamic_constructor') and self.model.dynamic_constructor is not None:
                recompute = getattr(self.config.model, "dyn_recompute_per_epoch", False)
                if recompute:
                    self.model.dynamic_constructor.reset_cache()

            self.train_per_epoch(self.optimizers[0], self.lr_schedulers[0])
            if self.config.model.get('progress_every', 0):
                self.logger.info('Epoch %s/%s: validation started', epoch+1, self.epochs)
            val_result = self.test_per_epoch(self.val_dataloader,
                                             self.val_loss, self.val_accuracy)

            if self.config.model.get('progress_every', 0):
                self.logger.info('Epoch %s/%s: test evaluation started', epoch+1, self.epochs)
            test_result = self.test_per_epoch(self.test_dataloader,
                                              self.test_loss, self.test_accuracy)

            self.logger.info(" | ".join([
                f'Epoch[{epoch}/{self.epochs}]',
                f'Train Loss:{self.train_loss.avg: .3f}',
                f'Train Accuracy:{self.train_accuracy.avg: .3f}%',
                f'Val Loss:{self.val_loss.avg: .3f}',
                f'Test Loss:{self.test_loss.avg: .3f}',
                f'Test Accuracy:{self.test_accuracy.avg: .3f}%',
                f'Val AUC:{val_result[0]:.4f}',
                f'Test AUC:{test_result[0]:.4f}',
                f'Test Sen:{test_result[-1]:.4f}',
                f'Test Spe:{test_result[-2]:.4f}',
                f'LR:{self.lr_schedulers[0].lr:.3e}'
            ]))

            wandb.log({
                "Train Loss": self.train_loss.avg,
                "Train Accuracy": self.train_accuracy.avg,
                "Test Loss": self.test_loss.avg,
                "Test Accuracy": self.test_accuracy.avg,
                "Val AUC": val_result[0],
                "Test AUC": test_result[0],
                'Test Sensitivity': test_result[-1],
                'Test Specificity': test_result[-2],
                'micro F1': test_result[-4],
                'micro recall': test_result[-5],
                'micro precision': test_result[-6],
            })

            # Track best model by val AUC
            if val_result[0] > best_val_auc:
                best_val_auc = val_result[0]
                best_test_result = test_result
                best_test_accuracy = self.test_accuracy.avg
                best_epoch = epoch
                best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                epochs_without_improvement = 0
                # Persist immediately so interruption does not lose the best model.
                self.save_path.mkdir(exist_ok=True, parents=True)
                torch.save(best_model_state, self.save_path / 'best_model.pt')
            else:
                epochs_without_improvement += 1

            training_process.append({
                "Epoch": epoch,
                "Train Loss": self.train_loss.avg,
                "Train Accuracy": self.train_accuracy.avg,
                "Test Loss": self.test_loss.avg,
                "Test Accuracy": self.test_accuracy.avg,
                "Test AUC": test_result[0],
                'Test Sensitivity': test_result[-1],
                'Test Specificity': test_result[-2],
                'micro F1': test_result[-4],
                'micro recall': test_result[-5],
                'micro precision': test_result[-6],
                "Val AUC": val_result[0],
                "Val Loss": self.val_loss.avg,
            })

            if (self.early_stopping_patience > 0
                    and epochs_without_improvement >= self.early_stopping_patience):
                self.logger.info('Early stopping at epoch %s: validation AUC has not improved for %s epochs',
                                 epoch, self.early_stopping_patience)
                break

        # Report best result
        if best_test_result is not None:
            self.logger.info(f'Best Epoch[{best_epoch}] | Val AUC:{best_val_auc:.4f} | '
                             f'Test Accuracy:{best_test_accuracy:.3f}% | '
                             f'Test AUC:{best_test_result[0]:.4f} | '
                             f'Test Sen:{best_test_result[-1]:.4f} | '
                             f'Test Spe:{best_test_result[-2]:.4f}')
            # Restore best model
            self.model.load_state_dict(best_model_state)

        if self.save_learnable_graph:
            self.generate_save_learnable_matrix()
        self.save_result(training_process)
