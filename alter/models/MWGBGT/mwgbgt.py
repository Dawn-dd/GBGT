"""MWGBGT with the same forward/loss contract as the original GBGT."""
import torch
import logging
import hashlib
import time
from collections import OrderedDict
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from .model import MWGBGT as MultiWindowEncoder, make_config


class MWGBGT(MultiWindowEncoder):
    def __init__(self, config):
        nodes = int(config.dataset.node_sz)
        classes = int(config.dataset.get("num_classes", 2))
        # Dimension-dependent defaults work for ABIDE, ADHD and ADNI.
        effective = OmegaConf.merge(make_config(nodes, classes), config)
        m = effective.model
        # Preserve the old 16-record objective scale while making CE/DEC balance
        # independent of actual batch length (including the final short batch).
        self.loss_reference_batch_size = int(m.get('loss_reference_batch_size', 16))
        if self.loss_reference_batch_size < 1:
            raise ValueError('loss_reference_batch_size must be positive')
        super().__init__(effective, fusion=m.get("fusion", "structure"),
                         ratio=m.get("window_ratio", .5), count=m.get("windows", 3),
                         fixed_granules=m.get("fixed_granules", False),
                         full_series=m.get("full_series", False),
                         structure_indices=m.get("structure_indices", [0, 1, 2]))
        self.nodes = nodes
        self.cache_capacity = int(m.get('cache_records', 2048))
        self.cpu_threads = int(m.get('cpu_threads', 4))
        if self.cache_capacity < 0 or self.cpu_threads < 1:
            raise ValueError('Invalid cache_records or cpu_threads')
        torch.set_num_threads(self.cpu_threads)
        self._prepared_cache = OrderedDict()
        self.mixup_enabled = bool(config.get('preprocess', {}).get('continus', False))
        self.input_layout = m.get("input_layout", "auto")
        if self.input_layout not in ("auto", "BNT", "BTN"):
            raise ValueError("input_layout must be auto, BNT or BTN")

    def _series(self, time_series):
        if time_series.ndim != 3 or not len(time_series):
            raise ValueError("Expected a nonempty three-dimensional time-series batch")
        layout = self.input_layout
        if layout == "auto":
            axes = [axis for axis in (1, 2) if time_series.shape[axis] == self.nodes]
            if len(axes) != 1:
                raise ValueError("Ambiguous or missing ROI axis; set model.input_layout explicitly")
            layout = "BNT" if axes[0] == 1 else "BTN"
        series = time_series if layout == "BNT" else time_series.transpose(1, 2)
        if series.shape[1] != self.nodes:
            raise ValueError("Time-series ROI count does not match dataset.node_sz")
        return series

    @torch.no_grad()
    def prepare_cached(self, series, allow_cache=True):
        if not allow_cache or self.cache_capacity == 0:
            return self.prepare(series)
        records = []
        for ts in series:
            # Content identity prevents stale partitions for mixup/changed inputs,
            # even if a caller reuses sample_ids. No labels enter cache keys.
            raw = ts.detach().to(device='cpu', dtype=torch.float32).contiguous()
            key = (tuple(raw.shape), hashlib.sha256(raw.numpy().tobytes()).digest(),
                   self.ratio, self.count, self.fixed_granules, self.constant_roi_policy)
            if key not in self._prepared_cache:
                record = self.prepare([raw])[0]
                self._prepared_cache[key] = [{k: v.detach().cpu().clone() if torch.is_tensor(v) else v
                                             for k, v in w.items()} for w in record]
                if len(self._prepared_cache) > self.cache_capacity:
                    self._prepared_cache.popitem(last=False)
            self._prepared_cache.move_to_end(key)
            records.append(self._prepared_cache[key])
        return records

    @torch.no_grad()
    def fit_training_data(self, train_loader):
        """Fit q statistics on every training record, before mixup, without drop_last.

        Called by the existing Train class. Never reads validation/test loaders.
        The CPU cache retains deterministic preprocessing for reuse across epochs.
        """
        if self.fusion.mode != "structure":
            return
        loader = DataLoader(train_loader.dataset, batch_size=train_loader.batch_size or 1,
                            shuffle=False, drop_last=False, num_workers=0)
        qs = []
        self._prepared_cache.clear()
        started = time.perf_counter()
        logger = logging.getLogger(__name__)
        logger.debug('MWGBGT preparing training windows on %s: 0/%s records', self.preparation_device, len(loader.dataset))
        last_log = started
        records_seen = affected = empty_windows = 0
        for time_series, _node_feature, _label, _sample_ids in loader:
            records = self.prepare_cached(self._series(time_series))
            for record in records:
                records_seen += 1
                affected += int(any(not w['valid_nodes'].all() for w in record))
                for w in record:
                    if w['valid_nodes'].any():
                        qs.append(w['q'])
                    else:
                        empty_windows += 1
            if time.perf_counter()-last_log >= 15 or records_seen == len(loader.dataset):
                logger.debug('MWGBGT preparation %s/%s records, %.1fs', records_seen, len(loader.dataset), time.perf_counter()-started)
                last_log = time.perf_counter()
        if not records_seen:
            raise ValueError("Cannot fit structure statistics on an empty training set")
        if not qs:
            qs = [self.scaler.mean.new_zeros((1, 3))]
        logging.getLogger(__name__).debug(
            'MWGBGT training records=%s, records with masked ROI=%s, empty windows=%s; no records removed',
            records_seen, affected, empty_windows)
        self.scaler.fit(torch.cat(qs))

    def forward(self, time_series, node_feature, sample_ids=None, return_features=False):
        # node_feature is the full-series FC supplied by the existing loader.
        # Recompute each window's FC from its own time points instead.
        if node_feature.shape != (len(time_series), self.nodes, self.nodes):
            raise ValueError("Expected node_feature with shape [batch, ROI, ROI]")
        records = self.prepare_cached(self._series(time_series),
                                      allow_cache=not (self.training and self.mixup_enabled))
        output = self.forward_prepared(records)
        if return_features:
            return output
        # Train takes tuple[0] as logits and tuple[-1] as auxiliary assignments.
        # A list keeps its truth-value well-defined, including batch_size > 1.
        weights = output["weights"]
        if weights is None:
            weights = output["logits"].new_empty((len(time_series), 0))
        return output["logits"], weights, [output["pooling_loss"]]

    def loss(self, auxiliary_losses):
        """Mean DEC loss over records/windows, already computed during forward."""
        if not auxiliary_losses:
            return next(self.parameters()).new_zeros(())
        return torch.stack(auxiliary_losses).mean()
