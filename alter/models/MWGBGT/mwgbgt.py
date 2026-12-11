"""MWGBGT with the same forward/loss contract as the original GBGT."""
import torch
import logging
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
        super().__init__(effective, fusion=m.get("fusion", "structure"),
                         ratio=m.get("window_ratio", .5), count=m.get("windows", 3),
                         fixed_granules=m.get("fixed_granules", False),
                         full_series=m.get("full_series", False),
                         structure_indices=m.get("structure_indices", [0, 1, 2]))
        self.nodes = nodes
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
    def fit_training_data(self, train_loader):
        """Fit q statistics on every training record, before mixup, without drop_last.

        Called by the existing Train class. Never reads validation/test loaders.
        Only small three-component statistics are retained, not the graphs.
        """
        if self.fusion.mode != "structure":
            return
        loader = DataLoader(train_loader.dataset, batch_size=train_loader.batch_size or 1,
                            shuffle=False, drop_last=False, num_workers=0)
        qs = []
        records_seen = affected = empty_windows = 0
        for time_series, _node_feature, _label, _sample_ids in loader:
            records = self.prepare(self._series(time_series))
            for record in records:
                records_seen += 1
                affected += int(any(not w['valid_nodes'].all() for w in record))
                for w in record:
                    if w['valid_nodes'].any():
                        qs.append(w['q'])
                    else:
                        empty_windows += 1
        if not records_seen:
            raise ValueError("Cannot fit structure statistics on an empty training set")
        if not qs:
            qs = [self.scaler.mean.new_zeros((1, 3))]
        logging.getLogger(__name__).info(
            'MWGBGT training records=%s, records with masked ROI=%s, empty windows=%s; no records removed',
            records_seen, affected, empty_windows)
        self.scaler.fit(torch.cat(qs))

    def forward(self, time_series, node_feature, sample_ids=None, return_features=False):
        # node_feature is the full-series FC supplied by the existing loader.
        # Recompute each window's FC from its own time points instead.
        if node_feature.shape != (len(time_series), self.nodes, self.nodes):
            raise ValueError("Expected node_feature with shape [batch, ROI, ROI]")
        output = self.forward_prepared(self.prepare(self._series(time_series)))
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
