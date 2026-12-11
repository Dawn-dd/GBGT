"""Integration checks using the original dataset/model/training factories."""
import logging
from pathlib import Path
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from alter.dataset import dataset_factory
from alter.models import model_factory
from alter.models.MWGBGT import MWGBGT
from alter.models.MWGBGT.windows import pearson, window_bounds

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[1]


def config(tmp_path, name="abide", nodes=12, classes=2):
    return OmegaConf.create({
        "device": "cpu", "seed": 42,
        "dataset": {"name": name, "path": str(tmp_path / "data.npy"),
                    "node_sz": nodes, "num_classes": classes, "stratified": True,
                    "train_set": .7, "val_set": .1, "batch_size": 8, "drop_last": True},
        "model": {"name": "MWGBGT", "dyn_min_granule_size": 2, "dec_loss_weight": 1.},
        "datasz": {"percentage": 1.}, "training": {"name": "Train", "epochs": 1},
        "preprocess": {"continus": False}, "log_path": str(tmp_path),
        "unique_id": "result", "save_learnable_graph": False,
    })


def write_input(cfg, series, labels):
    corr = np.stack([np.corrcoef(x) for x in series]).astype(np.float32)
    stored = series if cfg.dataset.name == "abide" else series.transpose(0, 2, 1)
    np.save(cfg.dataset.path, {"timeseires": stored, "corr": corr, "adj": corr,
                              "label": labels, "site": labels})


def sample_data():
    return np.random.default_rng(23).normal(size=(40, 12, 40)).astype(np.float32), np.arange(40) % 2


@pytest.mark.parametrize("stratified", [True, False])
def test_original_dataset_split_sizes_and_disjointness(tmp_path, stratified):
    cfg = config(tmp_path)
    cfg.dataset.stratified = stratified
    write_input(cfg, *sample_data())
    loaders = dataset_factory(cfg)
    assert [len(x.dataset) for x in loaders] == [28, 4, 8]
    ids = [{int(row[3]) for row in x.dataset} for x in loaders]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])


def test_registered_model_contract_stats_gradients_and_reload(tmp_path):
    cfg = config(tmp_path)
    write_input(cfg, *sample_data())
    train, val, _ = dataset_factory(cfg)
    model = model_factory(cfg)
    assert isinstance(model, MWGBGT)
    with pytest.raises(RuntimeError, match="training"):
        model(*next(iter(train))[:2])
    model.fit_training_data(train)
    qs = []
    for x, _, _, _ in train.dataset:
        qs.extend(w["q"] for w in model.prepare([x])[0])
    torch.testing.assert_close(model.scaler.mean, torch.cat(qs).mean(0))
    x, fc, labels, ids = next(iter(train))
    logits, weights, aux = model(x, fc, sample_ids=ids)
    torch.testing.assert_close(weights.sum(1), torch.ones(len(x)))
    loss = torch.nn.functional.cross_entropy(logits, labels.float(), reduction="sum") + model.loss(aux)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.fusion.q_map.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters())
    model.eval()
    mean = model.scaler.mean.clone()
    with torch.no_grad():
        expected = model(x, fc)[0]
        torch.testing.assert_close(expected, model(x, torch.zeros_like(fc), sample_ids=ids+1000)[0])
        model(*next(iter(val))[:2])
    torch.testing.assert_close(model.scaler.mean, mean)
    path = tmp_path / "model.pt"
    torch.save(model.state_dict(), path)
    other = model_factory(cfg).eval()
    other.load_state_dict(torch.load(path, weights_only=True))
    with torch.no_grad():
        torch.testing.assert_close(other(x, fc)[0], expected)


def test_original_training_factory_full_epoch(tmp_path):
    import wandb
    from alter.training import training_factory
    from alter.components import optimizers_factory, lr_scheduler_factory
    cfg = config(tmp_path)
    cfg.preprocess.continus = True
    write_input(cfg, *sample_data())
    loaders = dataset_factory(cfg)
    model = model_factory(cfg)
    opt_cfg = OmegaConf.load(ROOT / "alter/conf/optimizer/adam.yaml")
    optimizers = optimizers_factory(model, opt_cfg)
    schedulers = lr_scheduler_factory(opt_cfg, cfg)
    with wandb.init(mode="disabled"):
        trainer = training_factory(cfg, model, optimizers, schedulers, loaders, logging.getLogger("test"))
        assert model.scaler.fitted
        trainer.train()
    assert (tmp_path / "result/model.pt").is_file()
    assert (tmp_path / "result/training_process.npy").is_file()
    assert all(torch.isfinite(p).all() for p in model.parameters())


@pytest.mark.parametrize("name,file,classes", [("abide", "abide", 2), ("adhd", "ADHD", 2),
                                               ("adni", "ADNI_Multiclass", 4)])
def test_real_data_original_loader_and_optimizer(tmp_path, name, file, classes):
    path = ROOT / "MW-GBGT/data/prepared_v1" / (file + ".npz")
    if not path.exists():
        pytest.skip("Local quality-controlled real data are not distributed with source")
    with np.load(path, allow_pickle=False) as data:
        series = data["timeseries"]
        labels = data["label"]
        chosen = np.concatenate([np.flatnonzero(labels == c)[:40//classes] for c in range(classes)])
        series, labels = series[chosen], labels[chosen]
    cfg = config(tmp_path, name, series.shape[1], classes)
    write_input(cfg, series, labels)
    train, _, _ = dataset_factory(cfg)
    model = model_factory(cfg)
    model.fit_training_data(train)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    x, fc, y, ids = next(iter(train))
    logits, weights, aux = model(x, fc, sample_ids=ids)
    assert logits.shape == (len(x), classes)
    loss = torch.nn.functional.cross_entropy(logits, y.float()) + model.loss(aux)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    optimizer.step()
    assert torch.isfinite(loss)
    assert weights.shape == (len(x), 3)


def test_windows_and_input_guards(tmp_path):
    assert window_bounds(100) == [(0, 50), (25, 75), (50, 100)]
    x = torch.randn(1, 12, 50)
    np.testing.assert_allclose(pearson(x)[0], np.corrcoef(x[0]), atol=1e-6)
    with pytest.raises(ValueError, match="Constant"):
        pearson(torch.ones_like(x))
    model = model_factory(config(tmp_path))
    with pytest.raises(ValueError, match="Ambiguous"):
        model._series(torch.randn(2, 12, 12))
    torch.testing.assert_close(model._series(x.transpose(1, 2)), x)
