from pathlib import Path
import json
from types import SimpleNamespace
import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest

from tools.run_mwgbgt_comparison import command, best_validation_row, aggregate
from tools import run_mwgbgt_comparison as runner


@pytest.mark.parametrize('variant,key,value', [('mean', 'fusion', 'mean'),
                                             ('full', 'full_series', True),
                                             ('dec16', 'dec_hidden_size', 16),
                                             ('norm', 'window_layer_norm', True),
                                             ('long_window', 'window_ratio', .7)])
def test_comparison_changes_only_declared_factor(variant, key, value):
    with initialize_config_dir(version_base=None, config_dir=str(Path('alter/conf').resolve())):
        baseline = compose(config_name='config', overrides=['model=mwgbgt'])
        overrides = command(variant, 0, Path('/tmp/data with spaces.npy'), Path('/tmp/results'))[3:]
        cfg = compose(config_name='config', overrides=overrides)
    expected = OmegaConf.to_container(baseline.model)
    expected[key] = value
    assert OmegaConf.to_container(cfg.model) == expected
    assert cfg.dataset.drop_last is False
    assert cfg.preprocess.continus is False
    assert cfg.seed == 0 and cfg.repeat_time == 1
    assert Path(cfg.dataset.path) == Path('/tmp/data with spaces.npy')


def test_selection_ignores_test_metrics_and_uses_first_tie():
    history = [dict(Epoch=0, **{'Val AUC': .7, 'Val Loss': .6, 'Test AUC': .99}),
               dict(Epoch=1, **{'Val AUC': .8, 'Val Loss': .5, 'Test AUC': .4}),
               dict(Epoch=2, **{'Val AUC': .8, 'Val Loss': .4, 'Test AUC': .95})]
    assert best_validation_row(history) == {'best_epoch': 1, 'val_auc': .8, 'val_loss': .5}
    assert aggregate([{'variant': 'baseline', 'val_auc': .8}])[0]['val_auc_std'] is None
    grouped = aggregate([{'variant': 'baseline', 'val_auc': .7},
                         {'variant': 'baseline', 'val_auc': .9}])[0]
    assert grouped['val_auc_mean'] == pytest.approx(.8)
    assert grouped['val_auc_std'] == pytest.approx(.141421356)


def test_default_command_preserves_abide_path():
    argv = command('baseline', 1, None, Path('/tmp/results'))
    assert not any(x.startswith('dataset.path=') for x in argv)
    with initialize_config_dir(version_base=None, config_dir=str(Path('alter/conf').resolve())):
        original = compose(config_name='config', overrides=['model=mwgbgt', 'dataset=ABIDE'])
        cfg = compose(config_name='config', overrides=argv[3:])
    assert cfg.dataset.path == original.dataset.path


def test_grouped_comparison_keeps_original_path_and_all_batches():
    argv = command('norm', 2, None, Path('/tmp/results'), grouped=True)
    with initialize_config_dir(version_base=None, config_dir=str(Path('alter/conf').resolve())):
        cfg = compose(config_name='config', overrides=argv[3:])
        original = compose(config_name='config', overrides=['dataset=ABIDE'])
    assert cfg.dataset.path == original.dataset.path
    assert cfg.dataset.group_exact_duplicates and not cfg.dataset.drop_last
    assert cfg.model.window_layer_norm


def test_default_preview_does_not_inject_dataset_path(monkeypatch, capsys):
    monkeypatch.setattr('sys.argv', ['runner', '--variants', 'baseline', '--seeds', '1', '2'])
    runner.main()
    jobs = json.loads(capsys.readouterr().out)
    assert [job['seed'] for job in jobs] == [1, 2]
    assert all(not any(arg.startswith('dataset.path=') for arg in job['argv']) for job in jobs)


@pytest.mark.parametrize('fail', [False, True])
def test_runner_writes_separate_artifacts_and_stops_on_failure(tmp_path, monkeypatch, fail):
    dataset = tmp_path / 'data.npy'
    dataset.touch()
    output = tmp_path / 'results'
    monkeypatch.setattr('sys.argv', ['runner', '--run', '--dataset', str(dataset),
                                   '--output', str(output), '--variants', 'baseline'])
    def fake_run(argv, **kwargs):
        if argv[0] == 'git':
            return SimpleNamespace(returncode=0, stdout='test-revision')
        assert kwargs['env']['WANDB_MODE'] == 'disabled'
        if fail:
            return SimpleNamespace(returncode=1)
        destination = Path(json.loads(next(x.split('=', 1)[1] for x in argv if x.startswith('log_path='))))
        saved = destination / 'timestamp'
        saved.mkdir()
        np.save(saved / 'training_process.npy', [
            {'Epoch': 0, 'Val AUC': .7, 'Val Loss': .6, 'Test AUC': .9},
            {'Epoch': 1, 'Val AUC': .8, 'Val Loss': .5, 'Test AUC': .4}])
        (saved / 'model.pt').touch()
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(runner.subprocess, 'run', fake_run)
    if fail:
        with pytest.raises(RuntimeError, match='Training failed'):
            runner.main()
        assert not list(output.rglob('validation_summary.csv'))
    else:
        runner.main()
        summary = next(output.rglob('validation_runs.csv')).read_text(encoding='utf-8')
        assert 'baseline,0,1,0.8,0.5,' in summary
        assert 'Test AUC' not in summary
        assert next(output.rglob('manifest.json')).is_file()
