import hashlib
import numpy as np
import pytest
from tools.prepare_mwgbgt_dataset import prepare


def test_qc_removes_invalid_windows_and_conflicts_and_keeps_metadata(tmp_path):
    ts = np.random.default_rng(8).normal(size=(8, 4, 40)).astype(np.float32)
    ts[1, 0] = 0
    ts[2, 1, :20] = 1  # Variable overall, constant inside the first window.
    ts[3] = ts[0]      # Same-label duplicate.
    ts[5] = ts[4]      # Conflicting labels: remove both records.
    ts[6, 0, 0] = np.nan
    path = tmp_path / 'input.npy'
    output = tmp_path / 'clean.npy'
    np.save(path, {'timeseires': ts, 'label': np.array([0, 0, 0, 0, 0, 1, 1, 1]),
                   'site': np.arange(8)})
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    report = prepare(path, output)
    assert report['retained_records'] == 2
    result = np.load(output, allow_pickle=True).item()
    np.testing.assert_array_equal(result['source_row_index'], [0, 7])
    np.testing.assert_array_equal(result['site'], [0, 7])
    np.testing.assert_array_equal(result['timeseires'], ts[[0, 7]])
    assert np.isfinite(result['corr']).all()
    assert (tmp_path / 'clean.audit.csv').is_file()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    with pytest.raises(FileExistsError):
        prepare(path, output)
    with pytest.raises(FileExistsError):
        prepare(path, path)
