"""Local CPU timing of real ABIDE inference, not a classification experiment."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf
from alter.models.MWGBGT import MWGBGT


def main():
    torch.manual_seed(0)
    raw = np.load('alter/abide.npy', allow_pickle=True).item()['timeseires']
    x = torch.from_numpy(((raw[:16]-raw.mean())/raw.std()).astype(np.float32))
    del raw
    model = MWGBGT(OmegaConf.create({'dataset': {'node_sz': 200, 'num_classes': 2},
                                    'model': {'cpu_threads': 4, 'encoder_batch_size': 16}})).eval()
    records = model.prepare_cached(x)
    model.scaler.fit(torch.cat([w['q'] for r in records for w in r if w['valid_nodes'].any()]))
    with torch.no_grad():
        expected = model.forward_prepared_sequential(records)
        actual = model.forward_prepared(records)
        torch.testing.assert_close(actual['logits'], expected['logits'], atol=1e-5, rtol=1e-4)
        elapsed = {}
        for name, run in (
            ('sequential_recompute', lambda: model.forward_prepared_sequential(model.prepare(x))),
            ('batched_cached', lambda: model.forward_prepared(model.prepare_cached(x)))):
            started = time.perf_counter()
            for _ in range(3):
                run()
            elapsed[name] = (time.perf_counter()-started)/3
    report = {'device': 'cpu', 'threads': 4, 'records': 16, 'windows_per_record': 3,
              'seconds_per_batch': elapsed, 'speedup': elapsed['sequential_recompute']/elapsed['batched_cached'],
              'max_logit_error': float((actual['logits']-expected['logits']).abs().max()),
              'note': 'Warm-cache inference timing only; does not measure first initialization or GPU training'}
    directory = Path('output/mwgbgt_performance')
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'benchmark.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
