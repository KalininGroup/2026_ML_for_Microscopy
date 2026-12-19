"""Summarize the full transfer benchmark, with paired errors across seeds."""
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np

def report(path):
    groups = defaultdict(dict)
    with path.open() as f:
        for r in csv.DictReader(f):
            key = (r['dataset'], r['condition'], r['method'])
            seed = int(r['seed'])
            assert seed not in groups[key]
            groups[key][seed] = r
    for (name, condition, method), rows in groups.items():
        base = groups[name, condition, 'plain' if name.startswith('PTO') else 'original']
        assert base.keys() == rows.keys()
        def col(k):
            return np.array([float(r[k] or 0) for r in rows.values()])
        err = col('relative_rmse')
        delta = err - np.array([float(base[i]['relative_rmse']) for i in rows])
        delay = [int(r['alarm']) - int(r['onset']) for r in rows.values() if r['alarm'] and r['onset']]
        print(name, condition, method, len(err), 'RMSE %.4f, paired change %+.4f ± %.4f SE' %
              (err.mean(), delta.mean(), delta.std(ddof=1)/np.sqrt(len(delta)) if len(err)>1 else float('nan')),
              'wins', (delta<0).sum(), 'alarms', (col('alarm')>0).sum(), 'median delay', np.median(delay) if delay else '-',
              'totals', *(k+'='+str(int(col(k).sum())) for k in
                          ('ref','caught','injected','clean_reject','quarantine','weak_kept','weak_novel','retained')))
if __name__ == '__main__':
    report(Path(__file__).resolve().parents[1] / 'results' / 'transfer.csv')
