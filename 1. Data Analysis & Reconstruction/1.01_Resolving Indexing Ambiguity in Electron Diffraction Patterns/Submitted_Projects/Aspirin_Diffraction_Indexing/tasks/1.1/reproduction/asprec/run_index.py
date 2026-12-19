"""Stage 2: index every frame. Usage: run_index.py spots.pkl out.pkl [nproc] [zmin]"""
import sys, os, pickle
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asprec import index as IX, spots as SP

ZMIN = float(sys.argv[4]) if len(sys.argv) > 4 else 6.0


def work(r):
    out = dict(frame=r['frame'], ok=False)
    if not r.get('ok'):
        out['reason'] = r.get('reason', 'no_beam'); return out
    s = r['spots']
    s = s[(s[:, 8] > ZMIN) & (s[:, 2] > 0)]
    out['n_spots'] = len(s)
    if len(s) < 6:
        out['reason'] = 'fewer_than_6_spots'; return out
    if len(s) > 250:
        out['reason'] = 'more_than_250_peaks_not_a_spot_pattern'; return out
    xy = SP.unseam(s[:, :2]) - SP.unseam(np.array(r['beam']))
    sol, diag = IX.index_frame(xy, s[:, 2])
    out['diag'] = diag
    if sol is None:
        out['reason'] = 'no_orientation_candidate'; return out
    out.update(ok=True, xy=xy, spots=s, **sol)
    return out


if __name__ == '__main__':
    res = pickle.load(open(sys.argv[1], 'rb'))
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    with Pool(n) as p:
        out = p.map(work, res, chunksize=2)
    pickle.dump(out, open(sys.argv[2], 'wb'))
    ok = [o for o in out if o['ok']]
    nm = np.array([o['n_match'] for o in ok]); ru = np.array([o['runner_up'] for o in ok])
    print('indexed attempts', len(ok), 'of', len(out))
    print('n_match pct', np.percentile(nm, [5, 25, 50, 75, 95]))
    print('runner pct', np.percentile(ru, [5, 25, 50, 75, 95]))
    print('margin>=5', ((nm - ru) >= 5).sum(), 'margin>=3', ((nm - ru) >= 3).sum())
