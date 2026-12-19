"""Stage 3 driver. Usage: run_integrate.py RAW_DIR spots.pkl index.pkl out.pkl [nproc]"""
import sys, os, pickle
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asprec import integrate as IN, index as IX, geometry as G, spots as SP

RAW = sys.argv[1]
_HG = G.lattice_points(1.25)
PRED_ROD = IN.PRED_ROD


def work(args):
    o, beam, eg = args
    out = dict(frame=o['frame'], ok=False, n_spots=o.get('n_spots', 0))
    if not o['ok']:
        out['reason'] = o['reason']; return out
    sol = IN.final_geometry(o['U'], o['xy'], o['spots'][:, 2], e_global=eg)
    if sol is None:
        out['reason'] = 'fewer_than_5_position_matches'; return out
    # chance expectation for the in-band match count at a random orientation
    qn = np.linalg.norm(o['xy'], axis=1) * G.CAL
    vol = 1.0 / abs(np.linalg.det(IX.B))
    p = vol * 2 * (IX.PHI * qn + IN.ROD) * np.pi * (2.0 * G.CAL) ** 2
    out.update(ok=True, beam=beam, chance_mu=float(p.sum()), n_cand=o['diag']['n_cand'],
               stage2_match=o['n_match'], stage2_runner_up=o['runner_up'], **sol)
    out['spots'] = o['spots']; out['xy'] = o['xy']
    out['refl'] = IN.integrate_frame(os.path.join(RAW, o['frame']), beam, sol, hg=_HG, rod=PRED_ROD)
    return out


if __name__ == '__main__':
    sp = {r['frame']: r for r in pickle.load(open(sys.argv[2], 'rb'))}
    idx = pickle.load(open(sys.argv[3], 'rb'))
    n = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    eg = tuple(float(x) for x in sys.argv[6].split(',')) if len(sys.argv) > 6 else (0.0, 0.0)
    jobs = [(o, sp[o['frame']].get('beam'), eg) for o in idx]
    with Pool(n) as p:
        out = p.map(work, jobs, chunksize=2)
    pickle.dump(out, open(sys.argv[4], 'wb'))
    ok = [o for o in out if o['ok']]
    nb = np.array([o['n_inband'] for o in ok])
    print('frames with final geometry', len(ok), 'of', len(out))
    print('n_inband pct', np.percentile(nb, [5, 25, 50, 75, 95]))
    print('rms px median', np.median([o['rms_px'] for o in ok]))
    e = np.array([o['strain'] for o in ok if o['n_pos'] >= 20])
    print('strain mean', e.mean(0), 'sd', e.std(0), 'n', len(e))
    print('reflections integrated', sum(len(o['refl']) for o in ok))
