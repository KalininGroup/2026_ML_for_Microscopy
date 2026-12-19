"""Stage 1: spot finding on every raw frame. Usage: run_spots.py RAW_DIR OUT.npz [nproc]"""
import sys, glob, os, pickle
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asprec import spots

if __name__ == '__main__':
    raw, out = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    fs = sorted(glob.glob(os.path.join(raw, '*.tiff')))
    assert len(fs) == 664, len(fs)
    with Pool(n) as p:
        res = p.map(spots.find_spots, fs, chunksize=4)
    with open(out, 'wb') as f:
        pickle.dump(res, f)
    import numpy as np
    ns = np.array([len(r['spots']) if r.get('ok') else -1 for r in res])
    print('frames', len(res), 'not ok', (ns < 0).sum(), 'spots pct', np.percentile(ns, [0, 10, 25, 50, 75, 90, 100]))
