"""P12 3.10: stream every gated scan once through the supplied row reader with the BaselineDetector,
and cache per-line causal features (computed from line y and line y-1 only) plus the baseline p_deg.
Labels are never read here. Output: out_p12/wear_feats/<scan_id>.npz
Usage (from active-b): PYTHONPATH=tip_work/code .venv/bin/python scripts/p12_wear_features.py train|val [workers]
"""
import json, sys, os
from pathlib import Path
from multiprocessing import Pool
import numpy as np

ROOT = Path('tip_work/data/gated')
OUT = Path('out_p12/wear_feats')


def line_feats(y, a, b, prev):
    from evaluation.baseline import combine_channels
    z, sigma = combine_channels(a, b)
    z = z - np.median(z)
    d1 = np.diff(z)
    d2 = np.diff(z, 2)
    ad = np.abs(d1)
    f = [sigma,                                   # trace/retrace noise
         float(np.percentile(ad, 99)),            # steepest slopes (cone/flank)
         float(np.percentile(-d2, 99.5)),         # sharpest tops (apex curvature)
         float(np.std(d2) / (np.std(d1) + 1e-9)),  # high-frequency content ratio
         float(np.percentile(z, 99) - np.percentile(z, 50))]  # feature height
    # double tip: secondary autocorrelation peak of the slope profile at lags 3..80
    g = d1 - d1.mean()
    ac = np.correlate(g, g, 'full')[g.size - 1:] / (np.dot(g, g) + 1e-12)
    f.append(float(ac[3:80].max()))
    # line-to-line similarity
    if prev is not None:
        p = np.diff(prev); p = p - p.mean()
        f.append(float(np.dot(g, p) / (np.linalg.norm(g) * np.linalg.norm(p) + 1e-12)))
    else:
        f.append(np.nan)
    return np.array(f), z


def one(args):
    split, entry = args
    from evaluation import baseline, row_container
    out = OUT / f"{entry['scan_id']}.npz"
    if out.exists():
        return entry['scan_id']
    feats, p = [], []
    with row_container.open_rows(ROOT / split / entry['file'], entry) as stream:
        det = baseline.BaselineDetector(stream.info)
        prev = None
        for _ in range(stream.shape[0]):
            y, a, b = stream.next_line()
            pd, cp = det.step(y, a, b)
            stream.submit(y, (pd, cp))
            f, prev = line_feats(y, a, b, prev)
            feats.append(f); p.append(pd)
    np.savez_compressed(out, feats=np.array(feats), logr=np.array(det.log_radius),
                        rise=np.array(det.rise), p=np.array(p), pixel=stream.info['pixel_size_nm'])
    return entry['scan_id']


if __name__ == '__main__':
    split = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    OUT.mkdir(parents=True, exist_ok=True)
    entries = json.loads((ROOT / split / 'manifest.json').read_text())
    with Pool(workers) as pool:
        for i, s in enumerate(pool.imap_unordered(one, [(split, e) for e in entries])):
            print(i, s, flush=True)
