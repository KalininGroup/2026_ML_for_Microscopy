"""Reconstruct a scar.py output folder with one method, calibrate its uncertainty by split-conformal
scaling on the 60 calibration images (same mask recipe, never the test images), and write
<out>/recon/*.npy and <out>/std/*.npy for evaluate.py --uncertainty.

usage (repo root):
  .venv-shared/bin/python recon-a/fill12/run12.py --method unet --scar recon-a/run12/scar25 \
      --spec "random_rows:fraction=0.25" --out recon-a/run12/m_unet25
methods: linear (no uncertainty: std from calibrated constant), kalman, unet
"""
import argparse, csv, json, time
from pathlib import Path
import numpy as np, torch
from common import split, channels, read_image, linear_fill, cli_mask, ROOT, UNet, predict
from kalman12 import kalman_fill, bridge_fill
import sys
sys.path.insert(0, str(ROOT / 'kit12m'))
from scar import parse_spec  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--method', required=True)
ap.add_argument('--scar', required=True)
ap.add_argument('--spec', required=True, help='same -m string given to scar.py')
ap.add_argument('--label', default=None, help='scar.py label (default: mask type name)')
ap.add_argument('--out', required=True)
ap.add_argument('--ckpt', default=str(ROOT / 'fill12' / 'ckpt' / 'unet12.pt'))
ap.add_argument('--alpha', type=float, default=0.10)
a = ap.parse_args()

dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
net = None
if a.method == 'unet':
    net = UNet().to(dev); net.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=True)['state']); net.eval()


def recon2d(x, miss):
    if a.method == 'linear':
        return linear_fill(np.where(miss, 0, x), miss), np.where(miss, 1.0, 0.0) * (np.std(x[~miss]) + 1e-9)
    if a.method == 'kalman':
        r, s, _, _ = kalman_fill(x, miss)
        return r, s
    if a.method == 'bridge':
        return bridge_fill(x, miss)
    if a.method == 'unet':
        return predict(net, x, miss, dev)
    raise ValueError(a.method)


def recon(img, miss):
    outs = [recon2d(c, miss) for c in channels(img)]
    if len(outs) == 1:
        return outs[0]
    return np.stack([o[0] for o in outs], -1), np.stack([o[1] for o in outs], -1)


specs = [parse_spec(a.spec)]
label = a.label or specs[0][0]
# ---- calibration (split conformal on |err| / std over missing pixels of the 60 cal images)
_, cal, _ = split()
ratios = []
t0 = time.time()
for p in cal:
    img = read_image(p).astype(np.float64)
    miss = cli_mask(img.shape[:2], p.stem, specs, label, base=1)
    rec, sd = recon(np.where(np.broadcast_to(miss if img.ndim == 2 else miss[..., None], img.shape), np.nan, img), miss)
    e = np.abs(img - rec); s = sd
    if e.ndim == 3: e, s = e.mean(-1), s.mean(-1)
    ratios.append(e[miss] / np.maximum(s[miss], 1e-12))
ratios = np.concatenate(ratios)
n = ratios.size
qhat = np.quantile(ratios, min(1.0, np.ceil((n + 1) * (1 - a.alpha)) / n))
scale = qhat / 1.645                       # evaluate.py counts |err| <= 1.645 * std as covered
t_cal = time.time() - t0
print(f'calibration: {len(cal)} imgs, {n} px, q90 ratio {qhat:.3f} -> std scale {scale:.3f} ({t_cal:.1f}s)')

# ---- test
out = Path(a.out); (out / 'recon').mkdir(parents=True, exist_ok=True); (out / 'std').mkdir(parents=True, exist_ok=True)
scar = Path(a.scar)
t0 = time.time(); k = 0
for row in csv.DictReader(open(scar / 'manifest.csv')):
    img = read_image(scar / row['output']).astype(np.float64)
    m = read_image(scar / row['mask']); m = (m[..., 0] if m.ndim == 3 else m) > 127
    rec, sd = recon(img, m)
    stem = Path(row['output']).stem
    np.save(out / 'recon' / f'{stem}.npy', rec.astype(np.float64))
    np.save(out / 'std' / f'{stem}.npy', (sd * scale).astype(np.float64))
    k += 1
rt = time.time() - t0
json.dump({'method': a.method, 'spec': a.spec, 'std_scale': float(scale), 'q90_ratio': float(qhat),
           'n_cal_px': int(n), 'test_runtime_s': rt, 'n_test': k, 'cal_runtime_s': t_cal}, open(out / 'run.json', 'w'), indent=1)
print(f'{k} test images in {rt:.1f}s -> {out}')
