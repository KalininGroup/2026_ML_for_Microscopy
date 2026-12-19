"""Two trivial row inpainters for task 1.2. usage: inpaint12.py <scarred_dir> <out_root>"""
import sys, csv, time
from pathlib import Path
import numpy as np, tifffile
from PIL import Image

def load(p):
    p = Path(p)
    return tifffile.imread(p) if p.suffix.lower() in ('.tif', '.tiff') else np.asarray(Image.open(p))

def fill(img, mask, how):
    out = img.astype(np.float64).copy()
    rows = np.arange(img.shape[0])
    chans = [out] if out.ndim == 2 else [out[..., c] for c in range(out.shape[-1])]
    for ch in chans:
        for x in range(ch.shape[1]):
            miss = mask[:, x]
            if not miss.any() or miss.all():
                if miss.all(): ch[:, x] = 0.0
                continue
            good = rows[~miss]
            if how == 'linear':
                ch[miss, x] = np.interp(rows[miss], good, ch[good, x])
            else:  # nearest scanned line
                idx = np.abs(rows[miss][:, None] - good[None, :]).argmin(1)
                ch[miss, x] = ch[good[idx], x]
    return out

scar, root = Path(sys.argv[1]), Path(sys.argv[2])
t0 = time.time(); n = 0
for row in csv.DictReader(open(scar / 'manifest.csv')):
    img = load(scar / row['output'])
    mask = load(scar / row['mask'])
    if mask.ndim == 3: mask = mask[..., 0]
    mask = mask > 127
    for how in ('nearest', 'linear'):
        d = root / how; d.mkdir(parents=True, exist_ok=True)
        np.save(d / (Path(row['output']).stem + '.npy'), fill(img, mask, how).astype(np.float32))
    n += 1
print(f'inpainted {n} images x 2 methods in {time.time()-t0:.2f}s')
