import random, sys, os, zlib, json
from pathlib import Path
import numpy as np
sys.path.insert(0, 'kit12m')
from scar import make_mask, read_image
from evaluate import compute_metrics
src = Path('data12/Images')
def lin(img, mask):
    out = img.astype(np.float64).copy(); rows=np.arange(img.shape[0])
    chans=[out] if out.ndim==2 else [out[...,c] for c in range(out.shape[-1])]
    for ch in chans:
        for x in range(ch.shape[1]):
            miss=mask[:,x]; good=rows[~miss]
            ch[miss,x]=np.interp(rows[miss],good,ch[good,x])
    return out
imgs = sorted(p for p in src.iterdir() if p.suffix.lower() in ('.png','.tif','.tiff'))
ps = {}
for p in imgs:
    img = read_image(p)
    seed = (zlib.crc32(f"{p.stem}|random_rows|0".encode())) % (2**32)
    rng = np.random.default_rng(seed)
    m = make_mask(img.shape[:2], [("random_rows",{"fraction":0.25})], seed=int(rng.integers(2**32)))
    ps[p.name] = compute_metrics(img, lin(img,m), m)['PSNR']
json.dump(ps, open('fill12/psnr_lin25_all.json','w'))
print('all 590 mean', np.mean(list(ps.values())))
allf = sorted(os.listdir(src))
cands = {'imgs_sorted':[p.name for p in imgs], 'all592_sorted':allf, 'listdir':[n for n in os.listdir(src) if n in ps]}
for k, files in cands.items():
    for mode in ('sample','shuffle'):
        random.seed(0)
        if mode=='sample': pick=random.sample(files,24)
        else: f=list(files); random.shuffle(f); pick=f[:24]
        pick=[n for n in pick if n in ps]
        print(k, mode, len(pick), round(np.mean([ps[n] for n in pick]),2))
