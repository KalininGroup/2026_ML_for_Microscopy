"""Inventory of the 37 unlabelled TEM images (metadata + statistics only).
Usability rule was fixed before any statistic was looked at. TEST images 39/44/46
are read by code only, for the duplicate check (G3); never displayed or summarised."""
import csv, glob, hashlib, json, re, sys, time
import h5py, numpy as np
from scipy import ndimage as ndi

SEED = 0; np.random.seed(SEED)
D = 'data/NOMAD/TEM_nxs_files'
OUT = 'results/unlabelled'
TRAIN = [11, 17, 26, 28, 38]; TEST = [39, 44, 46]
G = 'entry1/measurement/event1/image1/image_2d/'
PX_RANGE = (3.38, 5.51); PX_TOL = 0.01
MEAN_PAD = 20; STD_PAD = 0.25; SHARP_FRAC = 0.5; SAT_MAX = 0.05; FLAT_MAX = 0.30
REF_PX = 5.51

def load(path):
    with h5py.File(path, 'r') as f:
        img = f[G + 'real'][()]
        ai, aj = f[G + 'axis_i'][()], f[G + 'axis_j'][()]
        unit = f[G + 'axis_i'].attrs['units']
    assert (unit.decode() if isinstance(unit, bytes) else unit) == 'nm'
    return img, float(np.mean(np.diff(aj))), float(np.mean(np.diff(ai)))

def resample(img, px, target):
    z = px / target
    x = img.astype(np.float32)
    if z < 1:
        x = ndi.gaussian_filter(x, 0.5 * (1 / z - 1))
    return ndi.zoom(x, z, order=1)

def stats(img, px):
    x = img.astype(np.float32)
    r = resample(img, px, REF_PX)
    # contrast-independent sharpness on a common 5.51 nm grid
    sharp = float(ndi.gaussian_laplace(r, 1.0).var() / max(r.var(), 1e-6))
    h, w = x.shape
    b = x[:h // 64 * 64, :w // 64 * 64].reshape(h // 64, 64, w // 64, 64)
    flat = float((b.std(axis=(1, 3)) < 8).mean())
    sat = float(((img == 0) | (img == 255)).mean())
    return dict(mean=float(x.mean()), std=float(x.std()), sharpness=sharp,
                saturated_frac=sat, flat_block_frac=flat)

t0 = time.time()
print('start', time.strftime('%F %T'), 'seed', SEED, 'args', sys.argv[1:])
files = {}
for p in glob.glob(D + '/Os80_IIb_*.nxs'):
    m = re.search(r'IIb_(\d+)\.nxs$', p)
    if m: files[int(m.group(1))] = p
masked = {int(re.search(r'IIb_(\d+)_', p).group(1)) for p in glob.glob(D + '/*_Basall*.nxs')}
unl = sorted(set(files) - masked)
assert len(files) == 46 and len(masked) == 9 and len(unl) == 37

rows = {}
for n in unl + TRAIN:
    img, px, py = load(files[n])
    r = dict(n=n, file=files[n].split('/')[-1], px_nm=round(px, 3), px_y_nm=round(py, 3),
             height=img.shape[0], width=img.shape[1],
             fov_x_um=round(img.shape[1] * px / 1000, 3), fov_y_um=round(img.shape[0] * py / 1000, 3))
    r.update(stats(img, px)); rows[n] = r

tr = [rows[n] for n in TRAIN]
lim = dict(mean=(min(r['mean'] for r in tr) - MEAN_PAD, max(r['mean'] for r in tr) + MEAN_PAD),
           std=((1 - STD_PAD) * min(r['std'] for r in tr), (1 + STD_PAD) * max(r['std'] for r in tr)),
           sharp_min=SHARP_FRAC * min(r['sharpness'] for r in tr))
for n in unl:
    r = rows[n]; why = []
    if not PX_RANGE[0] - PX_TOL <= r['px_nm'] <= PX_RANGE[1] + PX_TOL: why.append('pixel_size')
    if not lim['mean'][0] <= r['mean'] <= lim['mean'][1]: why.append('brightness')
    if not lim['std'][0] <= r['std'] <= lim['std'][1]: why.append('contrast')
    if r['sharpness'] < lim['sharp_min']: why.append('blurry')
    if r['saturated_frac'] > SAT_MAX: why.append('saturated')
    if r['flat_block_frac'] > FLAT_MAX: why.append('mostly_flat')
    r['usable'] = int(not why); r['fail_reasons'] = ';'.join(why)

cols = ['file', 'px_nm', 'px_y_nm', 'height', 'width', 'fov_x_um', 'fov_y_um', 'mean', 'std',
        'sharpness', 'saturated_frac', 'flat_block_frac', 'usable', 'fail_reasons']
with open(OUT + '/inventory.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, cols, extrasaction='ignore'); w.writeheader()
    for n in sorted(unl, key=lambda n: (rows[n]['px_nm'], n)):
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[n].items()})
json.dump(dict(rows=rows, unlabelled=unl, limits=lim), open(OUT + '/stats.json', 'w'), indent=1)

groups = {}
for n in unl: groups.setdefault(rows[n]['px_nm'], []).append(n)
for px, ns in sorted(groups.items()):
    print(px, 'n=', len(ns), 'usable=', sum(rows[n]['usable'] for n in ns), ns)
print('shapes', sorted({(rows[n]['height'], rows[n]['width']) for n in unl}))
print('limits', {k: np.round(v, 4).tolist() for k, v in lim.items()})
for n in TRAIN:
    print('TRAIN', n, rows[n]['px_nm'], {k: round(rows[n][k], 3) for k in ('mean', 'std', 'sharpness')})
print('fails', {n: rows[n]['fail_reasons'] for n in unl if not rows[n]['usable']})
print('end', time.strftime('%F %T'), round(time.time() - t0, 1), 's')
