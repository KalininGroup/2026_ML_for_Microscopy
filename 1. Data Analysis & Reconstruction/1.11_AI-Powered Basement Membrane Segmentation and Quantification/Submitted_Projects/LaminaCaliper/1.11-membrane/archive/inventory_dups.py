"""Duplicate / overlap check: 37 unlabelled vs TRAIN, TEST, 05 and each other.
SIFT keypoints + RANSAC similarity on a common 8 nm grid (so rotation, shift and
magnification changes are covered), plus exact pixel hash. TEST pixels are used
by code only; nothing is displayed or saved."""
import hashlib, itertools, json, sys, time
import numpy as np
from skimage.feature import SIFT, match_descriptors
from skimage.measure import ransac
from skimage.transform import SimilarityTransform, rotate
exec(open('1.11-membrane/inventory_unlabelled.py').read().split("t0 = time.time()")[0])
import glob, re
GRID = 8.0
files = {int(re.search(r'IIb_(\d+)\.nxs$', p).group(1)): p for p in glob.glob(D + '/Os80_IIb_*.nxs') if re.search(r'IIb_(\d+)\.nxs$', p)}
S = json.load(open(OUT + '/stats.json')); unl = S['unlabelled']

def features(img, px):
    r = np.clip(resample(img, px, GRID), 0, 255) / 255.0
    s = SIFT(upsampling=1)
    s.detect_and_extract(r)
    k, d = s.keypoints, s.descriptors
    if len(k) > 1500:
        i = np.sort(np.argsort(-s.sigmas, kind='stable')[:1500]); k, d = k[i], d[i]
    return k[:, ::-1], d

def match(a, b):
    m = match_descriptors(a[1], b[1], cross_check=True, max_ratio=0.8)
    if len(m) < 4: return 0, None
    model, inl = ransac((a[0][m[:, 0]], b[0][m[:, 1]]), SimilarityTransform, min_samples=3,
                        residual_threshold=3, max_trials=2000, rng=SEED)
    if inl is None or not model: return 0, None
    return int(inl.sum()), float(model.scale)

t0 = time.time(); print('start', time.strftime('%F %T'), 'seed', SEED, 'args', sys.argv[1:])
F, H = {}, {}
for n in sorted(files):
    img, px, _ = load(files[n]); F[n] = features(img, px); H[n] = hashlib.sha256(img.tobytes()).hexdigest()
exact = [(a, b) for a, b in itertools.combinations(sorted(files), 2) if H[a] == H[b]]
# positive control: a rotated, cropped, noisy copy of TRAIN images must be found
ctrl = {}
for n in TRAIN:
    img, px, _ = load(files[n])
    x = rotate(img.astype(float), 17, preserve_range=True)[500:1800, 500:1800]
    x = np.clip(x + np.random.normal(0, 10, x.shape), 0, 255)
    ctrl[n] = match(features(x, px), F[n])[0]
ref = TRAIN + TEST + [5]
pairs = {(a, b) for a in unl for b in ref} | set(itertools.combinations(unl, 2))
res = {f'{a}-{b}': match(F[a], F[b]) for a, b in sorted(pairs)}
json.dump(dict(exact=exact, control=ctrl, pairs=res, grid_nm=GRID), open(OUT + '/duplicates.json', 'w'))
v = np.array([r[0] for r in res.values()])
print('exact', exact); print('control inliers', ctrl)
print('inlier percentiles 50/99/max', np.percentile(v, [50, 99, 100]))
for k, r in sorted(res.items(), key=lambda kv: -kv[1][0])[:20]:
    print(k, r[0], None if r[1] is None else round(r[1], 2), end=' | ')
print('\nend', time.strftime('%F %T'), round(time.time() - t0, 1), 's')

# verify every candidate pair: fit the transform, then correlate the overlapping area
from scipy import ndimage as ndi
from skimage.transform import warp
C = {}
def grid(n):
    if n not in C:
        img, px, _ = load(files[n]); C[n] = resample(img, px, GRID)
    return C[n]
def verify(a, b):
    m = match_descriptors(F[a][1], F[b][1], cross_check=True, max_ratio=0.8)
    model, inl = ransac((F[a][0][m[:, 0]], F[b][0][m[:, 1]]), SimilarityTransform, min_samples=3,
                        residual_threshold=3, max_trials=2000, rng=SEED)
    A, B = grid(a), grid(b)
    W = warp(B, model, output_shape=A.shape, order=1, cval=np.nan, preserve_range=True)
    ok = np.isfinite(W)
    if ok.sum() < 1000: return None
    def hp(x): return x - ndi.gaussian_filter(x, 20)
    u, v = hp(A)[ok], hp(np.where(ok, W, np.nanmean(W)))[ok]
    return dict(a=a, b=b, inliers=int(inl.sum()), ncc=float(np.corrcoef(u, v)[0, 1]),
                overlap_of_a=float(ok.mean()), shift_um=float(np.hypot(*model.translation) * GRID / 1000),
                rot_deg=float(np.degrees(model.rotation)), scale=float(model.scale))
V = []
for k, r in res.items():
    if r[0] >= 8 and r[1] is not None:
        out = verify(*map(int, k.split('-')))
        if out: V.append(out)
json.dump(V, open(OUT + '/overlaps.json', 'w'), indent=1)
h = np.histogram([x['ncc'] for x in V], bins=[-1, .05, .1, .15, .2, .3, .4, .6, .8, 1])
print('candidates', len(V), 'ncc hist', h[0].tolist(), h[1].tolist())
for x in sorted(V, key=lambda x: -x['ncc']):
    if {x['a'], x['b']} & set(TEST) and x['ncc'] > 0.1:
        print('TEST', {k: round(v, 3) if isinstance(v, float) else v for k, v in x.items()})

# TRAIN vs TEST directly
tt = []
for a in TRAIN + [5]:
    for b in TEST:
        r = match(F[a], F[b])
        if r[0] >= 8:
            out = verify(a, b)
            if out: tt.append(out)
# second method: is a TEST image contained in a lower-magnification image? (template matching)
from skimage.feature import match_template
TG = 40.0
def small(n):
    img, px, _ = load(files[n]); return resample(img, px, TG)
big = [n for n in unl if S['rows'][str(n)]['px_nm'] > 7]
tm = {}
for t in TEST:
    T = small(t)
    for b in big:
        B = small(b); best = -1.0
        for ang in range(-8, 9, 2):
            x = rotate(T, ang, preserve_range=True)
            m = int(0.08 * min(x.shape)); x = x[m:-m, m:-m]
            if x.shape[0] < B.shape[0]:
                best = max(best, float(match_template(B, x).max()))
        tm[f'{b}-{t}'] = best
json.dump(dict(train_vs_test=tt, template=tm), open(OUT + '/overlaps_extra.json', 'w'), indent=1)
print('TRAINvsTEST', [(x['a'], x['b'], x['inliers'], round(x['ncc'], 2)) for x in tt])
print('template', {k: round(v, 2) for k, v in sorted(tm.items(), key=lambda kv: -kv[1])})
print('allcand', sorted([(x['a'], x['b'], x['inliers'], round(x['ncc'], 2), round(x['shift_um'], 1)) for x in V if {x['a'], x['b']} & set(TRAIN + TEST + [5]) or x['ncc'] < 0.3 or x['shift_um'] < 0.3], key=lambda t: -t[3]))
