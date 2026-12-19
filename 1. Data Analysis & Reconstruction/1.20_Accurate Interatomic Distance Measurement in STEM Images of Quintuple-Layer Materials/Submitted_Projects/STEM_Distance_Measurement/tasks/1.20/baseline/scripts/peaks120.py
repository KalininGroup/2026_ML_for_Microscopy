"""1.20 baseline: Gaussian smooth -> local maxima -> centre-of-mass refine, matched to known columns
with the organisers' rule from STO_unet.py (Hungarian, tol 0.5 A, margin 0.8 A). Errors in pm."""
import sys, csv, json, time, itertools, collections, numpy as np, tifffile
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max

R = sys.argv[1]
PX = json.load(open(f'{R}/recipe.json'))['pixel_A']
TOL, MARGIN, MIND = 0.5 / PX, 0.8 / PX, 1.5 / PX
meta = list(csv.DictReader(open(f'{R}/meta.csv')))
gt = collections.defaultdict(list)
for r in csv.DictReader(open(f'{R}/labels.csv')):
    gt[int(r['image_id'])].append((float(r['x_px']), float(r['y_px']), r['site']))
imgs = [tifffile.imread(f"{R}/{m['file']}").astype(np.float64) for m in meta]
S = imgs[0].shape[0]

def find(img, sigma, thr, com_r=3):
    g = gaussian_filter(img, sigma)
    pk = peak_local_max(g, min_distance=max(1, int(MIND / 2)), threshold_rel=thr, exclude_border=False)
    out = []
    for y, x in pk:
        y0, y1, x0, x1 = max(y - com_r, 0), min(y + com_r + 1, S), max(x - com_r, 0), min(x + com_r + 1, S)
        w = g[y0:y1, x0:x1]; w = w - w.min()
        yy, xx = np.mgrid[y0:y1, x0:x1]
        s = w.sum()
        out.append((float((w * xx).sum() / s), float((w * yy).sum() / s)) if s > 0 else (float(x), float(y)))
    return np.array(out).reshape(-1, 2)

def match(P, G):  # same rule as STO_unet.match
    ins = lambda p: (MARGIN <= p[0] <= S - 1 - MARGIN) and (MARGIN <= p[1] <= S - 1 - MARGIN)
    pairs = []
    if len(P) and len(G):
        D = np.hypot(P[:, None, 0] - G[None, :, 0], P[:, None, 1] - G[None, :, 1])
        r, c = linear_sum_assignment(np.where(D <= TOL, D, 1e6))
        pairs = [(i, j) for i, j in zip(r, c) if D[i, j] <= TOL]
    mp, mg = {i for i, _ in pairs}, {j for _, j in pairs}
    tp = [(i, j) for i, j in pairs if ins(G[j])]
    fn = sum(1 for j in range(len(G)) if j not in mg and ins(G[j]))
    fp = sum(1 for i in range(len(P)) if i not in mp and ins(P[i]))
    return tp, fn, fp

def run(ids, sigma, thr):
    acc = collections.defaultdict(lambda: dict(tp=0, fn=0, fp=0, e=[]))
    for i in ids:
        G = np.array([(x, y) for x, y, _ in gt[i]]); P = find(imgs[i], sigma, thr)
        tp, fn, fp = match(P, G)
        for key in (meta[i]['group'], 'all'):
            a = acc[key]; a['tp'] += len(tp); a['fn'] += fn; a['fp'] += fp
            a['e'] += [((P[p] - G[g]) * PX * 100).tolist() for p, g in tp]
    return acc

t0 = time.time()
G0 = np.array([(x, y) for x, y, _ in gt[0]]); nn = cKDTree(G0).query(G0, 2)[0][:, 1] * PX
print(f'{len(imgs)} images {S}x{S}, pixel {PX} A, {sum(map(len, gt.values()))} labelled columns; nearest-column distance in image 0: min {nn.min():.2f} A median {np.median(nn):.2f} A')
print(f'match rule: tol {TOL:.2f} px (0.5 A), margin {MARGIN:.2f} px (0.8 A), min peak distance {MIND:.1f} px')
dev, ev = list(range(0, 200)), list(range(200, len(imgs)))
best = None
for sigma, thr in itertools.product((1.5, 2.5, 3.5, 5.0), (0.1, 0.2, 0.3, 0.4)):
    a = run(dev, sigma, thr)['all']
    f1 = 2 * a['tp'] / max(2 * a['tp'] + a['fp'] + a['fn'], 1)
    if best is None or f1 > best[0]: best = (f1, sigma, thr)
print(f'dev (images 0-199) best: sigma {best[1]} px, threshold_rel {best[2]}, F1 {best[0]:.4f}')
acc = run(ev, best[1], best[2])
for key in sorted(acc):
    a = acc[key]; e = np.array(a['e']); rad = np.hypot(e[:, 0], e[:, 1])
    n_gt = a['tp'] + a['fn']
    print(f"EVAL images 200-999 [{key:5s}] n_gt {n_gt} detection_rate {a['tp']/n_gt:.4f} false_per_gt {a['fp']/n_gt:.4f} | "
          f"radial error mean {rad.mean():.2f} pm std {rad.std():.2f} pm median {np.median(rad):.2f} pm | "
          f"bias x/y {e[:,0].mean():+.2f}/{e[:,1].mean():+.2f} pm, precision x/y {e[:,0].std():.2f}/{e[:,1].std():.2f} pm")
print(f'wall {time.time()-t0:.1f}s')
