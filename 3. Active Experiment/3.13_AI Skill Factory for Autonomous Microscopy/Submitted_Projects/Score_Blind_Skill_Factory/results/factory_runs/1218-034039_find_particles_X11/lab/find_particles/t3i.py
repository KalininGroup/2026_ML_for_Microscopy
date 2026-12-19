import numpy as np, json, sys, math, warnings
from scipy import ndimage as ndi
from skimage import measure, morphology
warnings.filterwarnings("ignore")
BASE = "results/factory_runs/1218-034039_find_particles_X11/"
L = BASE + "lab/find_particles/"
seed = 2
z = np.load(L + 't3d_seed%d.npz' % seed, allow_pickle=True)
mt = json.loads(str(z['mt']))
ps = mt['objects']['particles']; cx, cy = mt['centre_nm']; px = mt['px_nm']
t = np.deg2rad(84.0); c, s = np.cos(t), np.sin(t)
def to_pix(x, y):
    u = x - cx; v = -(y - cy)
    return (s * u + c * v) / px + 512, (c * u - s * v) / px + 512
def asp(p):
    sz = p['size_nm']
    return sz['L'] / max(sz.get('d', 1.0), 1e-6) if 'L' in sz else 1.0
def run(kt, off, lo, hi, alo, ahi, corr=1.0, sm=1.0, mino=12, clo=2):
    wanted = []
    for p in ps:
        row, col = to_pix(p['x_nm'], p['y_nm'])
        if 40 < row < 984 and 40 < col < 984 and lo <= p['equivalent_diameter_nm'] <= hi and alo <= asp(p) <= ahi:
            wanted.append((col * px, row * px, p['equivalent_diameter_nm']))
    a = z['img_%d' % off].astype(float)
    r = a / ndi.gaussian_filter(a, 60) - 1
    g = ndi.gaussian_filter(r, sm)
    sg = 1.4826 * np.median(np.abs(g[100:900, 100:900] - np.median(g[100:900, 100:900])))
    mask = g < -kt * sg
    if clo: mask = ndi.binary_closing(mask, structure=morphology.disk(clo))
    mask = ndi.binary_fill_holes(mask)
    mask = morphology.remove_small_objects(mask, mino)
    lab = measure.label(mask)
    sel = []
    for pr in measure.regionprops(lab):
        cy_, cx_ = pr.centroid
        if not (40 < cy_ < 984 and 40 < cx_ < 984): continue
        A = pr.area
        M, mn = pr.axis_major_length, max(pr.axis_minor_length, 1e-3)
        ar = M / mn
        if ahi < 2:
            if ar > 1.8: continue
            d = 2 * math.sqrt(A / math.pi) * px * corr
        else:
            if ar < 2.2: continue
            Lr = 0.866 * M; w = A / Lr
            d = (1.5 * (w * px) ** 2 * (Lr * px)) ** (1 / 3)
        if lo * 0.85 <= d <= hi * 1.15:
            sel.append((cx_ * px, cy_ * px, d))
    used = set(); tp = 0
    for o in sel:
        for i, q in enumerate(wanted):
            if i not in used and math.hypot(q[0] - o[0], q[1] - o[1]) <= 0.5 * q[2] + 5:
                used.add(i); tp += 1; break
    prec = tp / max(len(sel), 1); rec = tp / max(len(wanted), 1)
    return len(wanted), len(sel), tp, prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)
for (lo, hi, alo, ahi) in ((20, 60, 1, 1.6), (10, 30, 1, 1.6), (40, 120, 1, 1.6), (20, 60, 3, 50), (10, 30, 3, 50), (40, 120, 3, 50)):
    for off in (-800, -2000):
        for kt in (3.0, 4.0, 5.0):
            for corr in ((1.0, 1.08) if ahi < 2 else (1.0,)):
                print('size %d-%d asp %s off %d kt %.1f corr %.2f' % (lo, hi, (alo, ahi), off, kt, corr), 'wanted %d sel %d tp %d prec %.2f rec %.2f f1 %.2f' % run(kt, off, lo, hi, alo, ahi, corr))
