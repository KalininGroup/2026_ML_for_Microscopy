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
tr = []
for p in ps:
    row, col = to_pix(p['x_nm'], p['y_nm'])
    if 40 < row < 984 and 40 < col < 984:
        sz = p['size_nm']
        tr.append((col * px, row * px, p['equivalent_diameter_nm'], p['shape'], sz))
print('truth in tile', len(tr))
kt = float(sys.argv[1]) if len(sys.argv) > 1 else 3.5
for off in (-800, -2000, -5000 if '-5000' in z['offs'].tolist() else -2000):
    key = 'img_%d' % off
    if key not in z.files:
        continue
    a = z[key].astype(float)
    r = a / ndi.gaussian_filter(a, 60) - 1
    g = ndi.gaussian_filter(r, 1.0)
    sg = 1.4826 * np.median(np.abs(g[100:900, 100:900] - np.median(g[100:900, 100:900])))
    mask = g < -kt * sg
    mask = ndi.binary_closing(mask, structure=morphology.disk(2))
    mask = ndi.binary_fill_holes(mask)
    mask = morphology.remove_small_objects(mask, 12)
    lab = measure.label(mask)
    props = measure.regionprops(lab)
    res = []
    for pr in props:
        cy_, cx_ = pr.centroid
        # match truth
        best = None
        for q in tr:
            dd = math.hypot(q[0] - cx_ * px, q[1] - cy_ * px)
            if dd <= 0.5 * q[2] + 5 and (best is None or dd < best[0]):
                best = (dd, q)
        if best:
            q = best[1]
            d_est = 2 * math.sqrt(pr.area / math.pi) * px
            res.append((q[3], q[2], d_est, pr.axis_major_length / max(pr.axis_minor_length, 1e-3)))
    print('off', off, 'components', len(props), 'matched to truth', len(res), 'of', len(tr))
    for shape in ('cube', 'sphere', 'rod'):
        rr = np.array([x[1:] for x in res if x[0] == shape])
        if len(rr):
            ratio = rr[:, 1] / rr[:, 0]
            print('  ', shape, 'n', len(rr), 'd_est/d_true median %.2f (q10 %.2f q90 %.2f)' % (np.median(ratio), *np.percentile(ratio, [10, 90])), 'aspect median %.2f (q10 %.2f q90 %.2f)' % (np.median(rr[:, 2]), *np.percentile(rr[:, 2], [10, 90])))
