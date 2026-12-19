import numpy as np, json, sys, math, importlib.util, warnings
warnings.filterwarnings("ignore")
BASE = "results/factory_runs/1218-034039_find_particles_X11/"
L = BASE + "lab/find_particles/"
skpath = sys.argv[1] if len(sys.argv) > 1 else BASE + "loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("skill_try", skpath)
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 2
offs = [int(v) for v in sys.argv[3:]] or [0, -800, -2000]
z = np.load(L + 't3d_seed%d.npz' % seed, allow_pickle=True)
mt = json.loads(str(z['mt']))
ps = mt['objects']['particles']; cx, cy = mt['centre_nm']; px = mt['px_nm']
t = np.deg2rad(float(sys.argv[2 + 0] and 84.0)); c, s = np.cos(t), np.sin(t)
params = {2: ([20.0, 60.0], [1.0, 1.6])}.get(seed)
if params is None:
    params = ([20.0, 60.0], [1.0, 1.6])
lo, hi = params[0]; alo, ahi = params[1]
def to_pix(x, y):
    u = x - cx; v = -(y - cy)
    xr = c * u - s * v; yr = s * u + c * v
    return yr / px + 512, xr / px + 512
def asp(p):
    sz = p['size_nm']
    return sz['L'] / max(sz.get('d', 1.0), 1e-6) if 'L' in sz else 1.0
tr = []
for p in ps:
    row, col = to_pix(p['x_nm'], p['y_nm'])
    if 40 < row < 984 and 40 < col < 984 and lo <= p['equivalent_diameter_nm'] <= hi and alo <= asp(p) <= ahi:
        tr.append((col * px, row * px, p['equivalent_diameter_nm'], p['material']))
print('wanted in tile', len(tr))
for off in offs:
    a = z['img_%d' % off].astype(float)
    dets, info = sk._detect(a, px, lo, hi)
    out = []
    for dd in dets:
        if dd['cut']:
            continue
        d_eq, aspv, kind = sk._measure(dd, px)
        out.append((dd['col'] * px, dd['row'] * px, d_eq, aspv, kind, dd['z']))
    sel = [o for o in out if lo * 0.8 <= o[2] <= hi * 1.2 and ((ahi < 2 and o[3] <= ahi * 1.25 and o[4] == 'round') or (ahi >= 2 and o[3] >= alo * 0.75 and o[4] == 'rod'))]
    used = set(); tp = 0
    for o in sel:
        for i, q in enumerate(tr):
            if i not in used and math.hypot(q[0] - o[0], q[1] - o[1]) <= 0.5 * q[2] + 5:
                used.add(i); tp += 1; break
    # all detections regardless of selection: how many wanted are found at all
    used2 = set()
    for o in out:
        for i, q in enumerate(tr):
            if i not in used2 and math.hypot(q[0] - o[0], q[1] - o[1]) <= 0.5 * q[2] + 5:
                used2.add(i); break
    prec = tp / max(len(sel), 1); rec = tp / max(len(tr), 1)
    print('off', off, 'dets', len(out), 'sel', len(sel), 'tp', tp, 'prec %.2f rec %.2f f1 %.2f' % (prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)), '| wanted found by any det: %d/%d' % (len(used2), len(tr)), 'noise', info['noise'])
    # size stats of matched
    ms = []
    for o in out:
        for i, q in enumerate(tr):
            if math.hypot(q[0] - o[0], q[1] - o[1]) <= 0.5 * q[2] + 5:
                ms.append((q[2], o[2], o[3]))
                break
    ms = np.array(ms)
    if len(ms):
        print('   matched: true d median %.1f, est d median %.1f, ratio median %.2f, est aspect median %.2f' % (np.median(ms[:, 0]), np.median(ms[:, 1]), np.median(ms[:, 1] / ms[:, 0]), np.median(ms[:, 2])))
