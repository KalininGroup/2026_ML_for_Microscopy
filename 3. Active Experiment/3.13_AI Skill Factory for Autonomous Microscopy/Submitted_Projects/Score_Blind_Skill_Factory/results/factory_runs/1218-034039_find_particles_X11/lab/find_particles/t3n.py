import numpy as np, json, sys, math, importlib.util, warnings
warnings.filterwarnings("ignore")
BASE = "results/factory_runs/1218-034039_find_particles_X11/"
L = BASE + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", BASE + "loop1/find_particles/try3/skill.py")
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)
z = np.load(L + 't3d_seed2.npz', allow_pickle=True)
mt = json.loads(str(z['mt']))
ps = mt['objects']['particles']; cx, cy = mt['centre_nm']; px = mt['px_nm']
t = np.deg2rad(84.0); c, s = np.cos(t), np.sin(t)
def to_pix(x, y):
    u = x - cx; v = -(y - cy)
    return (s * u + c * v) / px + 512, (c * u - s * v) / px + 512
def asp(p):
    sz = p['size_nm']
    return sz['L'] / max(sz.get('d', 1.0), 1e-6) if 'L' in sz else 1.0
off = int(sys.argv[1]) if len(sys.argv) > 1 else -2000
a = z['img_%d' % off].astype(float)
for (lo, hi, alo, ahi) in ((20, 60, 1, 1.6), (10, 30, 1, 1.6), (40, 120, 1, 1.6), (20, 60, 3, 50), (10, 30, 3, 50), (40, 120, 3, 50)):
    wanted = []
    for p in ps:
        row, col = to_pix(p['x_nm'], p['y_nm'])
        if 40 < row < 984 and 40 < col < 984 and lo <= p['equivalent_diameter_nm'] <= hi and alo <= asp(p) <= ahi:
            wanted.append((col * px, row * px, p['equivalent_diameter_nm']))
    dets, info = sk._detect(a, px, lo)
    sel = []; nsol = 0; ncut = 0
    for dd in dets:
        if dd['cut']:
            ncut += 1; continue
        d_eq, aspv, kind = sk._measure(dd, px)
        if not (lo * 0.85 <= d_eq <= hi * 1.15): continue
        if dd['area'] >= 30 and dd['solidity'] < 0.7: nsol += 1; continue
        if not (alo * 0.75 <= aspv <= ahi * 1.15): continue
        sel.append((dd['col'] * px, dd['row'] * px, d_eq))
    used = set(); tp = 0
    for o in sel:
        for i, q in enumerate(wanted):
            if i not in used and math.hypot(q[0] - o[0], q[1] - o[1]) <= 0.5 * q[2] + 5:
                used.add(i); tp += 1; break
    prec = tp / max(len(sel), 1); rec = tp / max(len(wanted), 1)
    print('size %d-%d asp %s: comps %d cut %d sol-rejected %d | wanted %d sel %d tp %d prec %.2f rec %.2f f1 %.2f' % (lo, hi, (alo, ahi), len(dets), ncut, nsol, len(wanted), len(sel), tp, prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)))
