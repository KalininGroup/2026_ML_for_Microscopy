"""h3: tile-0 F1 versus under-focus (same detect/classify as try2, halo = k * under with k from a 3.3/1.0 pair)."""
import sys, importlib.util, time, pickle, math
import numpy as np
sys.path.insert(0, "external/repo")
from factory.twin import twin, bench
from mlm3 import skills as S

LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
spec = importlib.util.spec_from_file_location("t2", "results/factory_runs/1218-024655_find_particles_X4/loop4/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1])
unders = [float(a) for a in sys.argv[2].split(",")]
old = pickle.load(open(LAB + "h1_seed%d.pkl" % seed, "rb"))
I2S = np.array(old["res"]["image_to_stage"])
with twin(slot=19) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
    ps = S._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
    T = [(p["x_nm"], p["y_nm"], float(p["equivalent_diameter_nm"]), S._aspect(p), p["shape"]) for p in ps]
    lo, hi = params["size_nm"]; alo, ahi = params["aspect"]
    p0 = m.specimen.stage.position
    x0, y0 = p0.x * 1e9, p0.y * 1e9
    df0 = float(m.optics.focusing.tem.defocus); i0 = float(m.optics.intensity)
    mod._flood_beam(m, i0)
    fo, ok, _o, _v = mod._find_focus(m, df0)
    print("focus", fo, ok, flush=True)
    # tile coordinates: truth -> pixel
    Tin = np.linalg.inv(I2S)
    pix = []
    for p in T:
        v = np.array([p[0] - (x0 + ox), p[1] - (y0 + oy)])
        rc = v @ Tin / 2.93603396 + 511.5
        pix.append(rc)
    pix = np.array(pix)
    inside = [(30 <= r <= 993 and 30 <= c <= 993) for r, c in pix]
    want = [(T[i], pix[i]) for i in range(len(T)) if inside[i] and lo <= T[i][2] <= hi and alo <= T[i][3] <= ahi]
    print("tile0 wanted", len(want), "all in tile", sum(inside), flush=True)
    imgs = {}
    for u in unders:
        m.optics.focusing.tem.defocus = df0 + (fo - u) * 1e-6
        d, px = mod._grab(m, 1024, 4.0)
        imgs[u] = mod._prep(d)
        np.save(LAB + "h3_s%d_u%.1f.npy" % (seed, u), imgs[u].astype(np.float32))
    m.optics.focusing.tem.defocus = df0; m.optics.intensity = i0
pxn = 2.93603396
ref = max(unders)
dets = {u: mod._detect(imgs[u], px) for u in unders}
# halo slope from the pair (ref, smallest)
def kpair(ua, ub):
    h = mod._measure_halo(imgs[ua], imgs[ub], dets[ua], dets[ub], ua, ub)
    return h
for u in unders:
    if u == ref:
        continue
    h = kpair(ref, u)
    print("pair %.1f/%.1f: measured %s k %s pairs %s" % (ref, u, h["measured"], h["k_nm_per_um"], h["n_pairs"]), flush=True)
kfix = 4.6
for u in unders:
    for kk in (kfix,):
        hh = kk * u
        found = []
        for det in dets[u]:
            r, c = det[:2]
            if not (30 <= r <= 993 and 30 <= c <= 993):
                continue
            ca = mod._classify(det[2], det[3], det[4], hh)
            if ca is None:
                continue
            found.append((r, c, ca[0], ca[1], det))
        # simple dedupe
        found.sort(key=lambda f: 0)
        for margin in (0.0, 2.94):
            sel = [f for f in found if lo - margin <= f[2] <= hi + margin and alo <= f[3] <= ahi]
            used = set(); tp = 0
            for f in sel:
                for j, (p, pr) in enumerate(want):
                    if j in used:
                        continue
                    if math.hypot(pr[0] - f[0], pr[1] - f[1]) * pxn <= 0.5 * p[2] + 5:
                        used.add(j); tp += 1; break
            P = tp / max(len(sel), 1); R = tp / max(len(want), 1)
            F1 = 2 * tp / max(len(sel) + len(want), 1)
            print("under %.1f k %.1f margin %.1f: detected %d returned %d matched %d / %d  P %.2f R %.2f F1 %.3f" % (u, kk, margin, len(found), len(sel), tp, len(want), P, R, F1), flush=True)
