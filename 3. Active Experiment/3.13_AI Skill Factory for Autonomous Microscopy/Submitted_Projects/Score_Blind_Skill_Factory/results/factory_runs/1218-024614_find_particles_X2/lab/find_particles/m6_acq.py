"""Loop6/try1 experiment: noise vs exposure and cube detectability vs defocus on the start tile of seed 249 (development only)."""
import sys, importlib.util, math, time
import numpy as np
sys.path.insert(0, '.')
from factory.twin import twin, bench

spec = importlib.util.spec_from_file_location('sk6', 'results/factory_runs/1218-024614_find_particles_X2/loop6/find_particles/try1/skill.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seed = 249
M = np.array([[0.99410, -0.10845], [0.10845, 0.99410]])
with twin(slot=13) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, 'find_particles', seed)
    p0 = m.specimen.stage.position; x0, y0 = p0.x, p0.y
    ox, oy = truth['offset_nm']; cx, cy = truth['centre_nm']
    ps = sk._particles('MgO_Au_ZnO_powder', cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
    want = [dict(x=p['x_nm'] - ox - x0 * 1e9, y=p['y_nm'] - oy - y0 * 1e9, d=p['equivalent_diameter_nm']) for p in ps
            if 40 <= p['equivalent_diameter_nm'] <= 120 and sk._aspect(p) <= 1.6]
    df0 = m.optics.focusing.tem.defocus
    m.optics.magnification.value = min(list(m.optics.magnification.available_values), key=lambda v: abs(math.log(v.nominal / 20000)))
    m.optics.intensity = 0.6
    m.optics.focusing.tem.defocus = df0 - 3e-6
    # A: noise vs exposure (same field, two images each)
    for ex in (1.0, 4.0, 12.0):
        t0 = time.time()
        a, px = mod._grab(m, 1024, ex); b, _ = mod._grab(m, 1024, ex)
        xa, xb = mod._prep(a, px * 1e9), mod._prep(b, px * 1e9)
        dn = (xa - xb) / math.sqrt(2)
        print('exposure %.0f s: mean counts %.0f  temporal noise sd (rel) %.4f  spatial sd of one image %.4f  (%.1fs)' % (
            ex, a.mean(), dn.std(), xa.std(), time.time() - t0))
    pxn = px * 1e9
    # B: defocus series
    inside = []
    for w in want:
        rc = np.array([w['x'], w['y']]) @ M.T / pxn + 511.5
        if 60 < rc[0] < 964 and 60 < rc[1] < 964:
            inside.append((rc, w['d']))
    print('wanted cubes inside the start tile:', len(inside))
    for dfu in (-1.5, -3.0, -5.0, -8.0):
        m.optics.focusing.tem.defocus = df0 + dfu * 1e-6
        d, px = mod._grab(m, 1024, 4.0)
        x = mod._prep(d, px * 1e9)
        dets = mod._detect(x, px)
        arr = np.array([[q[0], q[1], q[2], q[3], q[4], q[7], q[8]] for q in dets])   # r, c, dA, L, W, ring, area
        rec = 0; rec_compact = 0
        for rc, dd in inside:
            tol = (0.5 * dd + 5) / pxn
            dist = np.hypot(arr[:, 0] - rc[0], arr[:, 1] - rc[1])
            ok = np.where(dist <= tol)[0]
            if len(ok) and arr[ok, 2].max() >= 30:
                rec += 1
                j = ok[np.argmax(arr[ok, 2])]
                if arr[j, 3] / max(arr[j, 4], 1e-6) <= 1.6:
                    rec_compact += 1
        xx = mod.ndi.gaussian_filter(x, 1.0); r = xx - mod.ndi.gaussian_filter(xx, 12.0)
        sig = 1.4826 * np.median(np.abs(r - np.median(r)))
        print('defocus %+.1f um: detections %d (area>=40: %d)  cubes with dA>=30 body %d / %d, compact %d  noise sig %.5f' % (
            dfu, len(dets), int((arr[:, 6] >= 40).sum()), rec, len(inside), rec_compact, sig))
        np.save('results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/m6_acq_df%d.npy' % int(abs(dfu) * 10), x.astype(np.float32))
    m.optics.focusing.tem.defocus = df0
