import json, sys, time, math, pickle, importlib.util
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/"
SKILL = "results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("skill_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
tile_s = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
seeds = [int(s) for s in sys.argv[2:]] or [354, 12]
px = 2.936
TH = math.radians(6.3)
M = np.array([[math.cos(TH), -math.sin(TH)], [math.sin(TH), math.cos(TH)]])


def snr_table(a, parts, cx, cy):
    n = a.shape[0]
    ctr = (n - 1) / 2
    f = a / mod._bg(a)
    dev = 1 - ndi.gaussian_filter(f, 1.5)
    sig = 1.4826 * np.median(np.abs(dev - np.median(dev)))
    res = {}
    for shape in ('cube', 'sphere', 'rod'):
        s = []
        for p in parts:
            if p['shape'] != shape or not (15 <= p['equivalent_diameter_nm'] < 80):
                continue
            q = M @ np.array([p['x_nm'] - cx, p['y_nm'] - cy]) / px + ctr
            r, c = int(round(q[0])), int(round(q[1]))
            if 30 <= r < n - 30 and 30 <= c < n - 30:
                s.append(dev[r - 4:r + 5, c - 4:c + 5].max() / sig)
        res[shape] = (len(s), np.round(np.percentile(s, [25, 50, 75]), 1).tolist() if s else None)
    return sig, res


with twin(slot=15) as port:
    m = sk.connect(port)
    cfg = sk._cfg(m)
    # ---- part A: dose series on seed 354 at the first lit intensity
    params, truth = sk.prepare(m, "find_particles", 354)
    o = m.optics
    o.intensity = 0.607138
    for t in (0.5, 1.0, 2.0, 4.0):
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, t)
        dt = time.time() - t0
        last = json.loads(cfg.get_value("twin.mtruth"))["last"]
        a = np.asarray(img.data, dtype=float)
        sig, res = snr_table(a, last["objects"]["particles"], *last["centre_nm"])
        dets, _ = mod._detect(a)
        print("A: t=%.1f dt=%.1f median %.0f sigma %.4f ndet %d" % (t, dt, np.median(a), sig, len(dets)), res, flush=True)
    o.intensity = 0.457138
    # ---- part B: full skill on seeds
    mod.TILE_S = tile_s
    rec = []
    orig = mod._grab

    def grab(mm, n=None, t=None):
        a, p = orig(mm, n, t)
        rec.append(a.astype(np.float32))
        return a, p

    mod._grab = grab
    for seed in seeds:
        rec.clear()
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print("B: seed", seed, params, "ok", ok, "%.1fs" % dt, det, flush=True)
        print({k: v for k, v in out.items() if k not in ("positions_nm",)}, flush=True)
        big = [r for r in rec if r.shape[0] == 1024]
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        allp = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
        pl = [dict(x=p["x_nm"] - ox, y=p["y_nm"] - oy, shape=p["shape"], deq=float(p["equivalent_diameter_nm"]), asp=float(sk._aspect(p))) for p in allp]
        np.savez_compressed(LAB + "e3_seed%d_tiles.npz" % seed, tiles=np.stack(big))
        pickle.dump(dict(params=params, truth=truth, particles=pl, out=out, check=det), open(LAB + "e3_seed%d_info.pkl" % seed, "wb"))
