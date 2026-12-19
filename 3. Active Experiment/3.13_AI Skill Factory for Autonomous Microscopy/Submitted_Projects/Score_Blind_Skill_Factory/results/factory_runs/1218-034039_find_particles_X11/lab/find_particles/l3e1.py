"""L3 exp 1: seed 204 (10-30 nm cubes): why do the 11 kx tiles carry no structure?  Replays the head of the skill and saves raw images."""
import sys, json, time, importlib.util
import numpy as np
sys.path.insert(0, "<repo>")
from factory.twin import twin, bench

LAB = "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk3", "<repo>/results/factory_runs/1218-034039_find_particles_X11/loop3/find_particles/try0/skill.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 204
with twin(slot=31) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print("params", params)
    o = m.optics
    f = o.focusing.tem
    d0 = float(f.defocus)
    I0 = float(o.intensity)
    mag0 = o.magnification.value
    log = []
    I1, u = S._flood(m, I0, log)
    res = {}
    dz = S._defocus_search(m, f, d0, params["size_nm"][0], log, res)
    print("scan", res)
    out = {}
    # anchor at 20 kx at the skill's underfocus
    S._set_defocus(f, d0, dz)
    a20, px20 = S._grab(m, 1024, 1.5)
    out["a20"] = a20
    # 20 kx at the same underfocus but 5 s in 2048 px for reference
    # now 11 kx
    mags = list(o.magnification.available_values)
    newmag = S._pick_mag(mags, mag0, px20 * 1024, 0.9 * 6000.0)
    o.magnification.value = newmag
    I2, u2, med2 = S._flood_up(m, I1, log)
    print("tile mag", newmag.nominal, "I", I2, u2, med2)
    # defocus series at 11 kx, 2048 px, 8 s: skill setting, +1500 less underfocus, +3000 (near f0), 1.5 um more
    for name, dd in (("skill", dz), ("less1500", dz + 1500.0), ("more1500", dz - 1500.0), ("zero", dz + 3000.0)):
        S._set_defocus(f, d0, dd)
        t = time.time()
        im, px = S._grab(m, 2048, 8.0)
        out["t11_" + name] = im
        print(name, dd, "px", px, "mean", im.mean(), "t", time.time() - t)
    # restore
    f.defocus = d0
    o.magnification.value = mag0
    o.intensity = I0
    # truth particles around the centre
    import mlm3.skills as MS
    cx, cy = truth["centre_nm"]
    ox, oy = truth["offset_nm"]
    ps = MS._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
    print("n particles all", len(ps))
    tr = np.array([[p["x_nm"] - ox - cx, p["y_nm"] - oy - cy, p["equivalent_diameter_nm"], MS._aspect(p)] for p in ps])
    out["truth"] = tr
    out["dz"] = np.array([dz])
    np.savez(LAB + "l3e1_seed%d.npz" % seed, **out)
    print("saved; log", log[-5:])
