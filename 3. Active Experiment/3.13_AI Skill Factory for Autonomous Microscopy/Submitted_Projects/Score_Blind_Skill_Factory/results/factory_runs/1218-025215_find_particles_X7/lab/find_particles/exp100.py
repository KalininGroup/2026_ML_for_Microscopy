"""Loop5 try1: contrast of wanted particles with/without objective aperture (ground truth used only to learn).
usage: exp100.py seed magn texp"""
import sys, importlib.util, json, math
import numpy as np
from scipy import ndimage as ndi, signal
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop5/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("sk_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1])
magn = float(sys.argv[2])
texp = float(sys.argv[3])


def measure(m, tag, params, cfg):
    img, px = mod._acq(m, 1024, texp)
    last = json.loads(cfg.get_value("twin.mtruth"))["last"]
    lo, hi = params["size_nm"]
    a_lo, a_hi = params["aspect"]
    cx, cy = last["centre_nm"]
    fov = last["field_nm"]
    ps = sk._particles("MgO_Au_ZnO_powder", cx - fov / 2, cy - fov / 2, cx + fov / 2, cy + fov / 2)
    wanted = [p for p in ps if lo <= p["equivalent_diameter_nm"] <= hi and a_lo <= sk._aspect(p) <= a_hi]
    c = mod._flat(img)
    n = img.shape[0]
    zs = []
    for p in wanted:
        col = (p["x_nm"] - cx) / px + n / 2
        row = (p["y_nm"] - cy) / px + n / 2
        r = 0.5 * p["equivalent_diameter_nm"] / px
        if col < 3 * r + 5 or row < 3 * r + 5 or col > n - 3 * r - 5 or row > n - 3 * r - 5:
            continue
        k = mod._kernel(max(r, 1.5))
        R = k.shape[0] // 2
        patch = c[int(row) - R:int(row) + R + 1, int(col) - R:int(col) + R + 1]
        zs.append(float((patch * k).sum()))
    rr = 0.5 * np.median([p["equivalent_diameter_nm"] for p in wanted]) / px
    k = mod._kernel(max(rr, 1.5))
    f_all = signal.fftconvolve(c, k, mode="same")
    core = f_all[60:-60, 60:-60]
    s = 1.4826 * np.median(np.abs(core - np.median(core)))
    zs = np.array(zs) / s
    print(tag, "mean", round(float(img.mean())), "n wanted", len(wanted), "used", len(zs),
          "z q10/50/90", np.percentile(zs, [10, 50, 90]).round(2), "frac z<-5", round(float((zs < -5).mean()), 2),
          "frac z<-3", round(float((zs < -3).mean()), 2), "noise", round(float(s), 5), flush=True)
    np.save(LAB + "exp100_s%d_%s.npy" % (seed, tag), img.astype(np.float32))
    return img


with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print("params", params)
    o = m.optics
    cfg = sk._cfg(m)
    i0 = float(o.intensity)
    mags = list(o.magnification.available_values)
    o.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / magn)))
    i1, lit, cnt = mod._spread_beam(m, i0)
    print("mag", o.magnification.value.nominal, "intensity", i0, "->", i1, lit, cnt)
    measure(m, "noap", params, cfg)
    mech = o.aperture_mechanisms.get_mechanism("Objective")
    print("state", mech.insertion_state)
    try:
        print("apertures", mech.apertures)
    except Exception as ex:
        print("apertures err", ex)
    try:
        print("aperture sel", mech.aperture)
    except Exception as ex:
        print("aperture err", ex)
    try:
        mech.insert()
        print("inserted:", mech.insertion_state, "pos", mech.position)
        print({k: v for k, v in sk.metrics(m).items() if "perture" in k or k == "fullsim"})
        measure(m, "ap_default", params, cfg)
        # a few lateral positions of the aperture (m), to see how the centring matters
        p0 = mech.position
        from autoscript_tem_microscope_client.structures import Point
        for dx, dy in [(5e-6, 0), (-5e-6, 0), (0, 5e-6), (0, -5e-6)]:
            mech.position = Point(p0.x + dx, p0.y + dy)
            measure(m, "ap_%+d_%+d" % (dx * 1e7, dy * 1e7), params, cfg)
        mech.position = p0
    finally:
        try:
            mech.retract()
        except Exception as ex:
            print("retract err", ex)
        o.intensity = i0
    print("after", {k: v for k, v in sk.metrics(m).items() if "perture" in k})
