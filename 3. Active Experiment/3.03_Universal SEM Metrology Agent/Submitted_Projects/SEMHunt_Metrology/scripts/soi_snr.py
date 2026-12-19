"""soimems gap particle: survey-frame detectability of the particle per detector / wd / mag, particle placed off-center.
Prints the particle's DoG peak and the strongest other DoG peak anywhere in the frame (both in robust sigmas)."""
import sys, json, os
sys.path.insert(0, "scripts")
import numpy as np
from scipy import ndimage as ndi
from plab import PAGE
from soi_common import setup_both
from semhunt.pagesim.page import PageSim
from semhunt.harness import run_on
from lab import preview

OUT = "scratch/soi/snr"; os.makedirs(OUT, exist_ok=True)
seeds = range(int(sys.argv[1]), int(sys.argv[2]) + 1)
opts = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
tag = sys.argv[4] if len(sys.argv) > 4 else "x"
A0 = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0

def dog_score(img, pix, d_um=0.3):
    r = 0.5 * d_um / pix
    s1 = max(0.6 * r, 0.8)
    g = ndi.gaussian_filter(img, s1) - ndi.gaussian_filter(img, 4 * s1 + 1.5)
    med = np.median(g); sd = 1.4826 * np.median(np.abs(g - med))
    return (g - med) / sd

def explore(sc, ch):
    sim = sc.t.inst
    m = ch["points"]; tp = ch["truth"]["params"]
    gx, gy, gz = m["target"]
    out = {"tD": round(tp["device_t"] * 1e6, 1), "g1": round(tp["electrode_gap"] * 1e6, 2), "d": round(tp["gap_particle_d"] * 1e6, 2), "back": tp["backside"]}
    sc.prepare(gx, gz, 1000, y=0.3, detector="bse", spot=3, dwell=3e-6, wd=0.010, hv=sc.quiet_hv(1000, 3, 3e-6))
    tests = [("inl wd10 s3 m1000", dict(detector="inlens", wd=0.010, spot=3, mag=1000)),
             ("inl wd6 s3 m1000", dict(detector="inlens", wd=0.006, spot=3, mag=1000)),
             ("inl wd6 s3 m700", dict(detector="inlens", wd=0.006, spot=3, mag=700)),
             ("etd wd10 s3 m1000", dict(detector="etd", wd=0.010, spot=3, mag=1000)),
             ("bse wd10 s3 m1000", dict(detector="bse", wd=0.010, spot=3, mag=1000)),
             ("etd wd30 s1 m1000", dict(detector="etd", wd=0.030, spot=1, mag=1000)),
             ]
    for name, kw in tests:
        off = 0.36 * 127000 / kw["mag"]
        sc.goto(gx - off, gz - 0.7 * off, y=0.3, hv=sc.quiet_hv(kw["mag"], kw["spot"], 3e-6), **kw)
        f = sc.grab(name)
        z = dog_score(f.img.astype(np.float64), f.pix)
        u, v = f.uv(gx, gz); u, v = int(round(float(u))), int(round(float(v)))
        pk = z[v - 3:v + 4, u - 3:u + 4].max()
        zz = z.copy(); zz[v - 8:v + 9, u - 8:u + 9] = -99
        zz[:10] = zz[-10:] = -99; zz[:, :10] = zz[:, -10:] = -99
        other = zz.max(); ov, ou = np.unravel_index(np.argmax(zz), zz.shape)
        out[name] = (round(float(pk), 1), round(float(other), 1))
        preview(f.img, f"{OUT}/{tag}_s{ch['seed']}_{name.replace(' ', '_')}.png")
    print(json.dumps(out), flush=True)
    return {"ok": False}

with PageSim(PAGE) as sim:
    for seed in seeds:
        ch = setup_both(sim, "gap-particle", seed, astig=(A0, A0), opts={"gap_particle_d": 0.3, **opts})
        r = run_on(sim, ch, "gap-particle", solve=explore)
        if r.get("traceback"): print(r["traceback"])
