"""The same specimen, the same controls: the server's sandbox against the local page.

A sandbox session ("any public specimen and seed", no score) and the local page are set to one seed and one list of
views; the frames are saved side by side. Any difference is the renderer (machine, browser, build), not the specimen.

    SEMTWIN_API_KEY=... python scripts/sandbox_twin.py <seed> <out dir> [--specimen metalens] [--from <run folder>]
"""
import argparse, glob, json, math, os, sys, time
import numpy as np
from plab import PAGE
from semhunt import client as cl
from semhunt.pagesim.page import PageSim

ap = argparse.ArgumentParser()
ap.add_argument("seed", type=int); ap.add_argument("out")
ap.add_argument("--specimen", default="metalens"); ap.add_argument("--anchor", default="test_lattice")
ap.add_argument("--from", dest="src", default=None, help="a saved run: its last in-lens close-up gives the controls")
ap.add_argument("--local-only", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

base = dict(mag=31005.86, detector="inlens", dwell=1e-5, hv=3000.0, spot=1.0, wd=0.004, contrast=50, brightness=0, res="1024x768")
dfoc = None
if a.src:
    for j in sorted(glob.glob(a.src + "/frames/*.json")):
        c = json.load(open(j))["controls"]
        if c.get("detector") == "inlens" and c["mag"] > 20000:
            base = {k: c[k] for k in ("mag", "detector", "dwell", "hv", "spot", "wd", "contrast", "brightness", "res")}
            dfoc = c["focus"] - c["wd"]
print("view:", base, "focus - wd:", dfoc)


def frame_time(dwell):
    return 0.2 + (math.log10(dwell * 1e6) + 1) * 1.1


def views(pt, hidden):
    x, y, z = pt
    f = base["wd"] + (dfoc if dfoc is not None else -(82e-6 + y * 1e-6))
    common = dict(base, focus=f, tilt=0.0, rot=0.0, srot=0.0, bsX=0.0, bsY=0.0,
                  stigX=-hidden["A0"][0], stigY=-hidden["A0"][1], apX=-hidden["P0"][0], apY=-hidden["P0"][1],
                  scX=-hidden["SC0"][0], scY=-hidden["SC0"][1])
    out = [("wide", dict(common, mag=2000.0, detector="etd", dwell=3e-6, stageX=-x * 1e-6, stageY=-z * 1e-6))]
    for i, (dx, dz) in enumerate(((0, 0), (7.3, -5.1), (-9.7, 6.4))):
        out.append((f"close{i}", dict(common, stageX=-(x + dx) * 1e-6, stageY=-(z + dz) * 1e-6)))
        out.append((f"close{i}b", {}))            # a second frame of the same view
    return out


with PageSim(PAGE) as sim:
    sim.configure({"specimen": a.specimen, "seed32": a.seed, "dust": 1,
                   "defects": [{"id": "target", "anchor": a.anchor, "at": [0, 0, 0], "size": 1, "skip": [], "prims": []}]})
    m = sim.metrics(); snap = sim.js("() => semApi.snapshot()")
    pt = m["defects"][0]["at"] if "at" in m["defects"][0] else snap["api"]["chal"]["defects"][0]["at"]
    hidden = snap["hidden"]
    print("local truth:", {k: v for k, v in m["truth"].items() if k in ("lattice_period", "pillar_diameter", "cone_angle")}, "anchor", pt)
    start_local = sim.get()
    V = views(pt, hidden)
    for name, ctl in V:
        if ctl:
            r = sim.set(**ctl); assert r.get("ok"), r
            dwell = ctl["dwell"]
        sim.wait(frame_time(dwell) * 1.06 + 0.05)
        np.save(f"{a.out}/local_{name}.npy", sim.image())
    json.dump({"gpu": sim.gpu, "version": sim.version, "truth": m["truth"], "anchor": pt, "hidden": hidden, "start": start_local,
               "views": V}, open(f"{a.out}/local.json", "w"), indent=1)

if not a.local_only:
    c = cl.connect()
    s = c.sandbox(a.specimen, a.seed)
    try:
        start = s.get(); ro = s.readouts()
        diff = {k: (start_local.get(k), v) for k, v in start.items() if start_local.get(k) != v}
        print("server start controls that differ from the local ones:", diff)
        for name, ctl in V:
            if ctl:
                r = s.set(**ctl)
                if not r.get("ok", True) or r.get("errors"):
                    print("set:", r)
                dwell = ctl["dwell"]
            w = s.wait(frame_time(dwell) * 1.06 + 0.05)
            np.save(f"{a.out}/server_{name}.npy", np.asarray(s.image()))
        json.dump({"start": start, "readouts_start": ro, "readouts_end": s.readouts()}, open(f"{a.out}/server.json", "w"), indent=1)
    finally:
        try:
            s.close()
        except Exception as e:
            print("close:", e)

for name, _ in V:
    L = np.load(f"{a.out}/local_{name}.npy").astype(float)
    p = f"{a.out}/server_{name}.npy"
    if not os.path.exists(p):
        continue
    S = np.load(p).astype(float)
    d = S - L
    print("%-8s local mean %.0f sd %.0f | server mean %.0f sd %.0f | diff mean %.1f rms %.1f | corr %.5f" % (name, L.mean(), L.std(), S.mean(), S.std(), d.mean(), d.std(), np.corrcoef(S.ravel(), L.ravel())[0, 1]))
