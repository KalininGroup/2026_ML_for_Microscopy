"""Calibration frames: the lattice under the measurement protocol for given (pitch, fill, cone, A0 residual), saved as npz
(frames + truth). Usage: ml_sweep.py out_tag '[{"pitch":..,"fill":..,"cone":..,"astig":..,"seed":..}, ...]' '{protocol}'"""
import sys, json, os, math
import numpy as np
sys.path.insert(0, "scripts")
from ml_common import msetup, scope, SCR
from semhunt.pagesim.page import PageSim
from plab import PAGE
tag = sys.argv[1]; jobs = json.loads(open(sys.argv[2]).read()) if sys.argv[2].endswith(".json") else json.loads(sys.argv[2])
proto = dict(det="inlens", hv=1000.0, spot=1.0, wd=0.02, pix=0.004, dwell=1e-5, nframes=1, contrast=0.0, brightness=-20.0)
proto.update(json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})
out = SCR + "/sweep/" + tag; os.makedirs(out, exist_ok=True)
with PageSim(PAGE) as sim:
    for j in jobs:
        fn = f"{out}/p{j['pitch']:.3f}_f{j['fill']:.3f}_c{j['cone']:.2f}_a{j.get('astig',0):.3f}_s{j.get('seed',1)}.npz"
        if os.path.exists(fn):
            continue
        rng = np.random.default_rng(j.get("seed", 1))
        a = j.get("astig", 0.0); th = rng.uniform(0, 2 * np.pi)
        ch = msetup(sim, "cone-angle", j.get("seed", 1), anchors=("lens", "test_lattice"), dust=j.get("dust", 0.0),
                    opts={"cone_deg": j["cone"], "test_pitch": j["pitch"], "test_fill": j["fill"]},
                    hidden={"A0": [a * math.cos(th), a * math.sin(th)]})
        lx, _, lz = ch["points"]["test_lattice"]
        tp = ch["truth"]["params"]
        sc = scope(sim, ch)
        mag = 0.127 / (1024 * proto["pix"] * 1e-6)
        sc.prepare(lx, lz, mag, y=0.3, detector=proto["det"], spot=proto["spot"], dwell=proto["dwell"], hv=proto["hv"], contrast=proto["contrast"], brightness=proto["brightness"], wd=proto["wd"])
        imgs, metas = [], []
        for k in range(j.get("nframes", proto["nframes"])):
            if k:
                sc.goto(lx + 7.0 * k, lz + 5.0 * k)
            f = sc.grab()
            imgs.append(f.img.astype(np.uint16)); metas.append([f.sx, f.sy, f.pix])
        np.savez_compressed(fn, imgs=np.array(imgs), metas=np.array(metas), truth=json.dumps(tp), job=json.dumps(j), proto=json.dumps(proto),
                            ro=json.dumps({k: v for k, v in sim.readouts().items() if k != "panel"}), ctl=json.dumps(sc.t.controls))
        print(fn.split("/")[-1], "cone", round(math.degrees(tp["cone_angle"]), 2), "pitch", tp["lattice_period"], "d", tp["pillar_diameter"], flush=True)
