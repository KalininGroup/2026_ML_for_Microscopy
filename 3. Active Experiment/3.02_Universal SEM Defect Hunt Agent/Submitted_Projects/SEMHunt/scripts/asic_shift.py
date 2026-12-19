"""Is the track-crack x error a shift of the whole frame? For each seed: one local run with frames saved, then the M4
line centers of every frame at mag >= 1600 against the layout (446 + (i + 0.5) * pitch, pitch from the truth).
usage: asic_shift.py SEEDS(A-B) ['{cfg}']"""
import sys, os, json, glob
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from plab import PAGE
from semhunt.pagesim.page import PageSim
from semhunt.harness import local_run
from semhunt.scope import Frame
from semhunt.solvers import _asic as A
lo, _, hi = sys.argv[1].partition("-")
cfg = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {"dust": 1.0, "astig": [0.2, 0.7], "flaws": ["particle"], "size": 0.3}
root = "scratch/asic/runs"
with PageSim(PAGE) as sim:
    for seed in range(int(lo), int(hi or lo) + 1):
        r = local_run(sim, "track-crack", seed, root=root, **cfg)
        m = sim.metrics()
        p4 = m["truth"]["m4_pitch"] * 1e6
        tx, _, tz = m["defects"][0]["at"]
        d = sorted(glob.glob(f"{root}/*-local{seed}-track-crack"))[-1]
        out = [f"seed {seed} ans dx {r['answer']['x'] - tx:+.4f} dz {r['answer']['z'] - tz:+.4f} |"]
        for jf in sorted(glob.glob(f"{d}/frames/*.json")):
            meta = json.load(open(jf)); c = meta["controls"]; ro = meta["readouts"]
            if c["mag"] < 1600:
                continue
            img = np.array(Image.open(jf[:-5] + ".png")).astype(np.float32)
            f = Frame(img, c["stageX"] * 1e6, c["stageY"] * 1e6, ro["pixel"] * 1e6, c["mag"])
            G = A.grating_lines(np.median(img, axis=0), 2, img.shape[1] - 2, f.pix)
            xs = np.array([f.xz(u, 0)[0] for u in G["c"]])
            xs = xs[(xs > 446.5) & (xs < 491.5)]
            k = np.round((xs - 446) / p4 - 0.5)
            off = xs - (446 + (k + 0.5) * p4)
            out.append(f"mag {c['mag']:.0f} n {len(off)} off mean {off.mean():+.4f} sd {off.std():.4f}")
        print(" ".join(out), flush=True)
