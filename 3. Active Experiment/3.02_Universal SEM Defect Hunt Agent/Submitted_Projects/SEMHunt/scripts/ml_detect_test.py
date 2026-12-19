"""Offline test of find_lens / find_patch / fit_square on saved frames (ml_frames.py)."""
import sys, json, glob
import numpy as np
sys.path.insert(0, "src")
from semhunt.scope import Frame
from semhunt.solvers import _metalens as ml
D = "scratch/ml/frames"
for fn in sorted(glob.glob(D + "/patch-*.npz")):
    d = np.load(fn)
    tr = json.loads(str(d["truth"]))
    key = fn.split("/")[-1].split("_")[0]
    dark = key == "patch-etched"
    P = tr["points"]; anc = "patch_etched" if dark else "patch_unetched"
    s = Frame(d["s"].astype(np.float32), *d["s_meta"], 100)
    L = ml.find_lens(s)
    lx, _, lz = P["lens"]; R = tr["params"]["lens_r"] * 1e6
    g = Frame(d["l"].astype(np.float32), *d["l_meta"], 0)
    c = ml.find_patch(g, L, dark) if L else []
    px, _, pz = P[anc]; S = tr["params"]["patch_size"] * 1e6
    line = f"{fn.split('/')[-1]:24s} lens err {np.hypot(L['x']-lx, L['z']-lz):.2f} dr {L['r']-R:+.2f} |"
    if c:
        b = c[0]
        line += f" n {len(c)} patch err {np.hypot(b['x']-px, b['z']-pz):.2f} side {b['side']:.1f}/{S:.0f} sq {b['squareness']:.2f} con {b['contrast']:.1f} ang {np.degrees(b['angle']):.1f}"
        fs = ml.fit_square(g, b["u"], b["v"], b["side"] / g.pix, b["angle"], dark)
        if fs:
            x, z = g.xz(fs["u"], fs["v"])
            line += f" | fit err {np.hypot(x-px, z-pz):.3f} side {fs['side']*g.pix:.3f} ({fs['side']*g.pix/S-1:+.4f}) rms {np.round(fs['rms'],2)}"
    print(line)
