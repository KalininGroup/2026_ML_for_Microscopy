"""Scan rotation: sign of the image rotation, and the side fit of the unetched patch at mag <= 1030 for several srot."""
import sys, json, os, math
import numpy as np
sys.path.insert(0, "scripts")
from ml_common import msetup, scope, SCR
from lab import preview
from semhunt.pagesim.page import PageSim
from semhunt.solvers import _metalens as ml
from scipy import ndimage as ndi
from plab import PAGE
out = SCR + "/srot"; os.makedirs(out, exist_ok=True)
with PageSim(PAGE) as sim:
    for seed in (3, 5):
        ch = msetup(sim, "patch-unetched", seed, anchors=("lens", "patch_unetched"))
        P = ch["points"]; S = ch["truth"]["params"]["patch_size"] * 1e6
        px, _, pz = P["patch_unetched"]
        sc = scope(sim, ch)
        mag = min(1030, 127000 / (2.4 * S))
        sc.prepare(px, pz, mag, y=0.3, detector="etd", spot=5, dwell=1e-5, hv=sc.quiet_hv(mag, 5, 1e-5), contrast=25, brightness=0)
        for sr in (0.0, 10.0, 22.5, -22.5, 35.0):
            sc.goto(srot=math.radians(sr))
            f = sc.grab()
            sm = ndi.gaussian_filter(f.img, 2)
            m = sm > ml.otsu(sm)
            lab, n = ndi.label(m); sizes = ndi.sum(m, lab, range(1, n + 1)); i = int(np.argmax(sizes)) + 1
            reg = lab == i
            ang = ml.square_angle(reg)
            yy, xx = np.nonzero(reg)
            fs = ml.fit_square(f, xx.mean(), yy.mean(), math.sqrt(reg.sum()), ang, dark=False)
            preview(f.img, f"{out}/s{seed}_srot{sr}.png", size=(512, 384))
            print(seed, sr, "angle", round(math.degrees(ang), 2), "side", [round(s * f.pix / S - 1, 5) for s in fs["sides"]], "mean", round(fs["side"] * f.pix / S - 1, 5),
                  "center px", round(fs["u"] - f.cu, 2), round(fs["v"] - f.cv, 2), "rms", np.round(fs["rms"], 3), "pix", round(f.pix, 4), flush=True)
