"""Server cone-angle runs against local renders of the same lattice (pitch, fill and cone on the generator's grids).

    python scripts/cone_twin.py <server run folder> <pitch> <fill> <cone,cone,...> [seed]
Prints, for each candidate cone, the local bank fit and the mismatch between the server's folded pillar profile and
the local one (after gain and offset), next to the mismatch between two local renders of the same lattice.
"""
import sys, json, glob
import numpy as np
from PIL import Image
from plab import PAGE
from semhunt.pagesim.page import PageSim
from semhunt.harness import local_run
from semhunt.solvers import _metalens as ml, cone
from semhunt import physics as ph


def server_profile(d):
    parts = []
    for j in sorted(glob.glob(d + "/frames/*.json")):
        c = json.load(open(j))["controls"]
        if abs(c["mag"] - 31005.86) > 1 or c.get("detector") != "inlens" or abs(c["dwell"] - 1e-5) > 1e-7:
            continue
        img = np.asarray(Image.open(j[:-5] + ".png")).astype(np.float32)
        pix = 0.127 / c["mag"] / 1024 * 1e6 * ph.field_scale(c["wd"], c["focus"])
        parts.append(ml.frame_profile(img, pix, p_hint_um=parts[0]["pitch_um"] if parts else None))
    return ml.combine_profiles(parts)


def mismatch(a, b, hi):
    """rms of a - (g * b + o) over r in [2, hi] nm, weighted by a's pixel counts."""
    m = (a["r"] >= 2) & (a["r"] <= hi)
    t = np.interp(a["r"][m], b["r"], b["p"])
    w = a["n"][m]; sw = np.sqrt(w)
    A = np.c_[t, np.ones_like(t)]
    sol, *_ = np.linalg.lstsq(A * sw[:, None], a["p"][m] * sw, rcond=None)
    e = a["p"][m] - A @ sol
    return float(np.sqrt((w * e * e).sum() / w.sum())), float(sol[0])


if __name__ == "__main__":
    d, pitch, fill = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    cones = [float(x) for x in sys.argv[4].split(",")]
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 11
    sp = server_profile(d)
    fs = cone.bank().fit(sp["r"], sp["p"], sp["n"], sp["pitch_um"], blur=True)
    hi = min(0.5 * pitch * 1000 - 2, pitch * fill / 2 * 1000 + 170)
    print("server: pitch %.4f fit rad %.4f cone %.3f blur %.1f cost %.0f (rms %.0f)" % (sp["pitch_um"], fs["rad"], fs["cone"], fs["blur"], fs["cost"], fs["cost"] ** 0.5), flush=True)
    stash = {}
    orig = ml.combine_profiles

    def comb(parts, **kw):
        pr = orig(parts, **kw); stash["pr"] = pr; return pr
    ml.combine_profiles = comb
    with PageSim(PAGE) as sim:
        prev = None
        for cdeg in cones:
            for rep in range(2):
                r = local_run(sim, "cone-angle", seed + rep, dust=0.0, astig=(0.545, 0.545), opts={"test_pitch": pitch, "test_fill": fill, "cone_deg": cdeg})
                lp = stash["pr"]; f = r.get("fit") or {}
                ms, g = mismatch(sp, lp, hi)
                line = "cone %.1f seed %d: local fit cone %.3f rad %.4f blur %.1f rms %.0f | server vs local rms %.0f gain %.3f" % (
                    cdeg, seed + rep, f.get("cone", float("nan")), f.get("rad", float("nan")), f.get("blur", float("nan")), f.get("cost", 0) ** 0.5, ms, g)
                if rep == 1:
                    line += " | local vs local rms %.0f" % mismatch(prev, lp, hi)[0]
                prev = lp
                print(line, flush=True)
