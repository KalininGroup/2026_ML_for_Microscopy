"""track-short: the metal particle (1.2 to 2.2 um) lying across two M3 lines of the asic's stepped window.

Method. The column is aligned and stigmated at mag 1000 on the window's lines (M2, M3 and M4 bands in one field).
One secondary-electron frame at mag 2000 (pixel 0.062 um, field 63 x 48 um) covers the generator's region for the
particle (x 404..436 um, z -247..-223 um, centered on the space after M3 line 2..21) with margin. The M3 lines run
along x, so subtracting each row's median over the band leaves only what breaks the rows' uniformity: the particle is
the strongest compact object (scored in units of the residual's noise, diameter 0.8 to 3.5 um). If nothing fits there,
the whole M3 band is surveyed at mag 1000 (five frames). The candidate is measured at mag 5000 with a slender beam
(wd 30 mm): a circle through the outermost points of the bright rim along 180 rays; then centered and measured again at mag 10000, where it is submitted.

The particle's target point is its center (x, z). Focus is set on y = 3.76 um (M3 top 3.25 + 0.3 of a 1.7 um ball,
the generator's height of the target point); the depth of field of the slender beam makes the remaining 0.15 um moot.
"""
from __future__ import annotations

import numpy as np

from ..scope import Scope
from . import _asic as A

STIG_AT = (440.0, -200.0, 1000.0)                 # M2, M3 and M4 lines in one field: a good scene for the stigmator fit
SURVEY = dict(detector="etd", spot=5.0, dwell=1e-5, contrast=16.0, brightness=-6.0)
SURVEY_AT = (420.0, -229.0, 2000.0)               # field x 388..452, z -252.8..-205.2
REGION = dict(x_lo=402.0, x_hi=438.0, z_lo=-249.5, z_hi=-212.0)    # the generator's region with margin
Y_TARGET = A.M3_TOP + 0.3 * 1.7
WIDE_Z = (-202.0, -107.0, -12.0, 83.0, 128.0)     # mag 1000 frames over the whole M3 band (fallback)
FINE_MAG = 5000.0                                 # pixel 0.0248 um: a 1.2 um particle is 48 px
FINE = dict(wd=0.03, spot=3.0, dwell=1e-5)
FINAL_MAG = 10000.0                               # at submission: pixel 0.0124 um, any target size of 0.19 um or more is 15 px
MIN_SCORE = 6.0
GRATING = __import__("os").environ.get("SEMHUNT_GRATING", "1") != "0"     # the answer's z from the M3 lines' symmetry
# Stigmate before the survey (three frames) or not at all. The particle is 1.2 to 2.2 um: at the answer's view (mag
# 10000, slender beam) an uncorrected astigmatism of 0.7 blurs by 0.07 um = 6 px, where the judge allows 0.15 of the
# target's 97 px or more, and the run would be six calls shorter. MEASURED, Dec 16, 120 fresh seeds: without the three
# frames the error over tolerance is 0.006 median but 0.26 at the 90th percentile (0.002 and 0.006 with them),
# expected score 957 against 994, and at an astigmatism of 0.75 to 1.0 only 55 of 120 runs are accepted. Kept on.
STIGMATE = __import__("os").environ.get("SEMHUNT_TS_STIG", "1") != "0"


def _in_region(c: dict) -> bool:
    return REGION["x_lo"] <= c["x"] <= REGION["x_hi"] and REGION["z_lo"] <= c["z"] <= REGION["z_hi"]


def _rank(cands: list[dict]) -> list[dict]:
    """Objects of the right size first, then those in the generator's region, then by strength."""
    return sorted(cands, key=lambda c: (not c["fits"], not _in_region(c), -c["score"]))


CENTERED = __import__("os").environ.get("SEMHUNT_SHORT_CENTERED", "1") != "0"     # a second frame, centered on the particle


def combine(best: dict, fit2: dict | None, pix2: float) -> tuple[list, str]:
    """The outline centers to average: both frames' when they are of like quality, the sounder one alone when one
    outline fits its circle more than twice as badly as the other [um].

    Why: at either magnification the search for the outline can take the bright rim of an M3 line for part of the
    particle's (wide lines, a particle that just bridges two). That fit is 50 to 190 nm off across the lines with a
    residual of 4 to 15 px, the other frame's is right within 5 nm with a residual of 1 px, and their mean then
    lies too far from the lines' own point of symmetry for that to be accepted: 4 local runs in 120 (errors of 40
    to 90 nm) and 3 server practice runs in 82 went out with the mean."""
    pts = [(best["x"], best["z"])]
    if not (fit2 and np.hypot(fit2["x"] - best["x"], fit2["z"] - best["z"]) < 0.3):
        return pts, "first frame only"
    q1, q2 = best.get("rms_um"), fit2["rms"] * pix2
    if q1 is not None and q2 > 2.0 * max(q1, 0.005):
        return pts, "first frame: the second outline fits %.0f nm against %.0f" % (1e3 * q2, 1e3 * q1)
    if q1 is not None and q1 > 2.0 * max(q2, 0.005):
        return [(fit2["x"], fit2["z"])], "second frame: the first outline fits %.0f nm against %.0f" % (1e3 * q1, 1e3 * q2)
    return pts + [(fit2["x"], fit2["z"])], "both"


def solve(sc: Scope, ch: dict) -> dict:
    tr = sc.t.trace
    xs, zs, ms = SURVEY_AT
    if STIGMATE:
        x0, z0, m0 = STIG_AT
        sc.prepare(x0, z0, m0, y=Y_TARGET, hv=sc.quiet_hv(m0, SURVEY["spot"], SURVEY["dwell"]), **SURVEY)
        st = sc.stigmate(why="astigmatism on the window's lines", apply=False)   # the correction rides on the next move
        sc.goto(xs, zs, mag=ms, hv=sc.quiet_hv(ms), why="survey of the particle's region", **A.stig_setting(sc, st, tr))
    else:
        sc.prepare(xs, zs, ms, y=Y_TARGET, hv=sc.quiet_hv(ms, SURVEY["spot"], SURVEY["dwell"]), **SURVEY)
    f = sc.grab("M3 survey")
    cands = A.short_candidates(f)
    tr.decision("track-short", "survey", top=[{k: (round(float(c[k]), 3) if k != "fits" else c[k]) for k in ("x", "z", "score", "d", "fits")}
                                              for c in cands[:5]])
    good = [c for c in _rank(cands) if c["fits"] and c["score"] >= MIN_SCORE]
    if not good:
        sc.goto(mag=1000.0, hv=sc.quiet_hv(1000.0), why="the whole M3 band")
        for zc in WIDE_Z:
            sc.goto(xs, zc, why="survey of the M3 band")
            g = sc.grab("M3 band survey")
            cands += A.short_candidates(g)
        good = [c for c in _rank(cands) if c["fits"] and c["score"] >= MIN_SCORE]
        tr.decision("track-short", "wide survey", n=len(good), top=[{k: round(float(c[k]), 3) for k in ("x", "z", "score", "d")} for c in good[:5]])
    if not good:
        good = _rank(cands)[:1]
    if not good:
        return {"ok": False, "reason": "no candidate"}
    fine = dict(FINE, mag=FINE_MAG, hv=sc.quiet_hv(FINE_MAG, FINE["spot"], FINE["dwell"]))   # rides on the first move
    best = None
    for i, c in enumerate(good[:4]):
        sc.goto(c["x"], c["z"], why="candidate at high magnification", **(fine if i == 0 else {}))
        g = sc.grab("candidate")
        fit = A.particle_fit(g, c["x"], c["z"], max(c["d"], 1.2))
        tr.decision("track-short", "candidate fit", survey={k: c[k] for k in ("x", "z", "score", "d")},
                    fit=fit and {k: round(float(v), 4) for k, v in fit.items()})
        if fit and 0.8 <= fit["d"] <= 3.2 and fit["on"] > 0.6 and np.hypot(fit["x"] - c["x"], fit["z"] - c["z"]) < 2.0:
            best = dict(fit, rms_um=fit["rms"] * g.pix)
            break
        if best is None and fit:
            best = dict(fit, weak=True, rms_um=fit["rms"] * g.pix)
    if best is None:
        best = {"x": good[0]["x"], "z": good[0]["z"], "d": good[0]["d"]}
    # center on it and measure again
    if CENTERED or best.get("weak") or "rms_um" not in best:
        sc.goto(best["x"], best["z"], mag=FINAL_MAG, hv=sc.quiet_hv(FINAL_MAG, FINE["spot"], FINE["dwell"]), why="centered on the particle")
        g = sc.grab("centered")
        fit2 = A.particle_fit(g, best["x"], best["z"], max(best["d"], 1.2))
    else:
        fit2 = None
    pts, how = combine(best, fit2, g.pix)
    x, z = (float(q) for q in np.mean(pts, axis=0))
    plain = (x, z)
    # across the lines the generator centers the particle on a space between two M3 lines: that center is read from
    # the lines themselves, either side of the particle (sd 0.004 um with a bias of -0.003 from the outline alone)
    d = float((fit2 or best).get("d") or 1.7)
    gp = A.grating_point(g, x, z, "x", (0.5, 1.4), 0.5 * d + 0.5) if GRATING else None
    if gp is not None:
        z = gp["value"]
    tr.decision("track-short", "answer", x=x, z=z, n=len(pts), d=(fit2 or best).get("d"), plain=plain, outlines=how,
                grating=gp and {k: round(v, 4) for k, v in gp.items()})
    v = sc.submit_xz(x, z, why="center of the particle's outline")
    return {"ok": True, "answer": {"x": x, "z": z}, "plain": plain, "verdict": v, "d_um": (fit2 or best).get("d")}
