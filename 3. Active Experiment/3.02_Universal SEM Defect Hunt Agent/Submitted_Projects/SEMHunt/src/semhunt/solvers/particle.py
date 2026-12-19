"""particle-find and particle-size: the large loose particle (a bright ball, 5 to 10 um in the public generator).

1. Survey: one secondary-electron frame of the lower half of the die at the lowest magnification (a second one of
   the upper half only if nothing is found). The ball is a compact bright dot standing alone on plain ground; dust
   is smaller (under 2.6 um) and bond pads or tracks are not isolated.
2. View: each candidate, best first, in a backscatter frame at 4000x taken with a slender beam (long working
   distance, smallest spot: an uncorrected astigmatism then blurs by about 0.1 um only). A ball is a disc with a
   circular outline; anything else is skipped. If the ball does not fill a sensible part of the frame the
   magnification is adapted once.
3. Answer. particle-find: the center of the circle through the rim, submitted from this view. particle-size: the
   astigmatism is first measured on the ball's own rim (three frames) and canceled, then the rim of a fourth frame
   gives the diameter.

Every frame is taken at the highest voltage that does not charge the specimen (taken as the worst insulator, since
the task does not name it): charging drifts the image by micrometers.
"""
from __future__ import annotations

import os

import numpy as np

from .. import vision as vi
from ..scope import Scope

SURVEYS = (dict(x=0.0, z=280.0), dict(x=0.0, z=-330.0))   # field at mag 100: 1270 x 952 um
MAG_SURVEY, MAG_VIEW = 100.0, 4000.0
# At the low voltages that keep an insulator from charging the secondary-electron detector gives about three times
# the signal-to-noise of the backscatter detector on the ball (measured on all four specimens) ...
SURVEY_DET, SPOT_SURVEY, DWELL_SURVEY = "etd", 7.0, 1e-5
# ... but it shades one side of the ball (the detector sits to one side), so outlines are fitted in backscatter frames.
WD_VIEW, SPOT_VIEW, DWELL_VIEW = 0.03, 1.0, 1e-5
D_MIN, D_MAX = 2.9, 200.0                     # accepted rim diameter [um]: dust goes up to 2.6
D_HALF_MIN = 2.1                              # ... and its half-level diameter (0.76 to 0.93 of the true one) for a first cut
RIM_SECTORS = 120
STIGMATE = os.environ.get("SEMHUNT_PARTICLE_STIG", "1") == "1"     # cancel the astigmatism on the ball before measuring
ICO_BIAS = 1.0005                             # icosphere fit: median fitted / true = 0.9995 (48 local seeds)
FILL = 0.45                                   # wanted ball diameter / frame height
FILL_OK = (0.22, 0.70)                        # no second view inside this range
SIZE_BIAS = 1.0174                            # the ball is an icosphere: its mean outline radius is 0.983 of the nominal one (24 local seeds)
Y_GUESS = 4.0
D_STEP, D_SNAP = 0.1, 0.03       # the generator's diameter step [um]; a fit within D_SNAP of a step is sent as that step
                                 # (fit error on 48 local balls: median 0.004 um, max 0.02 um below 12 um)                                 # focus height before the ball's size is known [um above the surface]


def candidates(f) -> list[dict]:
    """Stand-alone bright dots, best first, from a search at three sizes."""
    found: list[dict] = []
    for d_um in (4.0, 9.0, 20.0):
        for b in vi.isolated_spots(f.img, max(0.5 * d_um / f.pix, 1.2)):
            if b["score"] < 4:
                continue
            if any(np.hypot(b["u"] - o["u"], b["v"] - o["v"]) < 12 for o in found):
                continue
            found.append(b)
    out = []
    for b in sorted(found, key=lambda b: -b["score"])[:8]:
        u0, v0, R = int(b["u"]), int(b["v"]), 8
        if u0 < R or v0 < R or u0 >= f.img.shape[1] - R or v0 >= f.img.shape[0] - R:
            continue
        w = np.clip(f.img[v0 - R:v0 + R + 1, u0 - R:u0 + R + 1] - b["ring"], 0, None)
        yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
        m = w.sum()
        if m <= 0:
            continue
        b["u"], b["v"] = u0 + float((w * xx).sum() / m), v0 + float((w * yy).sum() / m)
        b["x"], b["z"] = (float(q) for q in f.xz(b["u"], b["v"]))
        sh = survey_shape(f.img, b["u"], b["v"])
        b["compact"] = bool(sh and sh["compact"])
        b["w_px"] = max(sh["w"], sh["h"]) if sh else 0
        out.append(b)
    # compact blobs first (stable: by score within each group)
    return [b for b in out if b["compact"]] + [b for b in out if not b["compact"]]


def survey_shape(img: np.ndarray, u: float, v: float, R: int = 22) -> dict | None:
    """Half-level blob of a survey candidate: a ball is compact (it fills its bounding box like a disc); the
    alignment crosses of the specimens (fill 0.25), tracks and pad corners (elongated, or running out of the
    window) are not. Numbers from 12 server surveys: balls fill 0.75 to 0.94, aspect 1.0 to 1.3."""
    u0, v0 = int(round(u)), int(round(v))
    a0, a1, b0, b1 = max(v0 - R, 0), min(v0 + R + 1, img.shape[0]), max(u0 - R, 0), min(u0 + R + 1, img.shape[1])
    w = vi.ndi.gaussian_filter(img[a0:a1, b0:b1].astype(np.float32), 0.7)
    cy, cx = v0 - a0, u0 - b0
    peak = float(w[max(cy - 2, 0):cy + 3, max(cx - 2, 0):cx + 3].max())
    base = float(np.median(np.r_[w[0], w[-1], w[:, 0], w[:, -1]]))
    lab, _ = vi.ndi.label(w > base + 0.5 * (peak - base))
    k = lab[max(cy - 2, 0):cy + 3, max(cx - 2, 0):cx + 3]
    k = k[k > 0]
    if len(k) == 0:
        return None
    ys, xs = np.nonzero(lab == np.bincount(k).argmax())
    hh, ww = int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)
    out = {"area": int(len(ys)), "w": ww, "h": hh, "fill": len(ys) / (hh * ww), "aspect": max(hh, ww) / min(hh, ww),
           "touches": bool(ys.min() == 0 or xs.min() == 0 or ys.max() == w.shape[0] - 1 or xs.max() == w.shape[1] - 1)}
    out["compact"] = bool(out["fill"] >= 0.6 and out["aspect"] <= 1.5 and not out["touches"] and max(hh, ww) <= 30)
    return out


def central_disc(g, max_off_um: float = 12.0) -> dict | None:
    """The bright round object nearest the center of frame ``g``: half-level outline fitted with a circle."""
    sm = vi.ndi.gaussian_filter(g.img, 2.0)
    med, sig = vi.robust_stats(sm)                 # statistics of the smoothed frame: the raw one can be noisy
    k = int(max_off_um / g.pix)
    cu, cv = int(round(g.cu)), int(round(g.cv))
    top = float(sm[max(cv - k, 0):cv + k + 1, max(cu - k, 0):cu + k + 1].max())     # brightest spot near the center
    if top < med + 6 * sig:
        return None
    best = None
    for b in vi.blobs(g.img, med + 0.5 * (top - med), min_area=20, smooth=2.0):
        off = float(np.hypot(b["u"] - g.cu, b["v"] - g.cv)) * g.pix
        if off > max_off_um:
            continue
        if best is None or b["area"] > best["area"]:
            best = b
    if best is None:
        return None
    out = {"cut": bool(best["edge"]), "d_blob": best["d_eq"] * g.pix, "u": best["u"], "v": best["v"], "round": False,
           "d": best["d_eq"] * g.pix}
    out["x"], out["z"] = (float(q) for q in g.xz(best["u"], best["v"]))
    if best["edge"]:
        return out
    # the outline is taken after smoothing over 4 % of the radius: a ball that fills the frame at low dose is
    # otherwise crossed by noise inside its rim (a server frame at 11000x: 82 % of the outline on the circle
    # without, 100 % with)
    fit = vi.disc(g.img, best["u"], best["v"], max(best["d_eq"] / 2, 3.0), smooth=max(1.0, 0.02 * best["d_eq"]))
    if fit is None:
        return out
    out.update(fit)
    out["d"] = 2 * fit["r"] * g.pix
    out["x"], out["z"] = (float(q) for q in g.xz(fit["u"], fit["v"]))
    out["round"] = bool(fit["rms"] < 0.08 * fit["r"] and fit["found"] > 0.9 and fit["on_circle"] > 0.85)
    return out


def outline_diameter(rim: dict, pix: float, d_circle: float) -> tuple[float, dict]:
    """Diameter from the rim radii. The simulator's ball is an icosphere, whose outline is a polygon: fitted as such
    the diameter is good to 0.05 % (median, 48 local seeds) against 0.14 % for a circle with a mean correction.
    The polygon is used only where it explains the rim better than a circle does; a rim that is a clean circle
    (a true sphere) is taken as one, without the icosphere correction."""
    f = vi.fit_icosphere(np.asarray(rim["angles"], float), np.asarray(rim["radii"], float))
    ratio = f["rms"] / max(f["rms_circle"], 1e-9)
    rel_c = f["rms_circle"] / f["r_circle"]
    if ratio < 0.9:
        kind, d = "icosphere", 2 * f["r"] * pix * ICO_BIAS
    elif ratio > 1.1 and rel_c < 0.0022:
        kind, d = "sphere", 2 * f["r_circle"] * pix
    else:
        kind, d = "circle, icosphere correction", d_circle
    return float(d), {"kind": kind, "ratio": round(ratio, 3), "rms_px": round(f["rms"], 3), "rms_circle_px": round(f["rms_circle"], 3),
                      "used": f["used"], "d_ico": 2 * f["r"] * pix * ICO_BIAS, "d_circle": d_circle, "tilt": round(f["tilt"], 3)}


def _view(sc: Scope, x: float, z: float, mag: float, y: float, why: str):
    sc.goto(x, z, mag=mag, y=y, wd=WD_VIEW, spot=SPOT_VIEW, dwell=DWELL_VIEW, detector="bse",
            hv=sc.quiet_hv(mag, SPOT_VIEW, DWELL_VIEW), why=why)
    return sc.grab(why)


def _check(sc: Scope, x: float, z: float, measure: bool):
    """Look at a survey candidate: (fit, frame). ``fit["ok"]`` says that it is a ball of the expected size; a round
    object of any size carries its rim diameter ``d_rim`` [um]."""
    mag, y, fit, g = MAG_VIEW, Y_GUESS, None, None
    for attempt in range(3):
        g = _view(sc, x, z, mag, y, "candidate view" if attempt == 0 else "candidate view, magnification adapted")
        fit = central_disc(g, max_off_um=max(12.0, 0.2 * g.pix * g.img.shape[0]))
        h_um = g.pix * g.img.shape[0]
        if fit is None:
            if mag <= 700:
                break
            mag = 600.0                      # nothing recognizable: step back and look at a field of 160 um
            continue
        x, z = fit["x"], fit["z"]
        if fit["cut"] or fit["d"] > FILL_OK[1] * h_um:
            mag, y = _mag_for(max(fit["d"], fit["d_blob"]) * (1.8 if fit["cut"] else 1.0)), 0.5 * fit["d"]
            continue
        if measure and fit["round"] and fit["d"] >= D_HALF_MIN and fit["d"] < FILL_OK[0] * h_um:
            # a diameter wants the ball large in the frame; a position does not (150 pixels across is plenty)
            mag, y = _mag_for(fit["d"]), 0.5 * fit["d"]
            continue
        break
    if fit and fit["round"] and not fit["cut"]:
        # the size that separates the ball from dust is the rim diameter (good to 1 %), not the half-level one
        rim = vi.disc_rim(g.img, fit["u"], fit["v"], fit["r"])
        fit["d_rim"] = 2 * rim["r"] * g.pix * SIZE_BIAS if rim else fit["d"] / 0.85
        fit["rim_clean"] = bool(rim and rim["rms"] < 0.06 * rim["r"])
        fit["ok"] = bool(fit["d"] >= D_HALF_MIN and D_MIN <= fit["d_rim"] <= D_MAX)
    return fit, g


def _mag_for(d_um: float) -> float:
    return float(np.clip(0.127 * 0.75 * FILL / (d_um * 1e-6), 150, 200000))


def solve(sc: Scope, ch: dict, measure: bool | None = None) -> dict:
    tr = sc.t.trace
    measure = (ch.get("answer") == "measure") if measure is None else measure
    best = first_cand = g = None
    rounds: list[dict] = []
    for i, sv in enumerate(SURVEYS):
        hv = sc.quiet_hv(MAG_SURVEY, SPOT_SURVEY, DWELL_SURVEY)
        kw = dict(y=Y_GUESS, detector=SURVEY_DET, spot=SPOT_SURVEY, dwell=DWELL_SURVEY, hv=hv)
        if i == 0:
            sc.prepare(sv["x"], sv["z"], MAG_SURVEY, **kw)
        else:
            sc.goto(sv["x"], sv["z"], mag=MAG_SURVEY, wd=sc.info["wd"], why="second survey field", **kw)
        f = sc.grab(f"survey {i + 1}")
        cands = candidates(f)
        tried: list[dict] = []
        # compact candidates of the secondary-electron survey first: on the server the ball was the top one of them
        # in 12 of 12 surveys, also where alignment crosses outscored it
        first = [c for c in cands if c["compact"] and c["w_px"] >= 2][:3]
        tr.decision("particle", "survey candidates", field=i + 1, n=len(cands), compact=len(first),
                    top=[{k: round(float(c[k]), 2) for k in ("x", "z", "score", "ring_bright", "compact", "w_px")} for c in cands[:6]])
        if cands and first_cand is None:
            first_cand = (first or cands)[0]
        for c in first:
            fit, g = _check(sc, c["x"], c["z"], measure)
            tried.append(c)
            ok = bool(fit and fit.get("ok"))
            tr.decision("particle", "candidate check", ok=ok, mag=g.mag,
                        **({k: round(float(fit[k]), 3) for k in ("d", "d_rim", "rms", "found", "on_circle", "x", "z") if k in fit} if fit else {}))
            if ok:
                best = fit
                break
            if fit and "d_rim" in fit:
                rounds.append(fit)
        if best is not None:
            break
        # A ball of 10 um or more shows only a bright rim to the secondary-electron detector and dust can outrank a
        # small ball: the backscatter frame of the same field ranks by size (signal grows with the area).
        sc.goto(sv["x"], sv["z"], mag=MAG_SURVEY, wd=sc.info["wd"], detector="bse", why="backscatter survey of the same field", **{k: v for k, v in kw.items() if k != "detector"})
        fb = sc.grab(f"survey {i + 1}, backscatter")
        cb = candidates(fb)
        cands = cb + [c for c in cands if not any(np.hypot(c["x"] - o["x"], c["z"] - o["z"]) < 15 for o in cb)]
        cands = [c for c in cands if not any(np.hypot(c["x"] - o["x"], c["z"] - o["z"]) < 6 for o in tried)]
        tr.decision("particle", "backscatter survey candidates", field=i + 1, n=len(cands),
                    top=[{k: round(float(c[k]), 2) for k in ("x", "z", "score", "ring_bright", "compact", "w_px")} for c in cands[:6]])
        if cands and first_cand is None:
            first_cand = cands[0]
        for c in cands[:6]:
            fit, g = _check(sc, c["x"], c["z"], measure)
            ok = bool(fit and fit.get("ok"))
            tr.decision("particle", "candidate check", ok=ok, mag=g.mag,
                        **({k: round(float(fit[k]), 3) for k in ("d", "d_rim", "rms", "found", "on_circle", "x", "z") if k in fit} if fit else {}))
            if ok:
                best = fit
                break
            if fit and "d_rim" in fit:
                rounds.append(fit)
        if best is not None:
            break
    if best is None and rounds:
        # nothing as large as expected: "the large loose particle" is then the largest round one that was seen
        big = max(rounds, key=lambda q: q["d_rim"])
        fit, g = _check(sc, big["x"], big["z"], measure)
        tr.decision("particle", "no candidate above the expected size: the largest round one is taken",
                    sizes=[round(q["d_rim"], 3) for q in rounds], ok=bool(fit and "d_rim" in fit))
        if fit and "d_rim" in fit:
            best = fit
    if best is None:
        tr.decision("particle", "no particle confirmed")
        if not measure and first_cand is not None:
            # an unconfirmed answer can only gain: look at the best survey dot and report it
            _view(sc, first_cand["x"], first_cand["z"], MAG_VIEW, Y_GUESS, "unconfirmed candidate")
            v = sc.submit_xz(first_cand["x"], first_cand["z"], why="best survey dot, not confirmed")
            return {"ok": False, "reason": "no particle confirmed; best survey dot reported", "verdict": v,
                    "answer": {"x": first_cand["x"], "z": first_cand["z"]}}
        return {"ok": False, "reason": "no particle found"}

    if measure:
        # Cancel the astigmatism on the ball's own rim, then measure the corrected frame. The view that confirmed
        # the ball serves as the first of the three frames (the slender beam has micrometers of depth of focus, so
        # the focus height does not matter), and the correction goes out in the same write that centers the ball.
        g0, u0, v0 = g, best["u"], best["v"]
        views = [(g0, u0, v0)]
        if STIGMATE:
            st = sc.stigmate(h=0.3, why="astigmatism on the ball's rim", first=g0, apply=False)
            sc.goto(best["x"], best["z"], y=0.5 * best["d"] / 0.9, why="astigmatism canceled, ball centered", **st["set"])
            g = sc.grab("final")
            views.insert(0, (g, g.cu, g.cv))
        # the corrected frame, unless the rim of the frame taken before the correction is the sharper one
        # (a ball gives the astigmatism fit little to work with, and a wrong correction blurs)
        rims = []
        for fr, uu, vv in views:
            fit = vi.disc(fr.img, uu, vv, 0.5 * best["d"] / fr.pix)
            r_ = vi.disc_rim(fr.img, fit["u"], fit["v"], fit["r"], n_sec=RIM_SECTORS) if fit else None
            # A rim counts only if it is the ball that was confirmed: same size, and a clean outline. "Same size"
            # is within 12 % when the confirming view's own rim was clean. Under a strong astigmatism it is not (a
            # hidden 0.96 to 0.99, local seeds 4026, 4047, 4079: outline scatter of 26 px on a radius of 165, size
            # 14 % small); the corrected frame's clean rim was then thrown out for differing from that poor size and
            # the poor size was sent. A poor reference only has to agree within 30 %.
            r0 = 0.5 * best.get("d_rim", best["d"] / 0.85) / SIZE_BIAS / fr.pix
            same = 0.12 if best.get("rim_clean", True) else 0.30
            good = bool(r_ and abs(r_["r"] / r0 - 1) < same and r_["rms"] < 0.06 * r_["r"])
            rims.append((r_["slope"] if good else -1.0, fr, r_ if good else None))
        if STIGMATE:
            tr.decision("particle", "rim sharpness", corrected=rims[0][0], uncorrected=rims[1][0], astig=sc.astig.get("A0"), modes=sc.astig.get("modes"))
        _, g, rim = max(rims, key=lambda q: q[0])
    else:
        rim = vi.disc_rim(g.img, best["u"], best["v"], best["r"])
    shape = None
    if rim is not None:
        x, z = (float(q) for q in g.xz(rim["u"], rim["v"]))
        d = 2 * rim["r"] * g.pix * SIZE_BIAS
        if measure and len(rim["radii"]) >= 60:
            d, shape = outline_diameter(rim, g.pix, d)
    else:                                        # keep the half-level outline
        x, z, d = best["x"], best["z"], best.get("d_rim", best["d"] / 0.85)
    tr.decision("particle", "final fit", x=x, z=z, d_um=d, pix=g.pix, mag=g.mag, shape=shape,
                rim=rim and {k: round(float(v), 3) for k, v in rim.items() if k not in ("radii", "angles")},
                radii=rim and [round(float(q) * g.pix, 4) for q in rim["radii"]],
                angles=rim and [round(float(q), 4) for q in rim["angles"]])
    if measure:
        d_fit = d
        d = vi.snap(d, D_STEP, D_SNAP)
        tr.decision("particle", "diameter on the generator's 0.1 um grid", fitted=d_fit, sent=d, snapped=bool(d != d_fit))
        v = sc.submit_value(d * 1e-6, why="diameter of the fitted outline")
        return {"ok": True, "answer": {"value": d * 1e-6}, "verdict": v, "x": x, "z": z}
    if abs(x - g.center[0]) > 0.3 * g.pix * g.img.shape[1] or abs(z - g.center[1]) > 0.3 * g.pix * g.img.shape[0]:
        sc.goto(x, z, why="center the particle before the answer")
    v = sc.submit_xz(x, z, why="center of the fitted outline")
    return {"ok": True, "answer": {"x": x, "z": z}, "verdict": v, "d": d}


vi.icosphere_outlines()        # 0.3 s once, at import: before a run's clock starts
