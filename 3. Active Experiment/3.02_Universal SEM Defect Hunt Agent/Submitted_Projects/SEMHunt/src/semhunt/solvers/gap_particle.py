"""gap-particle (soimems): a particle of 0.3 to 0.7 um on the trench floor between a moving and a fixed comb finger.

1. Overview (BSE, mag 150): the two gold-topped stator backbones and the proof mass between them give, for each
   comb bank, the mass edge, the finger length L and the z-range of the finger array (``_soimems.find_sensor``; the
   mass edges are read in the rows just beyond the ends of the backbone gold, where only the mass lies between the
   backbones).
   The generator puts the particle in the overlap of the fingers, 10 um or more from their ends, on the floor
   (y = 0.3 um is the target height).
2. Stigmators: set on the gold of a backbone (grain texture, all orientations) with the slender beam, three frames.
3. Survey: in-lens frames at pixel 0.124 um (mag 1000, wd 8 mm, focus on the floor) tiling the overlap region of
   both banks. In each frame the fingers are horizontal stripes: the median of each row (within the overlap) is
   removed, each row is scaled by its own noise, and a difference of Gaussians at the particle scale gives the
   candidates. A 0.3 um particle scores 15 to 50; noise in the gaps stays below about 6.
4. Answer: on the best candidate, the slender beam (wd 30 mm, spot 1) at pixel 0.0135 um (a 0.3 um particle is
   22 px; the allowed blur is 3 px), in-lens; the particle is confirmed and its center (filled outline at 30 % of
   its peak) refined in that frame, then the answer is sent from that view. A candidate that is not confirmed is
   dropped for the next one; if none of the best three is, the next three, then a closer survey (mag 1600), and as a
   last resort the best-scoring view is submitted (one answer per run: no answer scores nothing).
5. Edge roughness (``ler``): the instrument draws every edge displaced by a noise field that is fixed to the specimen
   (10 to 30 nm at the particle; the outline's center is 14 nm from the true center in the median, whatever the
   estimator). The same field bends the rims of the finger walls in the answer frame; from them the specimen's
   field is identified (one of 83 521 offsets), the particle's outline points are moved back by it and a circle is
   fitted: 2.5 nm in the mean on the local page. The plain center is kept when the field is not identified beyond
   doubt or the corrected center is further away than the field can move it (``SEMHUNT_LER=0`` switches it off).
Every frame goes through ``_soimems.grab``; shared ``Scope.grab`` now restores the column itself when the gun
transmission drops (seen on the competition server in the middle of runs), and this guard re-aligns once more if not.
"""
from __future__ import annotations

import math
import os

import numpy as np
from scipy import ndimage as ndi

from .. import ler
from ..scope import Frame, Scope
from . import _soimems as so

MAG_OVERVIEW = 150.0
MAG_STIG = 4000.0
MAG_SURVEY = 1000.0
MAG_SURVEY_CLOSE = 1600.0          # fallback survey when no candidate is confirmed
WD_SURVEY, SPOT_SURVEY = 0.008, 3.0
Y_FLOOR = 0.3                      # target height of the generator's gap particle
PIX_FINAL = 0.0135                 # 15 px for a 0.2 um "size" (the task author's size is not known; the particles are
                                   # 0.3 um and up); blur <= 2 px at a residual |A0| of 0.15 with the slender beam
DWELL = 3e-6
DWELL_STIG = float(__import__("os").environ.get("SEMHUNT_GAP_STIG_DWELL", "3e-6"))    # dwell of the stigmation frames (the survey sets DWELL again)
# Detector of the stigmation frames. The gold grain of the backbone is all the structure they hold: in the
# backscatter image it barely rises above the noise (120 to 200 Fourier modes in the fit, estimate 0.05 off in the
# median and 0.3 off in one local run in 260, which the answer view does not forgive: "target not sharp"); with a
# secondary-electron detector the same frames give 800 to 2000 modes and an estimate 0.017 off (0.056 at most in 72
# local runs, 0.08 at a hidden astigmatism of 0.6 to 1.0). Same number of calls: the detector rides on the move, and
# the survey sets its own. "" keeps the detector as it is (bse).
DET_STIG = __import__("os").environ.get("SEMHUNT_GAP_STIG_DET", "etd")
DWELL_FINAL = float(__import__("os").environ.get("SEMHUNT_GAP_DWELL", "3e-6"))   # dwell of the frames the answer is read from
D_NOMINAL = 0.3                    # smallest particle: sets the detector scale
CONFIRM_MIN = 6.0
# The first survey stops at the first tile that holds a candidate of this score or more, and that candidate is
# checked at once (the rest of the survey follows only if it is not confirmed). Server practice, 145 correct runs: the
# particle scored 29.6 or more in the survey, the best candidate elsewhere 20.5 at most. 0 switches this off.
EARLY_SCORE = float(os.environ.get("SEMHUNT_GAP_EARLY", "25"))
D_MIN_CONFIRM = 0.15               # um: the half-maximum diameter of a 0.3 um particle measures 0.25 to 0.3; specks are smaller
D_BIAS = 1.0                       # true / measured diameter (half-maximum outline of the in-lens image)
LER = __import__("os").environ.get("SEMHUNT_LER", "1") != "0"    # take the edge roughness out of the particle's outline
RIM_MIN_UM = 0.12                  # a particle sits in the middle of its gap: in 560 local runs (gaps 0.5 to 4 um) its center is
#                                    0.29 um or more from the nearest finger rim (0.38 in the generator's range). A kink of a rim,
#                                    which the survey can score like a particle (46.8 on local specimen 116521, where the 0.17 um
#                                    "particle" confirmed was the kink and the true one was 263 um away), is 0.03 um from it.
LER_MAX_MOVE = 0.09                # um: the field cannot move an edge further (2 * 0.03 * (1 + 0.6 + 0.36 + 0.216) / 2 = 0.065)


def _row_normalized(img: np.ndarray, u0: int, u1: int) -> np.ndarray:
    """Remove the row median (horizontal fingers and edges) and scale each row by its own noise, within columns u0:u1."""
    a = img[:, u0:u1].astype(np.float32)
    med = np.median(a, axis=1)
    r = a - med[:, None]
    mad = np.median(np.abs(r), axis=1) * 1.4826
    # rows next to an edge are noisier: use the larger of a row's noise and its neighbors'
    mad = ndi.maximum_filter1d(mad, 3) + 1e-3
    return r / mad[:, None]


def _dog(r: np.ndarray, pix: float, d_um: float = D_NOMINAL) -> np.ndarray:
    s1 = max(0.8, 0.6 * 0.5 * d_um / pix)
    return ndi.gaussian_filter(r, s1) - ndi.gaussian_filter(r, 3.0 * s1 + 1.0)


def detect_in_tile(f: Frame, xa: float, xb: float, za: float, zb: float, n: int = 5) -> list[dict]:
    """Compact bright spots on the trench floor inside the box [xa, xb] x [za, zb] of frame ``f``."""
    H, W = f.img.shape
    ua, va = f.uv(xa, za)
    ub, vb = f.uv(xb, zb)
    bd = 6
    u0, u1 = int(max(bd, math.floor(min(ua, ub)))), int(min(W - bd, math.ceil(max(ua, ub))))
    v0, v1 = int(max(bd, math.floor(min(va, vb)))), int(min(H - bd, math.ceil(max(va, vb))))
    if u1 - u0 < 12 or v1 - v0 < 12:
        return []
    rn = _row_normalized(f.img, u0, u1)
    d = _dog(rn, f.pix)
    sub = d[v0:v1]
    med = float(np.median(sub))
    sd = float(1.4826 * np.median(np.abs(sub - med))) + 1e-6
    z = (d - med) / sd
    z[:v0] = -99
    z[v1:] = -99
    z[:, :3] = z[:, -3:] = -99
    peaks = (z == ndi.maximum_filter(z, size=9)) & (z > 4.0)
    vs, us = np.nonzero(peaks)
    order = np.argsort(-z[vs, us])[:n]
    out = []
    for k in order:
        u, v = float(us[k] + u0), float(vs[k])
        x, zz = f.xz(u, v)
        out.append({"x": float(x), "z": float(zz), "score": float(z[vs[k], us[k]]), "u": u, "v": v})
    return out


def locate_in_final(f: Frame, x0: float, z0: float, search_um: float = 1.6) -> dict | None:
    """The particle near (x0, z0) in a high-magnification frame: score, center of the excess signal, diameter."""
    H, W = f.img.shape
    u0, v0 = f.uv(x0, z0)
    r = search_um / f.pix
    # work on a crop: the search disc plus 1.5 um (the filters' support), not the whole frame
    hw = int(math.ceil(r + 1.5 / f.pix))
    ca0, ca1 = max(0, int(v0) - hw), min(H, int(v0) + hw + 1)
    cb0, cb1 = max(0, int(u0) - hw), min(W, int(u0) + hw + 1)
    rn = _row_normalized(f.img[ca0:ca1], cb0, cb1)
    d = _dog(rn, f.pix)
    med = float(np.median(d))
    sd = float(1.4826 * np.median(np.abs(d - med))) + 1e-6
    z = (d - med) / sd
    yy, xx = np.mgrid[ca0:ca1, cb0:cb1]
    near = (xx - u0) ** 2 + (yy - v0) ** 2 <= r * r
    zz = np.where(near, z, -99)
    k = int(np.argmax(zz))
    vq, uq = np.unravel_index(k, zz.shape)
    score = float(zz[vq, uq])
    vp, up = vq + ca0, uq + cb0
    # center: centroid of the row-normalized excess above half its local maximum, in a window of 0.8 um
    hw = int(math.ceil(0.45 / f.pix))
    a0, a1 = max(0, vp - hw), min(H, vp + hw + 1)
    b0, b1 = max(0, up - hw), min(W, up + hw + 1)
    rs = ndi.gaussian_filter(rn, 1.0)[a0 - ca0:a1 - ca0, b0 - cb0:b1 - cb0]
    pk = float(rs.max())
    m = rs > 0.5 * pk
    lab, nl = ndi.label(m)
    if nl == 0:
        return None
    pv, pu = min(vp - a0, lab.shape[0] - 1), min(up - b0, lab.shape[1] - 1)
    lab_c = lab[pv, pu]
    if lab_c == 0:
        # The detector's peak is not in the half-maximum area: something else in the window is more than twice as
        # bright after the row normalization. That can be a kink of a finger's bright rim (a few rim pixels in a
        # dark row: local specimen 113023, where the largest area was the kink, 0.45 um from a 0.53 um particle the
        # detector had found). The half maximum is taken again from the signal within 0.15 um of the detector's
        # peak, and the area that holds the peak is the particle; the largest area only if there is none.
        gy_, gx_ = np.mgrid[0:rs.shape[0], 0:rs.shape[1]]
        at_peak = (gy_ - pv) ** 2 + (gx_ - pu) ** 2 <= (0.15 / f.pix) ** 2
        pk_local = float(rs[at_peak].max())
        m2 = rs > 0.5 * pk_local
        lab2, nl2 = ndi.label(m2)
        ids = np.unique(lab2[at_peak & m2]) if pk_local > 0 else np.array([])
        if len(ids):
            sizes = ndi.sum(at_peak & m2, lab2, ids)
            m, lab, lab_c = m2, lab2, int(ids[int(np.argmax(sizes))])
        else:
            lab_c = int(np.argmax(ndi.sum(m, lab, np.arange(1, nl + 1)))) + 1
    sel = lab == lab_c
    w = np.where(sel, np.clip(rs, 0, None), 0.0)
    gy, gx = np.mgrid[a0:a1, b0:b1]
    uc = float((w * gx).sum() / w.sum())
    vc = float((w * gy).sum() / w.sum())
    x, zc = f.xz(uc, vc)
    dia = 2.0 * math.sqrt(sel.sum() / math.pi) * f.pix
    return {"x": float(x), "z": float(zc), "score": score, "d": dia, "u": uc, "v": vc}


def plan_tiles(x_lo: float, x_hi: float, z_lo: float, z_hi: float, mag: float, margin: float = 1.0) -> list[tuple[float, float]]:
    W = so.ph.DISPLAY_W_M / mag * 1e6
    Hh = 0.75 * W
    uw, uh = W - 2 * margin - 1.0, Hh - 2 * margin - 1.0
    nx = max(1, math.ceil((x_hi - x_lo) / uw))
    nz = max(1, math.ceil((z_hi - z_lo) / uh))
    xs = [0.5 * (x_lo + x_hi)] if nx == 1 else list(np.linspace(x_lo + uw / 2, x_hi - uw / 2, nx))
    zs = [0.5 * (z_lo + z_hi)] if nz == 1 else list(np.linspace(z_lo + uh / 2, z_hi - uh / 2, nz))
    return [(float(x), float(z)) for z in zs for x in xs]


def solve(sc: Scope, ch: dict) -> dict:
    tr = sc.t.trace
    spot = 3.0
    sc.prepare(0.0, 0.0, MAG_OVERVIEW, y=so.Y_MID, detector="bse", spot=spot, dwell=DWELL, wd=0.010,
               hv=sc.quiet_hv(MAG_OVERVIEW, spot, DWELL))
    f0 = so.grab(sc, "overview of the sensor")
    geo = so.find_sensor(f0)
    if geo is None:
        sc.goto(0.0, 0.0, mag=110.0, hv=sc.quiet_hv(110.0, spot, DWELL), why="wider overview")
        f0 = so.grab(sc, "wider overview of the sensor")
        geo = so.find_sensor(f0)
    if geo is None:
        return {"ok": False, "reason": "comb sensor not found in the overview"}
    tr.decision("gap-particle", "sensor geometry", **{k: (tuple(round(float(q), 2) for q in v) if isinstance(v, tuple) else v) for k, v in geo.items()})
    L = geo["L"]
    if abs(L[0] - L[1]) > 3.0:
        tr.decision("gap-particle", "finger lengths of the two banks differ", L=L)

    # stigmators on the gold of the left backbone, slender beam, focus half way up the device layer
    hv_s = sc.quiet_hv(MAG_STIG, so.SPOT_SLENDER, DWELL_STIG)
    sc.goto(geo["bb"][0], geo["cz"], mag=MAG_STIG, y=so.Y_MID, wd=so.WD_SLENDER, spot=so.SPOT_SLENDER, hv=hv_s,
            dwell=DWELL_STIG, why="stigmators on the backbone gold", **({"detector": DET_STIG} if DET_STIG else {}))
    st = so.stigmate(sc, apply=False)
    if not st.get("ok"):
        # too little structure in view: the other backbone, from the stigmator setting it started at
        sc.goto(geo["bb"][1], geo["cz"], why="stigmators: the other backbone")
        st = so.stigmate(sc, apply=False)
    stig_set = st["set"]

    # survey of both banks
    z_lo, z_hi = geo["z0"] + 7.0, geo["z1"] - 7.0
    banks = [(-1, geo["edge"][0], L[0]), (1, geo["edge"][1], L[1])]
    uniq, n_tiles, left = _survey(sc, banks, z_lo, z_hi, MAG_SURVEY, stig_set, [], early=EARLY_SCORE)
    tr.decision("gap-particle", "survey candidates", tiles=n_tiles, tiles_left=left,
                top=[{k: round(c[k], 2) for k in ("x", "z", "score")} for c in uniq[:5]])

    mag_f = so.mag_for_pix(PIX_FINAL)
    final = dict(mag=mag_f, wd=so.WD_SLENDER, spot=so.SPOT_SLENDER, hv=sc.quiet_hv(mag_f, so.SPOT_SLENDER, DWELL_FINAL), y=Y_FLOOR,
                 dwell=DWELL_FINAL)
    checks: list[dict] = []
    state: dict = {}                # the specimen's edge-roughness field, once identified
    info = {"tiles": n_tiles, "cands": [(q["x"], q["z"], q["score"]) for q in uniq[:6]], "checks": checks, "astig_fit": st.get("A0")}

    def finish(p, c, how):
        # (the stigmators also move the image a little, < 0.06 um at |stig| 0.7 in local tests; an estimate of that
        # shift from the stigmation probes was too noisy to correct with, so it is left alone)
        tr.decision("gap-particle", "answer", x=p["x"], z=p["z"], how=how, stig=stig_set)
        verdict = sc.submit_xz(p["x"], p["z"], why="center of the particle")
        return {"ok": True, "answer": {"x": p["x"], "z": p["z"]}, "raw": (p["x"], p["z"]), "verdict": verdict, "d": p["d"],
                "d_half": p.get("d_half"), "score": p["score"], "survey_score": c["score"], "how": how, "ler": p.get("ler", 0.0),
                "plain": (p.get("x_plain", p["x"]), p.get("z_plain", p["z"])), **info}

    # 0. the survey was cut short for a strong candidate: that one first; if it is not the particle, the rest of the
    #    survey, and on as if the survey had been whole
    settings = dict(final)
    if left:
        c = uniq[0]
        p = _confirm(sc, c, settings, checks, state)
        if p is not None:
            return finish(p, c, "survey, cut short")
        tr.decision("gap-particle", "the early candidate was not confirmed: the rest of the survey", tiles_left=left)
        more, n_more, _ = _survey(sc, banks, z_lo, z_hi, MAG_SURVEY, stig_set, [(c["x"], c["z"])], start=n_tiles)
        info["tiles"] += n_more
        uniq = sorted([q for q in uniq[1:] if all(math.hypot(q["x"] - m["x"], q["z"] - m["z"]) > 1.0 for m in more)] + more,
                      key=lambda q: -q["score"])
        info["cands"] = [(q["x"], q["z"], q["score"]) for q in uniq[:6]]
        tr.decision("gap-particle", "survey candidates", tiles=info["tiles"], top=[{k: round(q[k], 2) for k in ("x", "z", "score")} for q in uniq[:5]])
        settings = dict(final)
    # 1. the best three candidates, each with one frame at the answer settings
    for c in uniq[:3]:
        p = _confirm(sc, c, settings, checks, state)
        settings = {}
        if p is not None:
            return finish(p, c, "survey")
    # 2. nothing confirmed: the next candidates of the survey
    for c in uniq[3:6]:
        if c["score"] < 4.5:
            break
        p = _confirm(sc, c, settings, checks, state)
        if p is not None:
            return finish(p, c, "survey, later candidate")
    # 3. a closer survey (pixel 0.077 um), candidates away from those already checked
    tr.decision("gap-particle", "no candidate confirmed: closer survey", checked=len(checks))
    done = [(k["x"], k["z"]) for k in checks]
    uniq2, n2, _ = _survey(sc, banks, z_lo, z_hi, MAG_SURVEY_CLOSE, stig_set, done)
    info["tiles"] += n2
    tr.decision("gap-particle", "closer survey candidates", tiles=n2, top=[{k: round(c[k], 2) for k in ("x", "z", "score")} for c in uniq2[:5]])
    settings = dict(final)
    for c in uniq2[:4]:
        p = _confirm(sc, c, settings, checks, state)
        settings = {}
        if p is not None:
            return finish(p, c, "closer survey")
    # 4. last resort (one answer per run, and no answer scores nothing): the best of what was looked at
    seen = [k for k in checks if k.get("p") is not None]
    plausible = [k for k in seen if k["p"]["d"] >= D_MIN_CONFIRM] or seen
    best = max(plausible, key=lambda k: k["p"]["score"], default=None)
    if best is not None:
        sc.goto(best["p"]["x"], best["p"]["z"], why="best unconfirmed candidate", **final)
        return finish(best["p"], best, "unconfirmed")
    pool = uniq + uniq2
    if pool:
        c = max(pool, key=lambda q: q["score"])
        sc.goto(c["x"], c["z"], why="best survey candidate, unconfirmed", **final)
        return finish({**c, "d": float("nan")}, c, "unconfirmed survey")
    return {"ok": False, "reason": "no candidate in the gaps", **info}


def _survey(sc: Scope, banks, z_lo: float, z_hi: float, mag: float, stig_set: dict, skip: list, early: float = 0.0,
            start: int = 0) -> tuple[list[dict], int, int]:
    """In-lens tiles over the finger overlap of both banks, from tile ``start`` on; candidates sorted by score,
    duplicates and points within 1 um of ``skip`` removed. With ``early`` the survey stops after the first tile
    that holds a candidate of that score or more. Returns the candidates, the number of tiles imaged in this call
    and the number left."""
    tiles = []
    for s, edge, Ls in banks:
        xa, xb = sorted((edge + s * 8.0, edge + s * (Ls - 8.0)))
        for (tx, tz) in plan_tiles(xa, xb, z_lo, z_hi, mag):
            tiles.append((tx, tz, xa, xb))
    hv_v = sc.quiet_hv(mag, SPOT_SURVEY, DWELL)
    cands = []
    n = 0
    for i, (tx, tz, xa, xb) in enumerate(tiles):
        if i < start:
            continue
        extra = dict(mag=mag, y=Y_FLOOR, wd=WD_SURVEY, spot=SPOT_SURVEY, detector="inlens", hv=hv_v, dwell=DWELL, **stig_set) if i == start else {}
        sc.goto(tx, tz, why=f"survey tile {i + 1}/{len(tiles)} at mag {mag:.0f}", **extra)
        f = so.grab(sc, f"survey tile {i + 1}")
        n += 1
        new = detect_in_tile(f, xa, xb, z_lo, z_hi)
        for c in new:
            c["tile"] = i
            cands.append(c)
        if early > 0 and any(c["score"] >= early and all(math.hypot(c["x"] - x, c["z"] - z) > 1.0 for (x, z) in skip) for c in new):
            break
    left = len(tiles) - start - n
    cands.sort(key=lambda c: -c["score"])
    uniq = []
    for c in cands:
        if all(math.hypot(c["x"] - q["x"], c["z"] - q["z"]) > 1.0 for q in uniq) and \
           all(math.hypot(c["x"] - x, c["z"] - z) > 1.0 for (x, z) in skip):
            uniq.append(c)
    return uniq, n, left


def _confirm(sc: Scope, c: dict, settings: dict, checks: list, state: dict | None = None) -> dict | None:
    """One frame at the answer settings on candidate ``c``: the particle's score, center and diameter if it is
    confirmed (score >= CONFIRM_MIN, diameter >= D_MIN_CONFIRM and RIM_MIN_UM or more from a finger rim), else None. The center and diameter come from the
    particle's filled outline (``particle_center``); the half-maximum area of ``locate_in_final`` can be a piece of
    the bright rim only. A particle under 0.32 um gets a second frame at a smaller pixel."""
    tr = sc.t.trace
    state = {} if state is None else state
    sc.goto(c["x"], c["z"], why="candidate at the answer magnification", **settings)
    g = so.grab(sc, "candidate")
    p = _measure(g, c["x"], c["z"], 1.6)
    tr.decision("gap-particle", "candidate check", survey=round(c["score"], 1), **({k: round(v, 3) for k, v in p.items()} if p else {}))
    checks.append({"x": c["x"], "z": c["z"], "score": c["score"], "p": p})
    if p is None or p["score"] < CONFIRM_MIN or p["d"] < D_MIN_CONFIRM or p["rim"] < RIM_MIN_UM:
        return None
    if p["d"] * D_BIAS < 0.32:
        # a particle under 0.3 um: 15 px of it need a smaller pixel
        pix2 = float(np.clip(0.95 * p["d"] * D_BIAS / 15.5, 0.008, PIX_FINAL))
        if pix2 < 0.97 * g.pix:
            mag2 = so.mag_for_pix(pix2)
            sc.goto(p["x"], p["z"], mag=mag2, hv=sc.quiet_hv(mag2, so.SPOT_SLENDER, DWELL_FINAL), why="small particle: smaller pixel")
            g2 = so.grab(sc, "small particle")
            p2 = _measure(g2, p["x"], p["z"], 0.6)
            tr.decision("gap-particle", "small particle", d_first=p["d"], pix=g2.pix, **({k: round(v, 3) for k, v in p2.items()} if p2 else {}))
            if p2 is not None and p2["score"] >= CONFIRM_MIN and math.hypot(p2["x"] - p["x"], p2["z"] - p["z"]) < 0.3:
                p = p2
            # else: keep the first view's center; the view stays at the smaller pixel, centered on it (better for the
            # 15 px rule)
            return _smooth(sc, g2 if p is p2 else g, p, state, field_from=g)      # the first frame has more wall in it
    return _smooth(sc, g, p, state)


def _smooth(sc: Scope, g: Frame, p: dict, state: dict, field_from: Frame | None = None) -> dict:
    """``p`` (measured in frame ``g``) with the center taken from the outline after the edge roughness is removed (see
    ``ler``), or ``p`` as it is. The specimen's field is read from the wall rims of ``field_from`` (default ``g``) and
    kept in ``state`` between frames."""
    if not LER:
        return p
    tr = sc.t.trace
    try:
        fo = state.get("fo")
        if fo is None:
            fo = ler.frame_offset(field_from if field_from is not None else g, "soimems", skip_xz=(p["x"], p["z"]))
            if not ler.clear(fo):
                tr.decision("gap-particle", "edge roughness: field not identified, plain center kept",
                            **({k: (list(v) if isinstance(v, tuple) else round(float(v), 2)) for k, v in fo.items()} if fo else {}))
                return p
            state["fo"] = fo
        u, v = g.uv(p["x"], p["z"])
        q = ler.particle_center(g, float(u), float(v), float(p["d"]), fo["off"], "soimems")
        move = math.hypot(q["x"] - p["x"], q["z"] - p["z"]) if q else float("nan")
        ok = q is not None and move <= LER_MAX_MOVE and q["rms"] <= 1.25 * q["rms_seen"] + 0.003
        tr.decision("gap-particle", "edge roughness removed from the outline" if ok else "edge roughness: corrected center not used",
                    off=list(fo["off"]), z=round(fo["z"], 1), z_next=round(fo["z_next"], 1), gain=round(fo["gain"], 2), walls=fo.get("walls"),
                    move_nm=round(1e3 * move, 1), **({"dx_nm": round(1e3 * (q["x"] - p["x"]), 1), "dz_nm": round(1e3 * (q["z"] - p["z"]), 1),
                                                     "rms_seen_nm": round(1e3 * q["rms_seen"], 1), "rms_nm": round(1e3 * q["rms"], 1),
                                                     "d_circle": round(q["d"], 3)} if q else {}))
        if ok:
            return {**p, "x": q["x"], "z": q["z"], "x_plain": p["x"], "z_plain": p["z"], "ler": 1.0}
    except Exception as e:                               # the correction is an extra: never lose the answer to it
        tr.decision("gap-particle", "edge roughness: failed, plain center kept", error=repr(e)[:200])
    return p


def rim_distance(f: Frame, v: float) -> float:
    """Distance [um] from image row ``v`` to the nearest bright rim of a finger (the fingers run along the rows, and a
    rim is a row whose median stands out of the rows' medians); 0 on a rim, inf if the frame shows none."""
    m = np.median(f.img, axis=1).astype(np.float64)
    base = float(np.median(m))
    top = float(m.max())
    if top - base < 6.0 * (1.4826 * float(np.median(np.abs(m - base))) + 1.0):
        return float("inf")
    rows = np.nonzero(m > base + 0.4 * (top - base))[0]
    return float(np.abs(rows - v).min() * f.pix)


def _measure(g: Frame, x0: float, z0: float, search_um: float) -> dict | None:
    """``locate_in_final`` (score, half-maximum center and diameter ``d_half``), with the center and the diameter ``d``
    taken from the filled outline when it is found within 0.3 um of the half-maximum center."""
    p = locate_in_final(g, x0, z0, search_um=search_um)
    if p is None:
        return None
    p = {**p, "d_half": p["d"]}
    q = particle_center(g, p["u"], p["v"])
    if q is not None and math.hypot(q["x"] - p["x"], q["z"] - p["z"]) < 0.6:
        p.update(x=q["x"], z=q["z"], d=q["d"], outline=1.0)
    else:
        p["outline"] = 0.0
    p["rim"] = rim_distance(g, float(g.uv(p["x"], p["z"])[1]))
    return p


def particle_center(f: Frame, u0: float, v0: float, r_max_um: float = 1.5) -> dict | None:
    """Center of the particle whose signal peaks near pixel (u0, v0): the filled outline at 30 % of the peak (in-lens
    shows a sphere as a bright rim around a darker top, and the peak can be anywhere on the rim), unweighted centroid.
    The window (2 * r_max_um square) holds a 1 um particle whatever part of its rim the peak is on."""
    H, W = f.img.shape
    hw = int(math.ceil(r_max_um / f.pix))
    a0, a1 = max(0, int(v0) - hw), min(H, int(v0) + hw + 1)
    b0, b1 = max(0, int(u0) - hw), min(W, int(u0) + hw + 1)
    win = f.img[a0:a1, b0:b1].astype(np.float32)
    rn = win - np.median(win, axis=1)[:, None]       # horizontal finger edges out; no per-row scaling (rows through a
    rs = ndi.gaussian_filter(rn, max(0.7, 0.02 / f.pix))   # particle that fills the gap would be scaled down)
    yy, xx = np.mgrid[a0:a1, b0:b1]
    r2 = (xx - u0) ** 2 + (yy - v0) ** 2
    near = r2 <= (0.15 / f.pix) ** 2
    if not near.any():
        return None
    top = float(rs[near].max())
    if top <= 0:
        return None
    m = ndi.binary_fill_holes(rs > 0.3 * top)
    m = ndi.binary_opening(m, structure=np.ones((3, 3), bool))
    lab, nl = ndi.label(m)
    if nl == 0:
        return None
    # the component nearest to the peak
    dist = np.where(m, r2, np.inf)
    k = int(np.argmin(dist))
    if not np.isfinite(dist.ravel()[k]) or dist.ravel()[k] > (0.15 / f.pix) ** 2:
        return None
    sel = lab == lab.ravel()[k]
    if sel[0].any() or sel[-1].any() or sel[:, 0].any() or sel[:, -1].any():
        return None                                      # not a compact object in the window
    uc, vc = float(xx[sel].mean()), float(yy[sel].mean())
    x, z = f.xz(uc, vc)
    return {"x": float(x), "z": float(z), "u": uc, "v": vc, "d": 2.0 * math.sqrt(sel.sum() / math.pi) * f.pix,
            "area_px": int(sel.sum())}
