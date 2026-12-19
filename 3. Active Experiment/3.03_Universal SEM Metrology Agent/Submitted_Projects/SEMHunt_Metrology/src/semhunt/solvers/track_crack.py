"""track-crack: the complete break (an open of 0.3 to 0.6 um) in one M4 line of the asic's stepped window.

Method. The M4 band (x 444..492 um) holds 18 to 37 vertical lines, 0.6 to 1.2 um wide. After the column is aligned
and stigmated on those lines (mag 1000), four secondary-electron frames at mag 1600 (pixel 0.0775 um, field 79 x 60 um)
cover the whole band across and z -156..56 um along the lines, which holds the generator's crack range (-150..50).
For every line the mean of its inner columns, minus a running median, is a profile along the line; a break is a short
dark dip in it (matched filter over gap widths of 1 px to 1.2 um, in units of the profile's own noise). A 0.3 um
break scores 10 to 18 (0.2 um: 12 to 14), the strongest dip elsewhere about 5. Candidates are visited at mag 10000 with
a slender beam (wd 30 mm): the break must cut the whole width of one line, its neighbors and the spaces beside it
must be unchanged at the same rows (a scratch crosses several lines), and its length must be 0.12 to 1.8 um. The
answer is the mean of the gap's center in that frame and in one more, centered on it (mag 10000: any target size of
0.19 um or more is 15 px; higher when the gap is shorter than 0.22 um, to make it 18 px).

Settings. ETD at 10 us dwell, spot 5 and the highest voltage that does not charge the specimen (about 1.3 kV at mag
1000): low voltage stops the charging of the insulating window, the long dwell buys back the signal.
"""
from __future__ import annotations

import numpy as np

from ..scope import Scope
from . import _asic as A

STIG_MAG = 1000.0                                 # the stigmator fit is calibrated on the M4 lines at this magnification
SURVEY_MAG = 1600.0
SURVEY = dict(detector="etd", spot=5.0, dwell=1e-5, contrast=16.0, brightness=-6.0)
X_SURVEY = 468.0                                  # center of the M4 band; the field (79 um) holds all of it
Z_MAIN = (-126.5, -75.5, -24.5, 26.5)             # four frames: z -156.4 .. 56.4, 9 um overlaps
Z_OUTER = (-222.0, -180.0, 82.0, 124.0)           # the rest of the window, if the main region has nothing
MIN_SCORE = 7.0                                   # the noise maximum over a frame's lines is about 5
FINAL_MAG = 10000.0                               # pixel 0.0124 um: any "size" of 0.19 um or more is 15 px
PX_PER_GAP = 18.0                                 # at submission the gap (at most 0.3 um counted) spans this many pixels
FINE = dict(wd=0.03, spot=3.0, dwell=1e-5)        # slender beam: alpha 0.0014, the residual astigmatism is harmless
MAX_VISITS = 5
# The survey stops at the first frame that holds a dip of this score or more, and that dip is visited at once (the
# rest of the survey follows only if it does not pass the checks). Server practice, 121 correct runs: the break
# scored 12.2 or more in the survey, the strongest dip elsewhere 7.8 at most. 0 switches this off.
EARLY_SCORE = float(__import__("os").environ.get("SEMHUNT_CRACK_EARLY", "10"))
GRATING = __import__("os").environ.get("SEMHUNT_GRATING", "1") != "0"     # the answer's x from the M4 lines' symmetry


def _merge(cands: list[dict], tol: float = 1.0) -> list[dict]:
    """One entry per place (the survey frames overlap)."""
    out: list[dict] = []
    for c in sorted(cands, key=lambda c: -c["score"]):
        if all(np.hypot(c["x"] - o["x"], c["z"] - o["z"]) > tol for o in out):
            out.append(c)
    return out


def _survey(sc: Scope, zs, tr, first: dict | None = None, pitches: list | None = None, early: float = 0.0,
            done: list | None = None) -> list[dict]:
    """Frames of the M4 band at z centers ``zs``; ``first`` holds control changes to ride on the first move.
    ``pitches`` collects the M4 pitch [um] of each frame. Once two frames agree on it (within 3 %), the later frames
    search the pitch only within +-6 % of it (the full search is most of a frame's computing time). With ``early``
    the survey stops after the first frame that holds a candidate of that score or more (not a scratch); ``done``
    collects the z centers that were imaged."""
    cands = []
    pitches = pitches if pitches is not None else []
    for i, zc in enumerate(zs):
        sc.goto(X_SURVEY, zc, why="survey of the M4 band", **(first if (first and i == 0) else {}))
        f = sc.grab("M4 survey")
        known = _pitch(pitches)
        cs, L = A.crack_candidates(f, p_um=A.pitch_range(known))
        pu = float(L["pitch"] * f.pix)
        if np.isfinite(pu):
            pitches.append(pu)
        for c in cs:
            c["frame_z"] = zc
        cands += cs
        tr.decision("track-crack", "survey frame", z=zc, lines=len(L["c"]), pitch_um=pu,
                    top=[{k: round(float(c[k]), 3) for k in ("x", "z", "score")} for c in cs[:3]])
        if done is not None:
            done.append(zc)
        if early > 0 and any(c["score"] >= early and not _scratch_like(c) for c in cs):
            break
    return _merge(cands)


def _pitch(pitches: list) -> float:
    """The M4 pitch [um] once two frames agree on it, else nan."""
    if len(pitches) >= 2 and abs(pitches[1] - pitches[0]) <= 0.03 * pitches[0]:
        return float(np.median(pitches))
    return float("nan")


def _scratch_like(c: dict) -> bool:
    """A dip that its neighbors share is a mark across several lines, not a break of one line."""
    return bool(c["nb"]) and max(c["nb"]) >= max(6.0, 0.5 * c["score"])


def _look(sc: Scope, x: float, z: float, why: str, p_um=(0.8, 4.0), **extra) -> tuple[dict, object]:
    sc.goto(x, z, why=why, **extra)
    f = sc.grab(why)
    return A.gap_at(f, x, z, p_um=p_um), f


def solve(sc: Scope, ch: dict) -> dict:
    tr = sc.t.trace
    hv = sc.quiet_hv(STIG_MAG, SURVEY["spot"], SURVEY["dwell"])
    sc.prepare(X_SURVEY, -50.0, STIG_MAG, y=A.M4_TOP, hv=hv, **SURVEY)
    st = sc.stigmate(why="astigmatism on the M4 lines", apply=False)      # the correction rides on the next move
    pitches: list = []
    done: list = []
    cands = _survey(sc, Z_MAIN, tr, first=dict(A.stig_setting(sc, st, tr), mag=SURVEY_MAG, hv=sc.quiet_hv(SURVEY_MAG)),
                    pitches=pitches, early=EARLY_SCORE, done=done)
    wd_survey = sc.wd
    good = [c for c in cands if c["score"] >= MIN_SCORE and not _scratch_like(c)]
    if not good:
        cands = _merge(cands + _survey(sc, Z_OUTER, tr, pitches=pitches))
        good = [c for c in cands if c["score"] >= MIN_SCORE and not _scratch_like(c)]
    tr.decision("track-crack", "candidates", n=len(good),
                top=[{k: (round(float(c[k]), 3) if not isinstance(c[k], list) else [round(q, 2) for q in c[k]])
                      for k in ("x", "z", "score", "nb")} for c in cands[:6]])
    if not good:
        good = cands[:1]
    if not good:
        return {"ok": False, "reason": "no candidate"}
    # high magnification, slender beam (the change rides on the first move)
    fine = dict(FINE, mag=FINAL_MAG, hv=sc.quiet_hv(FINAL_MAG, FINE["spot"], FINE["dwell"]))
    p_um = A.pitch_range(_pitch(pitches))
    best, seen, visited = None, [], []

    def visit(todo, p_um):
        for i, c in enumerate(todo):
            g, f = _look(sc, c["x"], c["z"], "candidate at high magnification", p_um=p_um, **(fine if i == 0 else {}))
            tr.decision("track-crack", "candidate check", survey=dict(x=c["x"], z=c["z"], score=c["score"]),
                        **{k: v for k, v in g.items() if k not in ("top", "floor")})
            visited.append(c)
            if "x" in g:
                seen.append((bool(g.get("hard")), int(g.get("n_soft", 0)), c["score"], -len(visited), g))
            if g["ok"]:
                return g
        return None

    best = visit(good[:MAX_VISITS], p_um)
    n_fine, surveyed_again = len(visited), False
    rest = [zc for zc in Z_MAIN if zc not in done]
    if best is None and rest and len(visited) < MAX_VISITS:
        # the survey was cut short for a strong dip that did not pass: the rest of it, at the survey's settings
        tr.decision("track-crack", "the early candidate did not pass: the rest of the survey", frames_left=len(rest))
        back = dict(wd=wd_survey, spot=SURVEY["spot"], dwell=SURVEY["dwell"], mag=SURVEY_MAG, hv=sc.quiet_hv(SURVEY_MAG))
        cands = _merge(cands + _survey(sc, rest, tr, first=back, pitches=pitches))
        surveyed_again = True
        p_um = A.pitch_range(_pitch(pitches))
        good = [c for c in cands if c["score"] >= MIN_SCORE and not _scratch_like(c)
                and all(np.hypot(c["x"] - q["x"], c["z"] - q["z"]) > 1.0 for q in visited)]
        best = visit(good[:MAX_VISITS - len(visited)], p_um)
    if best is None:
        first = (good or visited or cands)[0]
        best = max(seen, key=lambda q: q[:4])[4] if seen else {"x": first["x"], "z": first["z"]}
        tr.decision("track-crack", "no candidate passed every check: answering the best of those seen",
                    answer={k: best.get(k) for k in ("x", "z", "why")})
    # center on the break and measure it again (the mean of the two halves the scatter along the line: answer error
    # mean 0.0069 um against 0.0088 from the first frame alone, seeds 1-16), magnified so that the gap (0.3 um at
    # most counted) spans 18 px or more
    length = float(best.get("length") or 0.3)
    size = float(np.clip(length, 0.15, 0.3))
    mag = float(max(FINAL_MAG, 127000.0 / 1024.0 * PX_PER_GAP / size))
    more = dict(mag=mag, hv=sc.quiet_hv(mag, FINE["spot"], FINE["dwell"])) if mag > FINAL_MAG * 1.01 else {}
    if surveyed_again and len(visited) == n_fine:
        # The rest of the survey left the microscope at the survey's settings, and no new candidate was visited
        # to change them back. The answer frame was then taken at mag 1600, where the break spans 4 to 6 px: the
        # position was right (4 and 7 nm off) and the page refused it as "too small in the image" (local
        # specimens 112077 and 112128: the only strong dip is the break, and a hairline crack on the line beside
        # it fails the neighbors check).
        more = {**fine, **more}
    g2, f2 = _look(sc, best["x"], best["z"], "centered on the break", p_um=p_um, **more)
    pts = [(best["x"], best["z"])]
    if "x" in g2 and np.hypot(g2["x"] - best["x"], g2["z"] - best["z"]) < 0.3:
        pts.append((g2["x"], g2["z"]))
    x, z = (float(q) for q in np.mean(pts, axis=0))
    plain = (x, z)
    # across the line the break's center is the line's center: read from the grating of M4 lines above and below
    # the break (the outline of the line beside the break alone gives sd 0.004 um)
    gp = A.grating_point(f2, x, z, "z", p_um if np.isfinite(p_um[0]) else (0.8, 4.0), 0.5 * length + 0.6) if GRATING else None
    if gp is not None:
        x = gp["value"]
    tr.decision("track-crack", "answer", x=x, z=z, n=len(pts), last={k: g2.get(k) for k in ("x", "z", "length", "ok", "why")}, plain=plain,
                grating=gp and {k: round(v, 4) for k, v in gp.items()})
    v = sc.submit_xz(x, z, why="center of the break")
    return {"ok": True, "answer": {"x": x, "z": z}, "plain": plain, "verdict": v, "length_um": g2.get("length", best.get("length"))}
