"""The agent's refocus tool: focus + stigmator (stigY) for the current view in at most MAX_WRITES (30) writes.

WHY: main's routine (align.autofocus x 3-4 around a 16-point stigY sweep, then autofocus + autostig again at the
measuring view) cost 39-71 writes and 36-63 frames per call in the scored runs of 2026-12-17; two runs called it
twice, hit the 180-action budget mid-call and submitted nothing. Its steps, read from those 14 runs' traces
(runs/live-traces/live-2026-12-17), were mostly redundant:
- the measuring-view autofocus after a good 30 um sweep moved the focus 0-1 um (6 calls), autostig there moved stigY
  0.001-0.015 (0.06 once, where the sweep peaked at its -0.6 edge) and the last 3-step autofocus 0-3 um;
- when stig did not show at 30 um it did not show at the measuring view either (5 of 5 repeat sweeps);
- the 16-point stigY sweep: 6 of its points (0.3 apart) + 3-4 around the estimate (0.1 apart) give the same stigY
  within 0.023 on the 7 shown sweeps with an inner peak, and the same show / does-not-show verdict on all 26 recorded
  sweeps (stig.py, tests/test_measure_refocus.py).
So stigY is refined once, at the stig view, and the measuring view gets one 3-frame focus check (main: 19 frames).
Every write here also carries whatever the next frame needs (a set with several controls is ONE write): the view
change rides on the first focus frame, each estimate on the first frame of the next scan, the way back on the last set.

HOW (writes, worst case; view = STIG_FOV_M if the current view is smaller, else the current view):
1. coarse focus, 9 frames over +-160 um (40 um apart, as main), the first also sets the view          9
2. stigY at STIG_COARSE (7 points, -0.9 .. 0.9), at the coarse focus                                     7
   stig does not show (contrast < MIN_CONTRAST, or no real edges at the best point): 3 focus frames +-10 um
   with stigY back, then focus and view back                                                             +4 = 20
3. stigY estimate (stig.best_stig: two line foci -> midpoint), refocus +-20 um, up to 2 more 20 um steps while the
   best frame is at the end (live um-lens-period: the stig change moved best focus 37 um)                 3-5
4. stigY 0.1 either side of the estimate at the new focus (+1 step past the end), 1/score^2 parabola       3-4
5. back at the measuring view, focus +-5 um (main's last refine spacing; main's measuring-view autofocus after it
   moved 0-1 um live), then set the focus                                                                3+1
   total                                                                                                 <= 29
No edges at all in step 1 (edge significance < FOCUS_MIN_SIGNIFICANCE): stigY sweep at the best-scoring coarse focus
(main also swept regardless); flat -> everything back (9+7+1 = 17); else coarse focus again with the stigmator set,
+-10 um, back (9+7+9+3+1 = 29).
"""

from __future__ import annotations

import numpy as np

from microscopy import config, trace
from microscopy.align.focus import FOCUS_MAX, FOCUS_MIN, _peak, edge_score
from microscopy.instrument import Instrument
from microscopy.measure.stig import MIN_CONTRAST, STIG_COARSE, best_stig, stig_contrast
from microscopy.outage import keep_trying

STIG_FOV_M = 30e-6  # stig shows here when it shows at all (live: 30 um sweeps peaked, measuring-view repeats did not)
WEAK_PEAK_CONTRAST = 1.25  # best / median for a peak inside the sweep range (see sweep)
MAX_WRITES = 30  # contract with the agent's budget table (config.TOOL_WRITES["refocus"])
COARSE_SPAN, COARSE_STEPS = 160e-6, 9  # main's first autofocus; live moves reached 130-170 um
NOSTIG_REFINE = 10e-6  # main's refine spacing after the coarse focus (40 um / 4)
REFOCUS_STEP, REFOCUS_EXTRA = 20e-6, 2  # after the stig change: live moves -24..+37 um
STIG_FINE = 0.1  # a peak is ~0.2 wide (stig.py)
FINE_FOCUS = 5e-6  # main's last refine spacing (20 um / 4)


class _Scan:
    """Frames at given controls, one write each (the controls and the frame together); counts writes and frames."""

    def __init__(self, inst: Instrument):
        self.inst, self.writes, self.frames = inst, 0, 0

    def set(self, what: str, **controls: float) -> None:
        keep_trying(lambda: self.inst.set(**controls), what)
        self.writes += 1

    def look(self, what: str, **controls: float) -> tuple[float, float]:
        def step() -> np.ndarray:
            self.inst.set(**controls)
            return self.inst.acquire()[0]

        img = keep_trying(step, what)
        self.writes += 1
        self.frames += 1
        score, sure = edge_score(img)
        trace.emit("measure", "refocus_step", params={**controls, "score": score, "significance": sure})
        return score, sure


def _clip_focus(f: float) -> float:
    return float(np.clip(f, FOCUS_MIN, FOCUS_MAX))


def _best(x: list[float], y: list[float]) -> float:
    """Peak of a scan: align.focus._peak (1/score^2 parabola over the best reading and its neighbours) if there are
    three distinct readings, else the best reading (scan cut short at the end of a control's range)."""
    return _peak(x, y) if len(x) >= 3 else float(x[int(np.argmax(y))])


def _seen(f: float, tried: list[float]) -> bool:
    return any(abs(f - t) < 1e-7 for t in tried)


def _focus_scan(sc: _Scan, focuses: list[float], first: dict, tried: list, scores: list) -> float:
    """Look at each focus not yet in `tried` (the first look also sets `first`); append to tried/scores; return the
    best significance. A repeated focus (clipped at the range end, or a fitted peak on a reading) would make the
    parabola fit degenerate and costs a write for nothing."""
    best_sure = -np.inf
    for f in focuses:
        if _seen(f, tried):
            continue
        score, sure = sc.look("focus frame", focus=f, **first)
        first = {}
        tried.append(f)
        scores.append(score)
        best_sure = max(best_sure, sure)
    if first:  # every focus was a repeat: still apply the controls that were to ride along
        sc.set("setting the stigmator", **first)
    return best_sure


def refocus(inst: Instrument) -> None:
    """Focus and stigmate (stigY) the current view; at most MAX_WRITES writes. See the module docstring."""
    c = keep_trying(inst.controls, "reading the view")
    mag0, f0, s0 = float(c["mag"]), float(c["focus"]), float(c["stigY"])
    small = 0.127 / mag0 < STIG_FOV_M
    view = {"mag": 0.127 / STIG_FOV_M} if small else {}
    back = {"mag": mag0} if small else {}
    sc = _Scan(inst)

    def done(branch: str, focus: float, stig: float, why: str, **extra) -> None:
        trace.emit("measure", "refocus", params={"branch": branch, "focus": focus, "focus_start": f0, "stigY": stig,
                                                 "stigY_start": s0, "writes": sc.writes, "frames": sc.frames, **extra},
                   why=why)

    def sweep(first: dict) -> tuple[list[float], bool, dict]:
        """Coarse stigY sweep. Stig shows if best / median >= MIN_CONTRAST and the best frame's edges are real
        (significance >= FOCUS_MIN_SIGNIFICANCE): on noise, most scores clip to 0 and best / median explodes."""
        looks = [sc.look("stigmator sweep", stigY=float(v), **(first if k == 0 else {}))
                 for k, v in enumerate(STIG_COARSE)]
        ys = [score for score, _ in looks]
        contrast, sure = stig_contrast(ys), looks[int(np.argmax(ys))][1]
        # Scored runs 2026-12-17: every fine-feature run whose sweep found a peak was right, every run where it
        # "did not show" was wrong. Two of the refused sweeps had a real peak inside the range at low contrast
        # (M2 1.32 at +0.3..+0.6, tilt height 1.80 at +0.3; accepted sweeps on the same specimens landed at +0.45 and
        # +0.34). A flat sweep read 1.03, so 1.25 with the best point not at either end keeps noise out.
        i = int(np.argmax(ys))
        inside = 0 < i < len(ys) - 1
        shows = (sure >= config.FOCUS_MIN_SIGNIFICANCE
                 and (contrast >= MIN_CONTRAST or (inside and contrast >= WEAK_PEAK_CONTRAST)))
        return ys, shows, {"stigs": [float(v) for v in STIG_COARSE], "scores": [round(v) for v in ys],
                           "contrast": contrast, "significance": sure}

    def stig_from(ys: list[float], info: dict) -> float:
        s1, det = best_stig(STIG_COARSE, np.array(ys))
        s1 = float(np.clip(s1, -1.0, 1.0))
        trace.emit("measure", "stig_sweep", params={"stigY": s1, **det, **info, "writes": sc.writes},
                   why="midpoint of the two line foci" if det["two"] else "single peak")
        return s1

    def no_stig(info: dict) -> None:
        trace.emit("measure", "stig_sweep", params={"stigY": s0, **info, "writes": sc.writes},
                   why="stig does not show at this view: stigmator left as it was")

    # 1. coarse focus
    tried: list[float] = []
    scores: list[float] = []
    coarse = [_clip_focus(f) for f in np.linspace(f0 - COARSE_SPAN, f0 + COARSE_SPAN, COARSE_STEPS)]
    if _focus_scan(sc, coarse, view, tried, scores) < config.FOCUS_MIN_SIGNIFICANCE:
        # Astigmatism alone can blur every edge away (fake lens views 100 um and stigY 0.35 off; main swept the
        # stigmator regardless here): sweep it at the best-scoring coarse focus, and if it shows, focus again.
        ys, shows, info = sweep({"focus": tried[int(np.argmax(scores))]})
        if not shows:
            no_stig(info)
            sc.set("restoring the focus, stigmator and view", focus=f0, stigY=s0, **back)
            return done("nothing to focus on", f0, s0, "no edges in view: focus, stigmator and view left as they were")
        s1 = stig_from(ys, info)
        tried, scores = [], []
        if _focus_scan(sc, coarse, {"stigY": s1}, tried, scores) < config.FOCUS_MIN_SIGNIFICANCE:
            sc.set("restoring the focus and view", focus=f0, **back)
            return done("stig only", f0, s1, f"stigY {s0:+.2f} -> {s1:+.2f}; still no edges to focus on")
        f1 = _best(tried, scores)
        _focus_scan(sc, [_clip_focus(f1 + d) for d in (-NOSTIG_REFINE, 0.0, NOSTIG_REFINE)], {}, tried, scores)
        f = _best(tried, scores)
        sc.set("focus and view back", focus=f, **back)
        return done("stig first", f, s1, f"focus {(f - f0) * 1e6:+.0f} um, stigY {s0:+.2f} -> {s1:+.2f}",
                    contrast=info["contrast"])
    f1 = _best(tried, scores)

    # 2. coarse stigY sweep at f1
    ys, shows, info = sweep({"focus": f1})
    if not shows:
        no_stig(info)
        # stig back; refine the coarse focus as main's first autofocus did (+-10 um)
        _focus_scan(sc, [_clip_focus(f1 + d) for d in (-NOSTIG_REFINE, 0.0, NOSTIG_REFINE)], {"stigY": s0},
                    tried, scores)
        f = _best(tried, scores)
        sc.set("focus and view back", focus=f, **back)
        return done("stig does not show", f, s0, f"focus {(f - f0) * 1e6:+.0f} um; stigmator left as it was",
                    contrast=info["contrast"])
    s1 = stig_from(ys, info)

    # 3. refocus at s1: +-20 um, stepping on while the best frame is at an end
    tried, scores = [], []
    _focus_scan(sc, [_clip_focus(f1 + d) for d in (-REFOCUS_STEP, 0.0, REFOCUS_STEP)], {"stigY": s1}, tried, scores)
    for _ in range(REFOCUS_EXTRA):
        i = int(np.argmax(scores))
        if tried[i] not in (min(tried), max(tried)):
            break
        nxt = _clip_focus(tried[i] + (REFOCUS_STEP if tried[i] == max(tried) else -REFOCUS_STEP))
        if _seen(nxt, tried):  # at the end of the focus range
            break
        _focus_scan(sc, [nxt], {}, tried, scores)
    f2 = _best(tried, scores)

    # 4. fine stigY at f2
    st: list[float] = []
    ss: list[float] = []
    for k, v in enumerate(round(float(np.clip(s1 + d, -1.0, 1.0)), 3) for d in (-STIG_FINE, 0.0, STIG_FINE)):
        if v not in st:
            st.append(v)
            ss.append(sc.look("stigmator fine", stigY=v, **({"focus": f2} if k == 0 else {}))[0])
    i = int(np.argmax(ss))
    if st[i] in (min(st), max(st)):
        v = round(float(np.clip(st[i] + (STIG_FINE if st[i] == max(st) else -STIG_FINE), -1.0, 1.0)), 3)
        if v not in st:
            st.append(v)
            ss.append(sc.look("stigmator fine", stigY=v)[0])
    s2 = float(np.clip(_best(st, ss), -1.0, 1.0))
    trace.emit("measure", "stig_fine", params={"stigY": s2, "stigs": st, "scores": [round(v) for v in ss],
                                               "writes": sc.writes})

    # 5. fine focus at the measuring view (the way back rides on its first frame), where focus matters and the
    # score is the most sensitive to it; f2 stands if there is nothing to focus on there (live ASIC M1 at 21000x)
    tried, scores = [], []
    sure = _focus_scan(sc, [_clip_focus(f2 + d) for d in (-FINE_FOCUS, 0.0, FINE_FOCUS)], {"stigY": s2, **back},
                       tried, scores)
    f3 = _best(tried, scores) if sure >= config.FOCUS_MIN_SIGNIFICANCE else f2
    sc.set("setting the focus", focus=f3)
    done("stigmated", f3, s2, f"focus {(f3 - f0) * 1e6:+.0f} um, stigY {s0:+.2f} -> {s2:+.2f}",
         contrast=info["contrast"])
