"""Choices made between frames: which outline fit of track-short counts, and when a survey may stop early."""
import pytest

from semhunt.solvers import gap_particle as gp
from semhunt.solvers import track_crack as tc
from semhunt.solvers import track_short as ts


# ---- track-short: two outline fits ---------------------------------------------------------------------------------

def _fit(x, z, rms_px):
    return {"x": x, "z": z, "rms": rms_px, "d": 1.5, "on": 0.9}


def test_fits_of_like_quality_are_averaged():
    best = dict(_fit(10.0, 5.0, 1.0), rms_um=1.0 * 0.0249)
    pts, how = ts.combine(best, _fit(10.01, 5.01, 1.5), 0.0124)
    assert len(pts) == 2 and how == "both"


def test_a_poor_second_fit_is_left_out():
    best = dict(_fit(10.0, 5.0, 0.7), rms_um=0.7 * 0.0249)          # 17 nm
    pts, how = ts.combine(best, _fit(10.0, 5.19, 15.4), 0.0124)     # 191 nm
    assert pts == [(10.0, 5.0)] and how.startswith("first frame")


def test_a_poor_first_fit_is_left_out():
    best = dict(_fit(10.0, 5.0, 4.9), rms_um=4.9 * 0.0249)          # 122 nm
    pts, how = ts.combine(best, _fit(10.0, 5.08, 1.1), 0.0124)      # 14 nm
    assert pts == [(10.0, 5.08)] and how.startswith("second frame")


def test_fits_far_apart_or_missing_leave_the_first():
    best = dict(_fit(10.0, 5.0, 1.0), rms_um=0.025)
    assert ts.combine(best, _fit(10.0, 5.4, 1.0), 0.0124)[0] == [(10.0, 5.0)]
    assert ts.combine(best, None, 0.0124)[0] == [(10.0, 5.0)]


def test_two_sharp_fits_are_not_split_by_a_small_difference():
    # both residuals under the 5 nm floor: neither is "twice as bad"
    best = dict(_fit(10.0, 5.0, 0.08), rms_um=0.002)
    pts, how = ts.combine(best, _fit(10.0, 5.0, 0.36), 0.0124)       # 4.5 nm
    assert how == "both"


# ---- stand-in scope --------------------------------------------------------------------------------------------------

class _Trace:
    def __init__(self):
        self.said = []

    def decision(self, stage, message, **data):
        self.said.append((stage, message, data))


class _Frame:
    pix = 0.0775

    def __init__(self, at):
        self.at = at


class _Scope:
    def __init__(self):
        self.moves, self.at = [], None
        self.t = type("T", (), {"trace": _Trace()})()

    def goto(self, x=None, z=None, why="", **extra):
        self.at = (x, z)
        self.moves.append((x, z, dict(extra)))

    def grab(self, why=""):
        return _Frame(self.at)

    def quiet_hv(self, *a, **k):
        return 1000.0


# ---- track-crack: the survey stops at a strong dip ------------------------------------------------------------------

def _crack_frames(monkeypatch, by_z):
    def cands(f, p_um=None):
        cs = [dict(x=468.0 + i, z=f.at[1], score=s, nb=[1.0, 1.0]) for i, s in enumerate(by_z.get(f.at[1], []))]
        return cs, {"pitch": 2.0 / f.pix, "c": [1, 2, 3]}
    monkeypatch.setattr(tc.A, "crack_candidates", cands)


def test_crack_survey_stops_at_the_first_frame_with_a_strong_dip(monkeypatch):
    _crack_frames(monkeypatch, {tc.Z_MAIN[0]: [5.0], tc.Z_MAIN[1]: [14.0, 5.5], tc.Z_MAIN[2]: [6.0]})
    sc, done = _Scope(), []
    out = tc._survey(sc, tc.Z_MAIN, sc.t.trace, early=10.0, done=done)
    assert done == list(tc.Z_MAIN[:2]) and len(sc.moves) == 2
    assert max(c["score"] for c in out) == 14.0


def test_crack_survey_runs_whole_without_a_strong_dip_or_with_the_switch_off(monkeypatch):
    _crack_frames(monkeypatch, {tc.Z_MAIN[0]: [9.0], tc.Z_MAIN[3]: [8.0]})
    sc, done = _Scope(), []
    tc._survey(sc, tc.Z_MAIN, sc.t.trace, early=10.0, done=done)
    assert done == list(tc.Z_MAIN)
    _crack_frames(monkeypatch, {tc.Z_MAIN[0]: [14.0]})
    sc, done = _Scope(), []
    tc._survey(sc, tc.Z_MAIN, sc.t.trace, early=0.0, done=done)
    assert done == list(tc.Z_MAIN)


def test_a_scratch_does_not_stop_the_crack_survey(monkeypatch):
    def cands(f, p_um=None):
        cs = [dict(x=468.0, z=f.at[1], score=14.0, nb=[9.0, 8.0])] if f.at[1] == tc.Z_MAIN[0] else []
        return cs, {"pitch": 2.0 / f.pix, "c": [1, 2, 3]}
    monkeypatch.setattr(tc.A, "crack_candidates", cands)
    sc, done = _Scope(), []
    tc._survey(sc, tc.Z_MAIN, sc.t.trace, early=10.0, done=done)
    assert done == list(tc.Z_MAIN)


# ---- gap-particle: the survey stops at a strong candidate and can be taken up again -----------------------------------

def _gap_tiles(monkeypatch, scores_by_tile):
    n = {"i": -1}

    def grab(sc, why=""):
        n["i"] = int(why.split()[-1]) - 1
        return _Frame(sc.at)

    def detect(f, xa, xb, z_lo, z_hi):
        return [dict(x=f.at[0] + 3.0 * k, z=f.at[1], score=s) for k, s in enumerate(scores_by_tile.get(n["i"], []))]
    monkeypatch.setattr(gp.so, "grab", grab)
    monkeypatch.setattr(gp, "detect_in_tile", detect)


BANKS = [(-1, -160.0, 70.0), (1, 76.0, 70.0)]


def test_gap_survey_stops_at_a_strong_candidate_and_resumes(monkeypatch):
    _gap_tiles(monkeypatch, {0: [6.0], 1: [40.0, 7.0], 2: [6.5], 3: [60.0]})
    sc = _Scope()
    uniq, n, left = gp._survey(sc, BANKS, -50.0, 90.0, gp.MAG_SURVEY, {}, [], early=25.0)
    total = n + left
    assert n == 2 and left >= 1 and uniq[0]["score"] == 40.0
    assert "mag" in sc.moves[0][2] and "mag" not in sc.moves[1][2]           # the settings ride on the first tile only
    # the early candidate was not the particle: the rest, from the next tile on, with the settings written again
    sc2 = _Scope()
    more, n2, left2 = gp._survey(sc2, BANKS, -50.0, 90.0, gp.MAG_SURVEY, {}, [(uniq[0]["x"], uniq[0]["z"])], start=n)
    assert n2 == total - n and left2 == 0
    assert "mag" in sc2.moves[0][2] and sc2.moves[0][2]["dwell"] == gp.DWELL
    assert max(c["score"] for c in more) == 60.0


def test_gap_survey_runs_whole_below_the_threshold(monkeypatch):
    _gap_tiles(monkeypatch, {0: [20.0], 1: [7.0]})
    sc = _Scope()
    uniq, n, left = gp._survey(sc, BANKS, -50.0, 90.0, gp.MAG_SURVEY, {}, [], early=25.0)
    assert left == 0 and n == len(sc.moves) and uniq[0]["score"] == 20.0


# ---- stigmation with too little structure: two more frames ---------------------------------------------------------

def _stig_scope(monkeypatch, modes_by_n):
    from tests.test_ler_and_drift import Drifty, _scope
    from semhunt import vision as vi
    inst = Drifty(drift_um=0.0)
    inst.c.update(stigX=0.1, stigY=-0.2, spot=1.0, hv=1000.0, wd=0.02, focus=0.0199, mag=6200.0)
    calls, ranges, far = [], [], [0.9]
    _stig_scope.ranges, _stig_scope.far = ranges, far

    def fit(imgs, stigs, c_px, spot_px, a_max=0.75):
        calls.append([tuple(s) for s in stigs])
        ranges.append(a_max)
        return {"ok": True, "A0": [0.01 * len(imgs) if a_max == 0.75 else far[0], 0.0], "modes": modes_by_n[len(imgs)]}
    monkeypatch.setattr(vi, "astig_fit", fit)
    return inst, _scope(inst), calls


def test_weak_stigmation_takes_two_more_frames(monkeypatch):
    inst, sc, calls = _stig_scope(monkeypatch, {3: 40, 5: 200})
    r = sc.stigmate(h=0.3, apply=False, weak_modes=120)
    assert [len(c) for c in calls] == [3, 5]
    assert calls[1][3] == pytest.approx((0.1 - 0.3, -0.2)) and calls[1][4] == pytest.approx((0.1, -0.2 - 0.3))
    assert r["modes"] == 200 and r["set"]["stigX"] == -0.05                # the five-frame estimate is the one used
    assert sum(1 for k, _ in inst.log if k == "set") == 4                  # four probe writes, no correction (apply=False)


def test_sound_stigmation_is_left_at_three_frames(monkeypatch):
    inst, sc, calls = _stig_scope(monkeypatch, {3: 300, 5: 999})
    r = sc.stigmate(h=0.3, apply=False, weak_modes=120)
    assert [len(c) for c in calls] == [3] and r["modes"] == 300
    inst, sc, calls = _stig_scope(monkeypatch, {3: 40, 5: 999})
    sc.stigmate(h=0.3, apply=False)                                        # the other tasks do not ask for it
    assert [len(c) for c in calls] == [3]



def test_estimate_at_the_edge_of_the_range_is_fitted_again_wider(monkeypatch):
    from semhunt import vision as vi
    from semhunt.scope import STIG_WIDE
    inst, sc, calls = _stig_scope(monkeypatch, {3: 300})
    monkeypatch.setattr(vi, "astig_fit", lambda imgs, stigs, c_px, spot_px, a_max=0.75:
                        (_stig_scope.ranges.append(a_max), {"ok": True, "A0": [0.74, 0.1] if a_max == 0.75 else [0.93, 0.12], "modes": 300})[1])
    r = sc.stigmate(h=0.3, apply=False)                                    # not asked for: the estimate at the edge stays
    assert _stig_scope.ranges == [0.75] and r["set"] == {"stigX": -0.74, "stigY": -0.1}
    del _stig_scope.ranges[:]
    r = sc.stigmate(h=0.3, apply=False, wide=True)
    assert _stig_scope.ranges == [0.75, STIG_WIDE] and r["set"] == {"stigX": -0.93, "stigY": -0.12}
    # the next pass starts from a setting that far out: the wide range at once, and probe steps that stay in range
    inst.c.update(stigX=-0.93, stigY=0.85)
    sc.t.state()
    del _stig_scope.ranges[:]
    r = sc.stigmate(h=0.3, apply=False, wide=True)
    assert _stig_scope.ranges == [STIG_WIDE]
    assert r["stigs"][1] == pytest.approx((-0.63, 0.85)) and r["stigs"][2] == pytest.approx((-0.93, 0.55))
