"""refocus (agent tool): at most MAX_WRITES writes on every branch, and the coarse stig grid reads the live sweeps right."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from microscopy import measure
from microscopy.align.focus import _peak
from microscopy.instrument.fake import FakeInstrument
from microscopy.measure import FOV_M, refocus
from microscopy.measure.stig import MIN_CONTRAST, STIG_COARSE, best_stig, stig_contrast

refocus_mod = importlib.import_module("microscopy.measure.refocus")  # the package attribute is the function

# Live 2026-12-17 stig_sweep scores (runs/live-traces/live-2026-12-17), over main's 16-point grid.
OLD_SWEEP = np.round(np.linspace(-0.6, 0.9, 16), 3)
SHOWN = {  # (scores, main's stigY from the 16 points)
    "grating-pitch 1": ([21784, 37676, 102597, 180336, 109560, 39083, 24172, 15833, 9230, 6540, 5806, 5231, 5105, 4387,
                         4678, 3458], -0.298),
    "grating-pitch 2": ([92199, 175184, 201477, 127625, 62824, 36269, 23358, 16522, 11487, 10116, 6867, 6429, 5747,
                         3164, 3773, 2589], -0.424),
    "pillar": ([3869, 3915, 7546, 5355, 15798, 34945, 34715, 151290, 694146, 1892918, 3704463, 4574238, 2953073,
                1334853, 410328, 74553], 0.485),
    "duty": ([10125, 13868, 22028, 46909, 112818, 434189, 225848, 67656, 31758, 15685, 10032, 7102, 4866, 3416, 2298,
              1708], -0.089),
    "mems-gap": ([19316, 21429, 26796, 35146, 47704, 67141, 98899, 157750, 257263, 424296, 642030, 798530, 773505,
                  593011, 367856, 220932], 0.536),
    "tilt 1": ([3484, 6209, 9052, 14693, 23293, 36210, 57556, 84831, 126755, 162708, 148919, 103465, 67765, 45948, 29838,
                18308], 0.322),
    "tilt 2": ([10493, 12628, 17486, 21695, 33038, 54459, 89353, 159693, 250824, 322897, 306613, 231507, 142665, 80901,
                51126, 33728], 0.332),
}
FLAT = {  # stig did not show (main: contrast < 3)
    "asic-pad": [87262, 103685, 116345, 126754, 130927, 131807, 124694, 115525, 98143, 83837, 69799, 57935, 48647, 42574,
                 37166, 33526],
    "mems-pitch": [1030484, 1045214, 1056942, 1066906, 1068895, 1053110, 1060760, 1040275, 1022265, 981555, 953213,
                   920176, 879691, 828516, 779464, 726063],
    "spiral": [36937, 38525, 35675, 35400, 31653, 30298, 30043, 28044, 28471, 31197, 32589, 35447, 41070, 47624, 51976,
               59035],
    "asic-m1": [6145, 8647, 9138, 11498, 15869, 28450, 49192, 81333, 73719, 89814, 109466, 107684, 89926, 73854, 72122,
                47364],
    "cladding": [2296, 3461, 5517, 8506, 11191, 12750, 15399, 19766, 24912, 34635, 47581, 56317, 48462, 36978, 26508,
                 20673],
    "asic-m3": [6518080, 6895607, 7641382, 8236288, 9100251, 9607586, 9801534, 9698263, 9802322, 9808670, 9888420,
                9919471, 9772602, 9815602, 9774611, 9860364],
}
ON_COARSE = [i for i, v in enumerate(OLD_SWEEP) if np.isclose(STIG_COARSE, v).any()]  # -0.6, -0.3, ... 0.9


def test_coarse_grid_points_lie_on_the_recorded_grid():
    assert [float(OLD_SWEEP[i]) for i in ON_COARSE] == [float(v) for v in STIG_COARSE[1:]]


@pytest.mark.parametrize("name", SHOWN)
def test_coarse_sweep_plus_fine_step_finds_mains_stig_on_live_sweeps(name):
    """0.3 grid -> best_stig -> 0.1 either side (+1 past the end if the best is there), 1/score^2 parabola: refocus
    steps 2 and 4, here at one focus and on the nearest recorded points."""
    y, main = np.asarray(SHOWN[name][0], float), SHOWN[name][1]
    assert stig_contrast(y[ON_COARSE]) >= MIN_CONTRAST
    s1, _ = best_stig(OLD_SWEEP[ON_COARSE], y[ON_COARSE])
    c = int(np.argmin(abs(OLD_SWEEP - s1)))  # nearest recorded point to the coarse estimate
    near = [c - 1, c, c + 1]
    best = max(near, key=lambda i: y[i])
    if best != c:
        near.append(best + (best - c))
    assert abs(_peak(list(OLD_SWEEP[near]), list(y[near])) - main) <= 0.03


@pytest.mark.parametrize("name", FLAT)
def test_coarse_sweep_keeps_mains_does_not_show_verdict(name):
    assert stig_contrast(np.asarray(FLAT[name], float)[ON_COARSE]) < MIN_CONTRAST


def test_two_line_foci_read_as_their_midpoint_on_the_coarse_grid():
    """stig.py's pillar example: peaks at 0.0 and 0.6 at a fixed focus, right value 0.3."""
    s = STIG_COARSE
    y = 1e5 * (np.exp(-(s / 0.1) ** 2) + 0.9 * np.exp(-((s - 0.6) / 0.1) ** 2)) + 1e3
    v, det = best_stig(s, y)
    assert det["two"] and v == pytest.approx(0.3, abs=0.02)


# ---- write budget on the fake --------------------------------------------------------------------------------------

def _view(cid: str, seed: int, hfw: float, d_focus: float, d_stig: float) -> FakeInstrument:
    """Fake on the target at `hfw`, column aligned except focus and stigY (set through the session: no writes)."""
    inst = FakeInstrument.for_challenge(cid, seed)
    s, tr, tg = inst.s, inst.s.scene.truth, inst.s.scene.targets[cid]
    s.set(stageX=tg["x"], stageY=tg["y"], srot=0.0, rot=0.0, tilt=0.0, mag=0.127 / hfw, res="1024x768", dwell=6e-7)
    for k in ("gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY", "stigX"):
        s.c[k] = tr.get(k, 0.0)
    s.c["stigY"] = tr.get("stigY", 0.0) + d_stig
    s.c["focus"] = s.focus_true() + d_focus
    return inst


def _run(inst: FakeInstrument) -> dict:
    from microscopy import trace

    events: list[dict] = []
    real = trace.emit
    w0, mag0 = inst.ledger.writes, inst.controls()["mag"]
    try:
        trace.emit = lambda *a, **k: events.append({"action": a[1], "params": k.get("params", {})}) or {}
        refocus(inst)
    finally:
        trace.emit = real
    end = [e for e in events if e["action"] == "refocus"][-1]["params"]
    assert inst.controls()["mag"] == pytest.approx(mag0)  # always back at the measuring view
    assert end["writes"] == inst.ledger.writes - w0  # the routine's own count matches the ledger
    return {**end, "events": events}


def _scripted_scores(monkeypatch, inst: FakeInstrument, score, significance=lambda s, df: 50.0) -> None:
    """Replace the edge score and its significance by functions of (stigY, focus - start focus)."""
    c, f0 = inst.s.c, float(inst.s.c["focus"])

    def edge(_img):
        s, df = float(c["stigY"]), float(c["focus"]) - f0
        return float(score(s, df)), float(significance(s, df))

    monkeypatch.setattr(refocus_mod, "edge_score", edge)


def test_small_view_stig_shows_within_budget_and_lands_near_truth():
    inst = _view("um-pic-grating-pitch", 1, FOV_M["um-pic-grating-pitch"], 80e-6, 0.3)
    r = _run(inst)
    e = inst.s.errors()
    assert r["branch"] == "stigmated" and r["writes"] <= refocus_mod.MAX_WRITES
    assert abs(e["focus"]) < 6e-6 and abs(e["stigY"]) < 0.03


def test_large_view_stig_shows_within_budget():
    inst = _view("um-pic-grating-pitch", 2, 40e-6, -60e-6, -0.3)  # 40 um >= STIG_FOV_M: no view change
    r = _run(inst)
    assert r["branch"] == "stigmated" and r["writes"] <= refocus_mod.MAX_WRITES
    assert not any("mag" in e["params"] for e in r["events"] if e["action"] == "refocus_step")


def test_large_view_stig_does_not_show_within_budget():
    inst = _view("um-mems-gap", 3, FOV_M["um-mems-gap"], 50e-6, 0.2)  # 200 um: stigY blur well under a pixel
    s0 = inst.controls()["stigY"]
    r = _run(inst)
    assert r["branch"] == "stig does not show" and r["writes"] <= 20
    assert inst.controls()["stigY"] == pytest.approx(s0)


def test_small_view_stig_does_not_show_within_budget(monkeypatch):
    """Focus peak, stigY flat (live ASIC tracks at 30 um): stigmator back where it was, view back, <= 20 writes."""
    inst = _view("um-pic-grating-pitch", 3, FOV_M["um-pic-grating-pitch"], 0.0, 0.0)
    s0, mag0 = inst.controls()["stigY"], inst.controls()["mag"]
    _scripted_scores(monkeypatch, inst, lambda s, df: 1e5 / np.hypot(1.0, (df - 70e-6) / 15e-6) * (1 + 0.05 * s))
    r = _run(inst)
    assert r["branch"] == "stig does not show" and r["writes"] <= 20
    assert inst.controls()["stigY"] == pytest.approx(s0) and inst.controls()["mag"] == pytest.approx(mag0)
    assert r["focus"] - r["focus_start"] == pytest.approx(70e-6, abs=5e-6)


def test_nothing_in_view_restores_everything():
    inst = _view("um-pic-grating-pitch", 4, FOV_M["um-pic-grating-pitch"], 0.0, 0.1)
    inst.s.beam = False  # black frames
    before = {k: inst.controls()[k] for k in ("focus", "stigY", "mag")}
    r = _run(inst)
    assert r["branch"] == "nothing to focus on" and r["writes"] == 17  # coarse focus, stig sweep, all back
    assert {k: inst.controls()[k] for k in before} == pytest.approx(before)


def test_stig_first_when_astigmatism_hides_every_edge(monkeypatch):
    """No edges at any focus with the stigmator where it is (fake um-lens-period seed 4 from stigY 0.35 off): sweep
    the stigmator at the start focus, then focus again with it set."""
    inst = _view("um-pic-grating-pitch", 7, FOV_M["um-pic-grating-pitch"], 0.0, 0.0)
    inst.s.c["stigY"] = -0.5
    peak = lambda s: np.exp(-((s - 0.3) / 0.15) ** 2)
    _scripted_scores(monkeypatch, inst, lambda s, df: 1e5 * peak(s) / np.hypot(1.0, (df - 80e-6) / 30e-6) + 10,
                     significance=lambda s, df: 40 * peak(s) / np.hypot(1.0, (df - 80e-6) / 30e-6))
    r = _run(inst)
    assert r["branch"] == "stig first" and r["writes"] <= 29
    assert r["stigY"] == pytest.approx(0.3, abs=0.05)
    assert r["focus"] - r["focus_start"] == pytest.approx(80e-6, abs=8e-6)


def test_worst_case_every_extension_stays_within_budget(monkeypatch):
    """Scores that make the 'step on while the best is at the end' rules fire (focus always better one way; best focus
    moving 45-55 um with the stig change, like live um-lens-period's +37 um; stigY peaks between grid points and near
    the ends of the range). The routine's worst case is 29 writes and it must be reached here."""
    writes = []
    for slope in (1.0, -1.0):
        for peak in (0.78, -0.75, -0.95, 0.15, 0.62):
            inst = _view("um-pic-grating-pitch", 6, FOV_M["um-pic-grating-pitch"], 0.0, 0.0)
            _scripted_scores(monkeypatch, inst, lambda s, df, slope=slope, peak=peak:
                             1e5 * np.exp(slope * df * 2e4) * (np.exp(-((s - peak) / 0.12) ** 2) + 0.01))
            r = _run(inst)
            assert r["branch"] == "stigmated" and abs(r["stigY"] - peak) < 0.05
            writes.append(r["writes"])
    for peak, shift in ((0.4, 50e-6), (0.72, 55e-6), (0.4, -45e-6)):
        inst = _view("um-pic-grating-pitch", 6, FOV_M["um-pic-grating-pitch"], 0.0, 0.0)
        s0 = inst.controls()["stigY"]

        def coupled(s, df, peak=peak, shift=shift, s0=s0):  # best focus at +shift once stigY is right, 0 at the start
            best_df = shift * (1 - abs(s - peak) / abs(s0 - peak))
            return 1e5 / np.hypot(1.0, (df - best_df) / 10e-6) / np.hypot(0.1, (s - peak) / 0.1)

        _scripted_scores(monkeypatch, inst, coupled)
        r = _run(inst)
        assert r["branch"] == "stigmated" and abs(r["stigY"] - peak) < 0.05
        writes.append(r["writes"])
    assert max(writes) == 29 <= refocus_mod.MAX_WRITES


def test_refocus_is_reachable_from_both_import_paths():
    from microscopy.measure import feature

    assert measure.refocus is feature.refocus is refocus_mod.refocus
    assert feature.STIG_FOV_M == refocus_mod.STIG_FOV_M == 30e-6
