"""The edge-roughness field (semhunt.ler), the grating's point of symmetry, and the charge-drift guard of the scope."""
import numpy as np
import pytest

from semhunt import ler
from semhunt.instrument import Limits, Tracked
from semhunt.scope import Scope, charge_drift_um
from semhunt.solvers import _asic as A
from semhunt.trace import Trace

AMP, LAM = ler.EDGE["soimems"]
PIX = 0.02


def _wall(off, z0, x0=-530.0, n=500, noise=0.0, seed=0):
    """Points on a wall along x at z = z0 on the specimen, as they are seen (what is seen at q belongs at q + warp)."""
    x = x0 + PIX * np.arange(n)
    z = np.full(n, z0)
    for _ in range(4):                                   # seen position: z_seen + warp_z(x, z_seen) = z0
        z = z0 - ler.warp(x, z, off, AMP, LAM, PIX)[1]
    if noise:
        z = z + np.random.default_rng(seed).normal(0.0, noise, n)
    return x, z


def test_equivalent_offsets_give_the_same_field():
    x = np.linspace(-520.0, -500.0, 400)
    z = np.linspace(40.0, 60.0, 400)
    a = ler.warp(x, z, (5, 100), AMP, LAM, PIX)
    b = ler.warp(x, z, (5 + 17 * 3, (100 - 17 * 3) % ler.N), AMP, LAM, PIX)
    assert np.allclose(a[0], b[0], atol=1e-12) and np.allclose(a[1], b[1], atol=1e-12)
    assert ler.canonical((5 + 17 * 3, (100 - 17 * 3) % ler.N)) == (5, 100)
    other = ler.warp(x, z, (6, 100), AMP, LAM, PIX)
    assert np.abs(a[1] - other[1]).max() > 0.005        # a different field is different by nanometers


def test_warp_is_bounded_and_switched_by_the_pixel():
    x = np.linspace(0.0, 30.0, 2000)
    wx, wz = ler.warp(x, 0.3 * x, (3, 7), AMP, LAM, PIX)
    bound = 2 * AMP * 0.5 * (1 + 0.6 + 0.36 + 0.216)
    assert 0.01 < np.abs(wz).max() <= bound and np.abs(wx).max() <= bound
    assert len(ler.octaves(AMP, LAM, 0.02)) == 4 and len(ler.octaves(AMP, LAM, 0.2)) < 4      # coarse pixels drop octaves


@pytest.mark.parametrize("off", [(0, 0), (12, 260), (16, 31)])
def test_offset_found_from_two_walls_and_the_walls_come_out_straight(off):
    xs, zs, part = [], [], []
    for k, z0 in enumerate((49.4, 50.6)):
        x, z = _wall(off, z0, noise=0.004, seed=k)
        xs.append(x), zs.append(z), part.append(np.full(len(x), k))
    x, z, part = np.concatenate(xs), np.concatenate(zs), np.concatenate(part)
    r = np.concatenate([zz - zz.mean() for zz in zs])
    fo = ler.find_offset(x, z, None, r, AMP, LAM, PIX, part=part)
    assert tuple(fo["off"]) == off
    assert fo["z"] < -5.8 and max(fo["z_parts"]) < -3.0 and fo["gain"] > 0.5
    assert ler.clear(fo) and ler.clear(fo, z_max=-4.8, margin=0.3, gain=0.2, parts=-2.5)
    _, zt = ler.unwarp(x, z, fo["off"], AMP, LAM, PIX)
    for k, z0 in enumerate((49.4, 50.6)):
        assert abs(np.median(zt[part == k]) - z0) < 0.0015
        assert zt[part == k].std() < 0.006 < z[part == k].std()


def test_clear_refuses_a_weak_or_one_sided_offset():
    fo = {"off": (1, 2), "z": -5.0, "z_next": -4.5, "gain": 0.4, "z_parts": [-4.4, -1.0]}
    assert not ler.clear(fo)                                                         # the strict rule
    assert not ler.clear(fo, z_max=-4.8, margin=0.3, gain=0.2, parts=-2.5)           # one wall does not agree
    fo["z_parts"] = [-3.4, -3.6]
    assert ler.clear(fo, z_max=-4.8, margin=0.3, gain=0.2, parts=-2.5)
    assert not ler.clear(None)


def test_seed_offset_is_canonical():
    for seed in (1, 601, 12345):
        off = ler.seed_offset(seed)
        assert 0 <= off[0] < 17 and 0 <= off[1] < ler.N and ler.canonical(off) == off


def test_mirror_point_of_a_grating_with_a_flaw_off_to_one_side():
    v = np.arange(400, dtype=float)
    center, pitch = 201.37, 32.0
    prof = 100.0 + 40.0 * np.cos(2 * np.pi * (v - center) / pitch) + 8.0 * np.cos(4 * np.pi * (v - center) / pitch)
    m = A.mirror_point(prof, 203.0, 2.25 * pitch)
    assert m is not None and not m.get("edge") and abs(m["s"] - center) < 0.02 and m["cost"] < 0.02
    assert A.mirror_point(prof, 203.0, 300.0) is None                                 # the window does not fit


# ---- charge drift --------------------------------------------------------------------------------------------------

def test_charge_drift_is_read_from_the_panel_text():
    ro = lambda s: {"panel": {"stageMeta": s}}
    assert charge_drift_um(ro("Z limit ≥ 3.00 mm (touch alarm) · eucentric · charge drift 2.60 µm")) == pytest.approx(2.6)
    assert charge_drift_um(ro("eucentric · charge drift 48.0 nm")) == pytest.approx(0.048)
    assert charge_drift_um(ro("eucentric · charge drift 1.25 mm")) == pytest.approx(1250.0)
    assert charge_drift_um(ro("Z limit ≥ 3.00 mm (touch alarm) · eucentric")) == 0.0
    assert charge_drift_um({}) == 0.0


class Drifty:
    """An instrument that reports a charge drift until 'home' is called; 'home' also moves the stage and the working
    distance, as the real action does."""

    def __init__(self, drift_um=7.3, actions=("home",)):
        self.c = {"mag": 100.0, "dwell": 1e-6, "res": "1024x768", "reduced": False, "rsize": 25, "stageX": 1e-4, "stageY": -2.8e-4,
                  "wd": 0.03, "focus": 0.0299, "brightness": -4.0}
        self.t, self.drift, self.actions, self.log = 0.0, drift_um, list(actions), []

    def _ro(self):
        s = "Z limit ≥ 3.00 mm (touch alarm) · eucentric" + (f" · charge drift {self.drift:.2f} µm" if self.drift > 0 else "")
        return {"t": self.t, "frameTime": 0.8, "gunTransmission": 1.0, "charging": False, "panel": {"stageMeta": s}}

    def set(self, **v):
        self.c.update(v)
        self.log.append(("set", dict(v)))
        return {"ok": True, "applied": v, "errors": {}}

    def act(self, name):
        self.log.append(("act", name))
        if name == "home":
            self.drift = 0.0
            self.c.update(stageX=0.0, stageY=0.0, wd=0.01)
        return {"ok": True}

    def wait(self, s):
        self.t += s
        self.log.append(("wait", round(s, 3)))
        return {"ok": True, "t": self.t, "readouts": self._ro(), "controls": dict(self.c)}

    def state(self): return {"readouts": self._ro(), "controls": dict(self.c)}
    def schema(self): return {"actions": list(self.actions), "controls": {}}
    def image(self): return np.zeros((768, 1024), np.uint16)


def _scope(inst, limit=0.02):
    t = Tracked(inst, Limits(), Trace(None), timing="wall")
    t.state()
    sc = Scope(t)
    sc.drift_max_um = limit
    return sc


def test_a_drifting_frame_is_taken_again_after_home_and_the_controls_come_back():
    inst = Drifty()
    sc = _scope(inst)
    sc.t.set(stageX=1e-4, stageY=-2.8e-4, mag=100.0, wd=0.03, focus=0.0299)      # what the run has written so far
    f = sc.grab("survey")
    kinds = [k for k, _ in inst.log]
    assert ("act", "home") in inst.log and kinds.count("act") == 1
    i = inst.log.index(("act", "home"))
    far = inst.log[i + 1][1]
    assert far["mag"] == 20000.0 and abs(far["stageX"] - 1e-4) == pytest.approx(3e-4) and abs(far["stageY"] + 2.8e-4) == pytest.approx(3e-4)
    assert inst.log[i + 2] == ("wait", 0.1)
    back = inst.log[i + 3][1]
    assert back["stageX"] == pytest.approx(1e-4) and back["stageY"] == pytest.approx(-2.8e-4) and back["wd"] == 0.03 and back["mag"] == 100.0
    assert (inst.c["stageX"], inst.c["wd"], inst.c["mag"]) == (pytest.approx(1e-4), 0.03, 100.0)
    assert f.meta["drift_um"] == 0.0 and sc.drift_seen_um == pytest.approx(7.3) and sc.drift_cleared == 1
    assert f.sx == pytest.approx(100.0) and f.mag == 100.0


def test_small_drift_and_switched_off_guard_leave_the_frame_alone():
    inst = Drifty(drift_um=0.01)
    sc = _scope(inst, limit=0.02)
    sc.grab("view")
    assert not any(k == "act" for k, _ in inst.log) and sc.drift_seen_um == pytest.approx(0.01)
    inst = Drifty(drift_um=9.0)
    sc = _scope(inst, limit=None)
    f = sc.grab("view")
    assert not any(k == "act" for k, _ in inst.log) and f.meta["drift_um"] == pytest.approx(9.0)


def test_without_home_the_drift_is_recorded_and_the_run_goes_on():
    inst = Drifty(actions=("freeze", "resume"))
    sc = _scope(inst)
    f = sc.grab("view")
    assert not any(k == "act" for k, _ in inst.log)
    assert f.meta["drift_um"] == pytest.approx(7.3) and sc.drift_cleared == 0


def test_task_limits():
    from semhunt.harness import drift_limit_um
    assert drift_limit_um("gap-particle") == pytest.approx(0.0045)
    assert drift_limit_um("patch-etched") == pytest.approx(0.03)
    assert drift_limit_um("particle-size") == 0.3 and drift_limit_um("cone-angle") == 0.3


# ---- the alignment's writes and overlapped waits ---------------------------------------------------------------

class Aligner(Drifty):
    """Enough of the panel for ``Scope.prepare``: crossover read-out, transmission and the two meters."""

    def __init__(self):
        super().__init__(drift_um=0.0)
        self.c.update(spot=3.0, gtX=0.0, gtY=0.0, gsX=0.0, gsY=0.0, apX=0.0, apY=0.0, scX=0.0, scY=0.0)

    def _ro(self):
        ro = super()._ro()
        ro.update(xover=[0.1, -0.2], pixel=1e-8)
        ro["panel"].update(apMeta="tilt ≈ 0.50 mrad", scMeta="shift ≈ 1.5 px")
        return ro


def _overlap_at_each_write(monkeypatch, env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    sc = _scope(Aligner())
    t = sc.t
    seen, orig = [], t.set
    t.set = lambda why="", **v: (seen.append(t.overlap), orig(why=why, **v))[1]
    t.overlap = True                     # as the harness sets it for a server run with SEMHUNT_OVERLAP=1
    sc.prepare(10.0, 20.0, 300.0, y=1.0)
    return seen, t.overlap


def test_the_last_alignment_write_is_never_overlapped(monkeypatch):
    seen, after = _overlap_at_each_write(monkeypatch, {"SEMHUNT_OVERLAP_ALIGN": "1"})
    assert seen == [True, True, False]   # the frame wait behind the third write cannot land in the probe state
    assert after is True                 # and the solver's own pairs are overlapped again


def test_the_alignment_is_written_in_order_by_default(monkeypatch):
    monkeypatch.delenv("SEMHUNT_OVERLAP_ALIGN", raising=False)
    seen, after = _overlap_at_each_write(monkeypatch, {})
    assert seen == [False, False, False] and after is True
