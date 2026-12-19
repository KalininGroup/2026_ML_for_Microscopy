"""pad-crack: a slot with a dust ball lying on it is seen as two dark runs; they are joined when the joined length
is one the generator makes (a whole number of um from 15 to 35)."""
import numpy as np
import pytest

from semhunt.scope import Frame
from semhunt.solvers import _soimems as so
from semhunt.solvers import pad_crack as pc

PIX = 0.1


def _frame(length_um, ball_at_um=None, ball_d_um=1.6, along="z", seed=0):
    """Gold with a dark slot of 1.4 um through the frame's center; ``ball_at_um``: a bright ball on the slot, this far
    from the slot's low end."""
    rng = np.random.default_rng(seed)
    img = 30000.0 + rng.normal(0.0, 1500.0, (768, 1024))
    v, u = np.mgrid[:768, :1024].astype(float)
    a, c = (v, u) if along == "z" else (u, v)                        # along and across coordinates [px]
    a0, c0 = (383.5, 511.5) if along == "z" else (511.5, 383.5)
    half = 0.5 * length_um / PIX
    slot = (np.abs(a - a0) <= half) & (np.abs(c - c0) <= 0.7 / PIX)
    img[slot] = 9000.0 + rng.normal(0.0, 600.0, int(slot.sum()))
    if ball_at_um is not None:
        ball = np.hypot(a - (a0 - half + ball_at_um / PIX), c - c0) <= 0.5 * ball_d_um / PIX
        img[ball] = 26000.0 + rng.normal(0.0, 1500.0, int(ball.sum()))
    return Frame(img.astype(np.float32), 520.0, -150.0, PIX, 1240.0)


@pytest.mark.parametrize("along", ["z", "x"])
def test_a_slot_cut_by_a_dust_ball_is_joined(along):
    f = _frame(24.0, ball_at_um=6.5, along=along)
    plain = pc._measure(f, (f.cu, f.cv), along)
    assert plain["len"] < 17.2                                       # one piece only: its center is 3.6 um off or more
    m = pc._measure(f, (f.cu, f.cv), along, bridge=True)
    assert m["pieces"] == 2 and m["len"] == pytest.approx(24.0, abs=0.2)
    assert (m["x"], m["z"]) == (pytest.approx(-520.0, abs=0.08), pytest.approx(150.0, abs=0.08))
    # the measurement may start on the short piece as well (its trough can be the deepest point)
    k = 0 if along == "x" else 1
    p = [f.cu, f.cv]
    p[k] -= 100.0
    m = pc._measure(f, tuple(p), along, bridge=True)
    assert m["pieces"] == 2 and m["len"] == pytest.approx(24.0, abs=0.2)


def test_a_whole_slot_and_a_joined_length_that_no_slot_has_are_left_alone():
    f = _frame(24.0)
    m = pc._measure(f, (f.cu, f.cv), "z", bridge=True)
    assert m["pieces"] == 1 and m["len"] == pytest.approx(24.0, abs=0.15)
    f = _frame(24.5, ball_at_um=6.5)                                 # joined: 24.5 um, not a length the generator makes
    m = pc._measure(f, (f.cu, f.cv), "z", bridge=True)
    assert m["pieces"] == 1 and m["len"] < 18.0


def test_bridge_needs_a_piece_and_a_short_gap():
    f = _frame(24.0, ball_at_um=6.5, ball_d_um=4.5)                  # a gap of more than BRIDGE_UM
    e = so.crack_extent(f.img, f.pix, f.cu, f.cv, "z", half_len_um=45.0, bridge_um=pc.BRIDGE_UM)
    assert e["pieces"] == 1
    f = _frame(24.0, ball_at_um=1.5)                                 # what is left beyond the ball is under piece_um
    e = so.crack_extent(f.img, f.pix, f.cu, f.cv, "z", half_len_um=45.0, bridge_um=pc.BRIDGE_UM)
    assert e["pieces"] == 1
    assert pc.whole_len(23.9) and pc.whole_len(15.2) and not pc.whole_len(16.43) and not pc.whole_len(13.0) and not pc.whole_len(36.0)


def test_three_blurred_frames_get_a_fourth_at_the_estimated_setting(monkeypatch):
    from tests.test_ler_and_drift import Drifty, _scope
    inst = Drifty(drift_um=0.0)
    inst.c.update(stigX=0.0, stigY=0.0, spot=1.0, hv=1000.0, wd=0.02, focus=0.0199, mag=6200.0)
    sc = _scope(inst)
    fits = [{"ok": True, "A0": [-0.44, 0.62], "modes": 147}, {"ok": True, "A0": [-0.53, 0.34], "modes": 300}]
    seen = []
    monkeypatch.setattr(so, "astig_fit_fast", lambda imgs, stigs, c_px, spot_px: (seen.append([tuple(q) for q in stigs]), dict(fits[len(seen) - 1]))[1])
    monkeypatch.setattr(so, "grab", lambda sc, why="": Frame(np.zeros((768, 1024), np.float32), 0.0, 0.0, 0.02, 6200.0))
    monkeypatch.setattr(so, "STIG_VERIFY_PX", 2.7)
    monkeypatch.setattr(so.ph, "alpha_rad", lambda spot, wd: 5.47 * 0.02 / 150.0)       # 5.47 px of blur for |A0 + s| = 1
    r = so.stigmate(sc, apply=False)
    # estimate (-0.44, 0.62): the three frames are 0.76, 0.64 and 1.02 from it, 3.5 px of blur at the least
    assert len(seen) == 2 and len(seen[1]) == 4 and seen[1][3] == pytest.approx((0.44, -0.62))
    assert r["set"] == {"stigX": pytest.approx(0.53), "stigY": pytest.approx(-0.34)} and len(r["frames"]) == 4
    # the same blur with much structure in the frames: three frames only
    del seen[:]
    fits[0] = {"ok": True, "A0": [-0.44, 0.62], "modes": 1500}
    inst.c.update(stigX=0.0, stigY=0.0)
    sc.t.state()
    r = so.stigmate(sc, apply=False)
    assert len(seen) == 1 and len(r["frames"]) == 3 and r["set"]["stigX"] == pytest.approx(0.44)
    # the second estimate has a frame 0.3 from it (1.6 px): no fifth frame. And an estimate with a sharp frame: three only
    del seen[:]
    fits[0] = {"ok": True, "A0": [-0.5, -0.2], "modes": 400}                            # 0.28 from the second frame
    inst.c.update(stigX=0.0, stigY=0.0)
    sc.t.state()
    r = so.stigmate(sc, apply=False)
    assert len(seen) == 1 and r["set"] == {"stigX": 0.5, "stigY": 0.2} and len(r["frames"]) == 3


def _pad_column(pad_um, slot_at=None, seed=0):
    """Survey frame (pixel 0.41 um, centered on z = -150) of the pad column at x = -520: gold squares of ``pad_um`` on
    the layout's pitch of 100 um over a darker ground; ``slot_at``: (z of the pad, along) puts a 24 x 1 um slot on
    that pad's center line."""
    pix = 0.41
    rng = np.random.default_rng(seed)
    img = 8000.0 + rng.normal(0.0, 700.0, (768, 1024))
    f = Frame(img.astype(np.float32), 520.0, 150.0, pix, 300.0)
    v, u = np.mgrid[:768, :1024].astype(float)
    x, z = f.xz(u, v)
    for zc in so.PAD_Z:
        pad = (np.abs(x - so.PAD_X) <= pad_um / 2) & (np.abs(z - zc) <= pad_um / 2)
        f.img[pad] = 30000.0 + rng.normal(0.0, 1500.0, int(pad.sum()))
    if slot_at is not None:
        zc, along = slot_at
        a, c = (x - so.PAD_X, z - zc) if along == "x" else (z - zc, x - so.PAD_X)
        slot = (np.abs(a) <= 12.0) & (np.abs(c) <= 0.5)
        f.img[slot] = 8000.0 + rng.normal(0.0, 700.0, int(slot.sum()))
    return f


@pytest.mark.parametrize("pad_um", [70.0, 98.6, 99.6, 100.0])
def test_pads_that_nearly_touch_are_still_separate_pads(pad_um):
    """Pads of 98 um and more on the 100 um pitch leave a gap the survey pixel closes or shows as a long dark line:
    the gold is cut along the layout's cell boundaries, and the gap between two pads is not a slot candidate."""
    f = _pad_column(pad_um, slot_at=(-150.0, "x"))
    pads, lab, au, base = so.find_pads(f)
    whole = sorted(round(p["z"]) for p in pads if not p["touches"])
    assert whole[:2] == [-250, -150] or whole[:2] == [-251, -150]
    cands = so.find_crack_in_pads(f, pads, lab)
    best = cands[0]
    x, z = f.xz(best["u"], best["v"])
    assert best["along"] == "x" and best["score"] < -12 and abs(z + 150.0) < 1.5 and abs(x - so.PAD_X) < 13.0


def test_a_pad_that_fills_most_of_the_frame_is_still_found():
    """Pad-by-pad frames are 164 x 123 um: a pad of 96 um and the ends of its two neighbors cover more than half of
    one, and the frame's median is gold."""
    rng = np.random.default_rng(5)
    pix = 0.16
    img = np.full((768, 1024), 12000.0)
    half, pitch = int(round(48.0 / pix)), int(round(100.0 / pix))
    for dv in (-pitch, 0, pitch):
        img[max(0, 384 + dv - half):max(0, 384 + dv + half), 512 - half:512 + half] = 30000.0
    assert np.median(img) == 30000.0
    img += rng.normal(0.0, 800.0, img.shape)
    f = Frame(img.astype(np.float32), 520.0, -150.0, pix, 775.0)
    pads = [p for p in so.find_pads(f)[0] if not p["touches"]]
    assert len(pads) == 1 and abs(pads[0]["w"] - 96.0) < 2.0
