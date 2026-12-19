"""Image routines and the frame map, on synthetic data (no simulator needed)."""
import numpy as np
import pytest
from scipy import ndimage as ndi

from semhunt import physics as ph
from semhunt import vision as vi
from semhunt.scope import Frame, _trilat


def _disc_image(u0, v0, r, shape=(768, 1024), inside=30000.0, outside=20000.0, noise=300.0, seed=0):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    d = np.hypot(xx - u0, yy - v0)
    img = outside + (inside - outside) * np.clip(r - d + 0.5, 0, 1)        # anti-aliased edge
    return (img + np.random.default_rng(seed).normal(0, noise, shape)).astype(np.float32)


def test_disc_and_rim_recover_center_and_radius():
    img = _disc_image(530.3, 371.6, 140.25)
    fit = vi.disc(img, 512, 384, 120)
    assert fit is not None and fit["on_circle"] > 0.95
    assert abs(fit["u"] - 530.3) < 0.2 and abs(fit["v"] - 371.6) < 0.2 and abs(fit["r"] - 140.25) < 0.3
    rim = vi.disc_rim(img, fit["u"], fit["v"], fit["r"])
    assert abs(rim["u"] - 530.3) < 0.2 and abs(rim["v"] - 371.6) < 0.2 and abs(rim["r"] - 140.25) < 0.4


def test_isolated_spots_prefers_the_lone_dot():
    rng = np.random.default_rng(1)
    img = rng.normal(20000, 800, (768, 1024)).astype(np.float32)
    img[500:560, 100:160] += 9000                       # a bright pad: not isolated
    yy, xx = np.mgrid[:768, :1024]
    img += 12000 * (np.hypot(xx - 700, yy - 300) <= 3)  # the dot
    best = vi.isolated_spots(img, 3.0)[0]
    assert abs(best["u"] - 700) <= 1 and abs(best["v"] - 300) <= 1


def _disc_kernel(R):
    n = int(np.ceil(R)) + 2
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    rr = np.hypot(xx, yy) / max(R, 1e-6)
    k = np.where(rr <= 1, 1 - 0.25 * rr * rr, 0.0)
    return k / k.sum()


@pytest.mark.parametrize("a0", [(0.31, -0.18), (-0.05, 0.42)])
def test_astig_fit_recovers_the_hidden_vector(a0):
    rng = np.random.default_rng(3)
    scene = np.zeros((384, 512))
    for _ in range(60):                                   # random bars: plenty of fine structure
        u, v, w, h = rng.integers(0, 480), rng.integers(0, 350), rng.integers(3, 30), rng.integers(3, 30)
        scene[v:v + h, u:u + w] += rng.uniform(0.3, 1.0)
    c_px, stigs = 6.0, [(0.0, 0.0), (0.3, 0.0), (0.0, 0.3)]
    frames = []
    for i, s in enumerate(stigs):
        R = c_px * np.hypot(a0[0] + s[0], a0[1] + s[1])
        frames.append((ndi.convolve(scene, _disc_kernel(R), mode="nearest") * 8000 + 20000
                       + np.random.default_rng(10 + i).normal(0, 400, scene.shape)).astype(np.float32))
    r = vi.astig_fit(frames, stigs, c_px, 0.1)
    assert r["ok"] and np.hypot(r["A0"][0] - a0[0], r["A0"][1] - a0[1]) < 0.05      # one pass leaves about 0.02


def test_frame_map_is_centered_on_the_half_pixel_and_inverts():
    f = Frame(np.zeros((768, 1024), np.float32), sx=-100.0, sy=50.0, pix=0.5, mag=248.0)
    assert f.xz(511.5, 383.5) == pytest.approx((100.0, -50.0))
    u, v = f.uv(*f.xz(200.0, 300.0))
    assert (float(u), float(v)) == pytest.approx((200.0, 300.0))
    small = Frame(np.zeros((192, 256), np.float32), sx=0.0, sy=0.0, pix=2.0, mag=248.0)
    assert small.xz(127.5, 95.5) == pytest.approx((0.0, 0.0))


def test_trilateration():
    h = np.array([0.21, -0.33]); a = 0.4
    d = [np.hypot(*h), np.hypot(h[0] + a, h[1]), np.hypot(h[0], h[1] + a)]
    assert _trilat(*d, a) == pytest.approx(tuple(h))


def test_charge_free_voltage_is_safe_and_monotonic():
    last = 1e9
    for mag in (100, 1000, 10000, 100000):
        hv = ph.charge_free_hv(1.0, 5, 3e-6, mag)
        assert hv <= last and (hv == 1000.0 or ph.charge_dose(1.0, 5, hv, 3e-6, mag) <= ph.CHARGE_FREE_DOSE)
        last = hv


def test_frame_stream_assembles_a_frame_and_refuses_a_stale_one():
    import json, struct
    import numpy as np
    from semhunt.stream import FrameStream, parse

    def msg(row0, rows, t, value, **extra):
        h = json.dumps({"frame": 1, "row0": row0, "col0": 0, "width": 1024, "rows": rows, "t": t, "bits": 16, **extra}).encode()
        step = extra.get("step", 1)
        return b"SEM1" + struct.pack("<I", len(h)) + h + np.full((rows // step, 1024 // step), value, "<u2").tobytes()

    assert parse(b"junk") is None
    st = FrameStream()
    st.connected.set()
    for i in range(0, 768, 32):                       # a full frame scanned from t = 1.0 to 3.4
        st.feed(msg(i, 32, 1.0 + 0.1 * (i // 32 + 1), 7))
    img = st.frame_since(0.5, 3.4, timeout=0.05)
    assert img is not None and img.shape == (768, 1024) and int(img.min()) == 7
    assert st.frame_since(2.0, 3.4, timeout=0.05) is None          # the top rows are older than t = 2.0
    assert st.frame_since(0.5, 9.0, timeout=0.05) is None          # the stream has not reached t = 9
    st.feed(msg(0, 32, 9.0, 9, step=2))                             # a chunk at lower resolution: not a plain frame
    assert st.frame_since(0.5, 9.0, timeout=0.05) is None
