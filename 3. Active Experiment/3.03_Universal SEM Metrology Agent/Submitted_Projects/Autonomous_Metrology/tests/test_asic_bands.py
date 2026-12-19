"""ASIC track bands (live layout): window, band and stripe image steps on synthetic frames with known geometry."""

import numpy as np

from microscopy.measure import asic


def _noise(shape, seed=0, sd=300.0):
    return np.random.default_rng(seed).normal(0.0, sd, shape)


def test_find_window_left_edge_and_quarter_gutters():
    img = 16000.0 + _noise((768, 1024))
    left, band = 600, 40
    for k in range(4):
        img[200:520, left + k * band + 1:left + (k + 1) * band - 1] += 4000.0  # 2 px gutters at die level
    w = asic.find_window(img)
    assert w["ok"] and w["edge_seen"] and all(w["splits_seen"])
    assert abs(w["left"] - (left + 1)) <= 2 and abs(w["right"] - (left + 4 * band - 1)) <= 2
    assert abs(w["band_px"] - band) <= 1


def test_find_window_on_a_bare_die_is_too_small_to_pass_as_the_window():
    w = asic.find_window(16000.0 + _noise((768, 1024)))
    pixel = asic.WINDOW_HFW_M / 1024
    assert not w["ok"] or (w["right"] - w["left"]) * pixel < asic.WINDOW_MIN_M


def test_band_at_centre_direction_and_neighbours():
    img = 30000.0 + _noise((768, 1024), sd=200.0)
    y, x = np.mgrid[0:768, 0:1024]
    v_lines = 3000.0 * np.sin(2 * np.pi * x / 14.0)  # M4 at mag 800: 2.2 um pitch = 14 px
    h_lines = 3000.0 * np.sin(2 * np.pi * y / 5.8)  # M3 at mag 800: 0.9 um pitch = 5.8 px
    img += np.where((x >= 40) & (x < 350), v_lines, 0.0)
    img += np.where((x >= 366) & (x < 680), h_lines, 0.0)  # the centre band, tracks along x
    b = asic.band_at_centre(img)
    assert b["ok"] and b["kind"] == "H" and b["left"] == "V" and b["right"] == "P" and b["whole"]
    assert abs(b["start"] - 366) <= 16 and abs(b["stop"] - 680) <= 16


def test_stripe_frame_widths_with_displaced_rows_and_streaks():
    y, x = np.mgrid[0:768, 0:1024]
    shift = np.where((y // 60) % 2 == 0, 0.0, 7.0)  # groups of scan lines displaced sideways, as on live frames
    phase = (x - shift) % 115.0
    img = 35000.0 + 20000.0 * (phase < 36.0) + _noise((768, 1024), sd=800.0)
    img[::37] += 9000.0  # 1-row bright streaks
    f = asic.stripe_frame(img, 7.75e-9)
    assert f["ok"]
    assert abs(f["W_px"] - 36.0) <= 0.5 and abs(f["dark_px"] - 79.0) <= 0.5 and abs(f["pitch_px"] - 115.0) <= 0.5


def test_stripe_frame_refuses_a_frame_without_stripes():
    assert not asic.stripe_frame(30000.0 + _noise((768, 1024)), 1e-8)["ok"]


class _BandScope:
    """Just enough of an instrument to walk solve_track's band path: a window of 4 bands at world x 300..496 um
    (image u grows with world x; +stageX moves content right, as on the live microscope), tracks 280 nm / 900 nm."""

    LEFT, BAND, PITCH, WIDTH = 300e-6, 49e-6, 0.9e-6, 0.28e-6

    def __init__(self):
        self.c = {"mag": 100.0, "stageX": 0.0, "stageY": 0.0, "srot": 0.3, "rot": 0.0, "tilt": 0.0, "focus": 0.01,
                  "stigX": 0.0, "stigY": 0.0, "contrast": 50.0, "brightness": 0.0}
        self.sets = []

    def controls(self):
        return dict(self.c)

    def set(self, **kw):
        self.sets.append(kw)
        self.c.update({k: v for k, v in kw.items() if k in self.c})
        return {"ok": True, "applied": dict(kw), "errors": {}}

    def acquire(self):
        pixel = 0.127 / self.c["mag"] / 1024
        v, u = np.mgrid[0:768, 0:1024]
        du, dv = (u - 511.5) * pixel, (v - 383.5) * pixel
        if abs(self.c["srot"]) > 0.1:  # quarter turn: image u runs along world y
            du, dv = dv, du
        x, y = du - self.c["stageX"], dv - self.c["stageY"]
        k = np.floor((x - self.LEFT) / self.BAND)
        inside = (k >= 0) & (k < 4) & (np.abs(y) < 160e-6) & (((x - self.LEFT) % self.BAND) > 2e-6)
        along_x = (k % 2 == 0)  # bands 1 and 3: tracks along x, so the stripes alternate in y
        t = np.where(along_x, y, x) % self.PITCH < self.WIDTH
        fine = pixel < self.PITCH / 4
        level = np.where(t, 20000.0, 0.0) if fine else 20000.0 * self.WIDTH / self.PITCH
        img = 16000.0 + np.where(inside, 6000.0 + level, 0.0)
        img = img + np.random.default_rng(len(self.sets)).normal(0.0, 300.0, img.shape)
        return np.clip(img, 0, 65535).astype(np.uint16), {"mag": self.c["mag"], "pixel": pixel, "hfw": pixel * 1024}


def test_solve_track_band_path_reaches_band_3_and_reads_the_bright_stripe():
    inst = _BandScope()
    res = asic.solve_track(inst, 3)
    assert "band 3 of 4" in res.why, res.why
    assert abs(inst.c["stageX"] + (inst.LEFT + 2.5 * inst.BAND)) < 6e-6  # centred on band 3 (stage = -world x)
    assert abs(inst.c["srot"] - np.pi / 2) < 1e-9  # tracks along x turned upright
    assert abs(res.answer["value"] / inst.WIDTH - 1) < 0.025
    assert abs(res.debug["dark_m"] / (inst.PITCH - inst.WIDTH) - 1) < 0.025
    assert res.confidence <= asic.POLARITY_CAP
