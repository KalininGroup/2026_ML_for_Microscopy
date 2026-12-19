"""reconstruction.s3: top view picked from a tilt series, height above the stub, mesh in the stage frame, PLY."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from reconstruction import s3  # noqa: E402
from reconstruction.tests.test_s2 import make_stack  # noqa: E402


def tilt_series(n=9, step_um=1.0):
    """A synthetic top-view stack (rotation 0) plus a tilted view of noise that must be ignored."""
    frames, meta, h, frame_h = make_stack(n=n, step_um=step_um)
    top = [{**f, "file": "frames/%03d.png" % i, "tilt_deg": 0.0, "rot_deg": 0.0, "height_um": float(fh)}
           for i, (f, fh) in enumerate(zip(meta["frames"], frame_h))]
    rng = np.random.default_rng(5)
    tilted = [rng.integers(0, 255, frames[0].shape, dtype=np.uint8) for _ in range(3)]
    side = [{"file": "frames/%03d.png" % (n + i), "wd_mm": 9.0 + i * 1e-3, "tilt_deg": 45.0, "rot_deg": 90.0}
            for i in range(3)]
    meta = {"kind": "tilt_series", "pixel_um": 0.01, "angle_deg": 0.0, "frames": side + top}   # top view not first
    return tilted + frames, meta, h


def test_top_view_is_the_smallest_tilt():
    frames, meta, _ = tilt_series()
    idx = s3.top_view(meta)
    assert len(idx) == 9 and all(meta["frames"][i]["tilt_deg"] == 0.0 for i in idx)


def test_height_is_above_the_stub():
    frames, meta, h = tilt_series()
    est = s3.height_map(frames, meta, {"window_px": 9, "smooth": False})
    inner = (slice(None), slice(16, -16))
    assert abs(np.median(est[inner] - h[inner])) < 0.3          # absolute, not just up to an offset
    assert np.sqrt(np.mean((est[inner] - h[inner]) ** 2)) < 0.5


def test_mesh_is_centred_and_turned_into_the_stage_frame():
    h = np.zeros((4, 6))
    V, F = s3.mesh(h, pixel_um=1.0, angle_deg=0.0, step=1)
    assert V.shape == (24, 3) and F.shape == (2 * 3 * 5, 3)
    assert np.allclose(V[:, :2].mean(0), 0.0)
    assert V[0, 0] < 0 < V[0, 1]                                   # first pixel: left (-x), top (+y)
    R, _ = s3.mesh(h, pixel_um=1.0, angle_deg=90.0, step=1)
    assert np.allclose(R[:, 0], -V[:, 1]) and np.allclose(R[:, 1], V[:, 0])


def test_reconstruct_writes_a_ply(tmp_path):
    frames, meta, _ = tilt_series()
    out = tmp_path / "model.ply"
    s3.reconstruct(frames, meta, str(out))
    data = out.read_bytes()
    head, _, body = data.partition(b"end_header\n")
    nv = int(head.split(b"element vertex ")[1].split(b"\n")[0])
    nf = int(head.split(b"element face ")[1].split(b"\n")[0])
    assert len(body) == nv * 12 + nf * 13                         # 3 float32 per vertex, uchar + 3 uint32 per face
    V = np.frombuffer(body[:nv * 12], "<f4").reshape(-1, 3)
    assert np.isfinite(V).all() and np.ptp(V[:, 2]) > 1.0


def test_too_few_top_frames_is_a_clear_error():
    frames, meta, _ = tilt_series(n=2)
    try:
        s3.height_map(frames, meta)
    except ValueError as e:
        assert "at least 3" in str(e)
    else:
        raise AssertionError("expected ValueError")
