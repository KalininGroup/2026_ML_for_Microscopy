"""Experimental Au diffraction calibration and checks against TEM-view."""

from pathlib import Path
import hashlib
from urllib.request import urlopen
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from scipy.optimize import least_squares
import tifffile

NAME = "au_xgrating_20cm.tif"
URL = "https://zenodo.org/api/records/15490547/files/" + NAME + "/content"
AU = 4.0782
KV = 200
PITCH = 0.055
LENGTH = 200
TWIN_LENGTH = round(LENGTH * (44 / 256) / PITCH)
Q = np.sqrt([3, 4, 8, 11, 12]) / AU
LABELS = ["111", "200", "220", "311", "222"]
RADII = np.arange(28.0, 100.0, 0.25)


def read():
    path = Path(NAME)
    raw = path.read_bytes() if path.exists() else urlopen(URL, timeout=60).read()
    if hashlib.md5(raw).hexdigest() != "06192653b9f7841f16a29d3d04e0fd06":
        raise ValueError("Dataset checksum mismatch")
    if not path.exists():
        path.write_bytes(raw)
    a = tifffile.imread(path).astype(float)
    if a.shape != (256, 256) or not np.isfinite(a).all() or a.min() < 0:
        raise ValueError("Invalid diffraction image")
    return a


def polar(a, center=(127.5, 127.5)):
    theta = np.arange(720)[:, None] * 2 * np.pi / 720
    return map_coordinates(
        a,
        [center[0] + np.sin(theta) * RADII, center[1] + np.cos(theta) * RADII],
        order=1,
    )


def peaks(trace, group):
    window, ids = [((33, 57), [0, 1]), ((60, 76), [2]), ((76, 94), [3, 4])][group]
    inside = (RADII >= window[0]) & (RADII <= window[1])
    r = RADII[inside]
    obs = trace[inside]
    if not np.isfinite(obs).all() or np.ptp(obs) <= 0:
        raise ValueError("Invalid radial signal")
    obs = obs / obs.max()
    centers = np.array([[42.0, 49.0], [68.0], [81.0, 85.0]][group])

    def residual(p):
        offset, slope, curvature, sigma = p[:4]
        x = (r - r.mean()) / 10
        gauss = np.exp(-0.5 * ((r[:, None] - p[4 : 4 + len(ids)]) / sigma) ** 2)
        return offset + slope * x + curvature * x * x + gauss @ p[4 + len(ids) :] - obs

    n = len(ids)
    fit = least_squares(
        residual,
        [0.3, 0, 0, 2.4, *centers, *([0.4] * n)],
        bounds=(
            [-2, -2, -2, 1, *(centers - 3.5), *([0.0] * n)],
            [2, 2, 2, 5, *(centers + 3.5), *([2.0] * n)],
        ),
    )
    if not fit.success or np.any(fit.active_mask[4:]) or fit.active_mask[3]:
        raise ValueError("Unresolved ring fit")
    return fit.x[4 : 4 + n], fit.x[3]


def angular(p, radius, halfwidth=2, sectors=36):
    ring = p[:, abs(RADII - radius) <= halfwidth]
    levels = ring.reshape(sectors, -1).mean(axis=1)
    if levels.mean() <= 0:
        raise ValueError("Empty annulus")
    return levels.std() / levels.mean()


def calibrate(tem, real):
    def expose(profile):
        tem.set_profile(profile)
        tem.set(mode="diff", specimen="au", camera_length_mm=TWIN_LENGTH, kV=KV)
        return tem.acquire()

    default = tem.profile()
    nominal = expose(default).calibration["k_per_px_invA"]
    p = polar(real)
    center = peaks(p.mean(0), 1)[0][0]
    scale = center / Q[2]
    profile = dict(default, camLCal=scale * nominal)
    frame = expose(profile)
    if not np.isclose(frame.calibration["k_per_px_invA"] * scale, 1):
        raise ValueError("Reciprocal scale mismatch")
    sim = frame.image.astype(float)
    obs = np.concatenate([peaks(p.mean(0), i)[0] for i in range(3)])
    # Leave out opposite 30-degree wedges together to preserve inversion symmetry.
    sector = np.arange(len(p)) % 360 // 60
    omit = [peaks(p[sector != k].mean(0), 1)[0][0] for k in range(6)]
    length_factor = nominal * LENGTH / Q[2]
    centers = [
        peaks(polar(real, (127.5 + i, 127.5 + j)).mean(0), 1)[0][0]
        for i in (-0.5, 0, 0.5)
        for j in (-0.5, 0, 0.5)
    ]
    stats = dict(
        camera_mm=profile["camLCal"] * LENGTH,
        reciprocal_Ainv_per_pixel=1 / scale,
        omit_pair_mm=[min(omit) * length_factor, max(omit) * length_factor],
        recenter_mm=[min(centers) * length_factor, max(centers) * length_factor],
        target_px=(Q * scale).tolist(),
        observed_px=obs.tolist(),
        deviations_px=(obs - Q * scale).tolist(),
    )
    rows = []
    for name, img in [
        ("data", real),
        ("twin", sim),
        ("blur_2.6", gaussian_filter(sim, 2.6)),
        ("blur_4", gaussian_filter(sim, 4)),
    ]:
        a = polar(img)
        for label, r in zip(LABELS, Q * scale):
            for sectors in (18, 36, 72):
                for halfwidth in (1, 2, 3):
                    rows.append(
                        dict(
                            source=name,
                            ring=label,
                            sectors=sectors,
                            halfwidth=halfwidth,
                            cv=angular(a, r, halfwidth, sectors),
                        )
                    )
    return profile, sim, stats, rows


def run(folder):
    import csv
    import json
    import temview_kit

    real = read()
    tem = temview_kit.connect()
    try:
        profile, sim, stats, rows = calibrate(tem, real)
    finally:
        tem.close()
    folder = Path(folder)
    folder.mkdir()
    for name, value in [("gold.profile", profile), ("calibration", stats)]:
        (folder / (name + ".json")).write_text(
            json.dumps(value, indent=2, allow_nan=False)
        )
    with (folder / "angular.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.save(folder / "simulation.npy", sim)
    save_inspection(folder, real, sim, stats)
    return real, sim, stats, rows


def save_inspection(folder, real, sim, stats):
    """Save display channels separately from the quantitative sector means."""
    pixels, sectors = [], []
    for image in (real, sim):
        if image.shape != (256, 256) or not np.isfinite(image).all():
            raise ValueError("Invalid diffraction frame")
        p = polar(image)
        # Exclude the central beam when setting contrast for the gold rings.
        lo, hi = np.percentile(p, [1, 99.9])
        if not hi > lo:
            raise ValueError("Empty ring contrast")
        scale = np.arcsinh(np.maximum(image - lo, 0) * 20 / (hi - lo))
        pixels.append(np.clip(scale * 255 / np.arcsinh(20), 0, 255).round().astype("uint8"))
        sectors.append([p[:, abs(RADII - r) <= 2].reshape(36, -1).mean(1)
                        for r in stats["target_px"]])
    np.savez_compressed(Path(folder) / "inspection.npz", pixels=pixels,
                        sectors=sectors, labels=LABELS)
