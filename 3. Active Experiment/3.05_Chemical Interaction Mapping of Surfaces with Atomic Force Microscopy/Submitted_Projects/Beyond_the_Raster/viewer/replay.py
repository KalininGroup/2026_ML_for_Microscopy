"""Build a deterministic replay from paid endpoints, never the simulator's hidden state."""
import base64
import csv
import gzip
import io
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
from scipy.interpolate import CubicSpline

from src.afm.evaluate import score
from src.afm.experiment import load_log, protocol
from src.afm.physics import weights
from src.afm.reconstruct import DECAY, LEVELS, equilibrium, plane_gp, reconstruct, transform
from src.afm.reference import grid
from src.afm.setup import REAL, instrument

OBSERVATIONS = Path(__file__).with_name("fixed_scan.csv.gz")
COLUMNS = ["index", "x_A", "y_A", "z_A", "dwell_s", "seconds"]


def export_observations(seeds):
    """After a benchmark, retain only the control path and the two channels used."""
    logs = [load_log(("real", "noisy", seed, "fixed"))[0] for seed in seeds]
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(COLUMNS + [f"{name}_{seed}" for seed in seeds for name in ("drive_Hz", "phase_rad")])
    for records in zip(*logs, strict=True):
        path = {(r.index, r.x, r.y, r.z, r.dwell, r.seconds) for r in records}
        if len(path) != 1:
            raise ValueError("Fixed trajectories differ between seeds")
        writer.writerow([*path.pop(), *(v for r in records for v in (r.drive, r.phase))])
    OBSERVATIONS.write_bytes(gzip.compress(buf.getvalue().encode("ascii"), mtime=0))


def read_observations(seeds):
    with gzip.open(OBSERVATIONS, "rt", encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    runs = []
    for seed in seeds:
        readings = [SimpleNamespace(
            index=int(row["index"]), x=float(row["x_A"]), y=float(row["y_A"]), z=float(row["z_A"]),
            seconds=float(row["seconds"]), dwell=float(row["dwell_s"]),
            drive=float(row[f"drive_Hz_{seed}"]), phase=float(row[f"phase_rad_{seed}"])
        ) for row in rows]
        runs.append(readings)
    np.testing.assert_array_equal([r.index for r in runs[0]], np.arange(1, len(rows) + 1))
    np.testing.assert_allclose([r.seconds for r in runs[0]], np.cumsum([r.dwell for r in runs[0]]))
    return runs


def dense_maps(xy, heights, probe):
    """Same knots as the dense energy evaluator; also evaluate -∂U/∂z in nN."""
    ix, iy = np.rint(xy.T * 10).astype(int)
    with h5py.File(REAL, "r") as f:
        z = f["z"][:]
        w = np.vstack([weights(z, heights, probe, force=force) for force in (False, True)])
        d = f["FrequencyShift"]
        out = np.empty((len(w), len(xy)))
        for j in range(0, d.shape[0], d.chunks[0]):
            mask = (iy >= j) & (iy < j + d.chunks[0])
            block = d[j:j+d.chunks[0]][iy[mask] - j, ix[mask]]
            out[:, mask] = w @ block.T
    return np.split(out, 2)


def sparse_maps(readings, xy, heights, probe, force_transform):
    """Apply energy and force kernels to the identical fitted Δf at each knot."""
    est = reconstruct(readings, xy, heights, probe)
    df = equilibrium(readings, probe)
    xyz = np.array([(r.x, r.y, r.z) for r in readings])
    rows = []
    for z in LEVELS:
        mask = xyz[:, 2] == z
        rows.append(plane_gp(xyz[mask, :2], df[mask], xy, z, pool=z > 3.2)[0])
    fitted = np.stack(rows)
    fitted += DECAY[:, None] * (fitted[4] - fitted[4].mean())
    np.testing.assert_allclose(transform(probe, tuple(heights)) @ fitted, est["total"], atol=1e-12)
    return est, force_transform @ fitted


def encode_planes(fields):
    """Per-plane uint16 display quantization, then lossless delta + byte-lane gzip."""
    flat = fields.reshape(-1, 64 * 64)
    lo, span = flat.min(1), np.ptp(flat, axis=1)
    step = np.maximum(span / 65535, np.minimum(.005, span / 4095))
    q = np.rint((flat - lo[:, None]) / np.where(span > 0, step, 1)[:, None]).astype("<u2")
    np.testing.assert_allclose(q * step[:, None] + lo[:, None], flat, rtol=0, atol=.005)
    # Predict from the preceding column, then from the preceding row.
    planes = q.reshape(-1, 64, 64)
    planes[:, :, 1:] = np.diff(planes, axis=2)
    planes[:, 1:] = np.diff(planes, axis=1)
    lanes = q.view(np.uint8).reshape(-1, 2).T
    packed = gzip.compress(lanes.tobytes(), compresslevel=6, mtime=0)
    return dict(offset=lo.tolist(), step=step.tolist(), binary=base64.b64encode(packed).decode("ascii"))


def replay(study, *, refresh=False):
    p = protocol()
    xy, heights, seeds = grid(p), p["heights_A"], p["held_out_seeds"]
    if refresh:
        export_observations(seeds)
    logs = read_observations(seeds)
    probe = instrument(REAL)
    reference, fz = dense_maps(xy, heights, probe)
    mesh = np.linspace(0, 30, 1501)
    force_transform = weights(mesh, heights, probe, force=True) @ CubicSpline(
        LEVELS, np.eye(len(LEVELS)), bc_type="natural")(mesh)

    # Post hoc geometric differences, not identified atomic sites. Preserve full
    # precision for decisions and scores independently of display quantization.
    r = np.linalg.norm(xy - 9.95, axis=1)
    radii = [2.5, 3.0, 3.5]
    corners = (np.abs(xy - 9.95) >= 7.5).all(axis=1)
    regions = [corners] + [(r > 1) & (r <= radius) for radius in radii]

    def deltas(u):
        center = u[:, r <= 1].mean(1)
        return np.stack([1000 * (center - u[:, m].mean(1)) for m in regions], 1).tolist()

    fields = [np.stack([reference, fz]) * 1000]  # eV → meV; nN → pN
    comparisons, scores = [], []
    curve = study["groups"]["fixed"]["curve"]
    for checkpoint in curve:
        n = checkpoint["n"]
        np.testing.assert_allclose(logs[0][n-1].seconds, checkpoint["seconds"], atol=1e-8)
        summary, contrasts = [], []
        for log in logs:
            est, force = sparse_maps(log[:n], xy, heights, probe, force_transform)
            summary.append(score(dict(total=reference), est, p))
            contrasts.append(deltas(est["total"]))
            fields.append(np.stack([est["total"], force, est["sd"]]) * 1000)
        for key in ("total", "near_contrast", "coverage", "width"):
            np.testing.assert_allclose(np.mean([s[key] for s in summary], axis=0),
                                       checkpoint[key], atol=1e-8, rtol=1e-8)
        comparisons.append(contrasts)
        scores.append(summary)
    if curve[-1]["n"] != len(logs[0]):
        raise ValueError("Incomplete replay")
    # Flatten variable channel count: reference [U,Fz], then [U,Fz,SD] for
    # each checkpoint × seed. Each channel contains all five planes in z order.
    np.testing.assert_allclose(deltas(reference)[0], [
        study["decision"]["reference_meV"][k] for k in ("corners", "ring_2_5", "ring", "ring_3_5")])
    return dict(seeds=seeds, heights=heights, axis=xy[:64, 0].tolist(), radii=radii, scores=scores,
                fields=encode_planes(np.concatenate(fields)), deltas=comparisons,
                observed=[[[round(r.drive, 6), round(r.phase * 1000, 5)] for r in log] for log in logs],
                reference=deltas(reference), points=[
                    [round(r.x, 3), round(r.y, 3), r.z, round(r.dwell * 1000)]
                    for r in logs[0]])
