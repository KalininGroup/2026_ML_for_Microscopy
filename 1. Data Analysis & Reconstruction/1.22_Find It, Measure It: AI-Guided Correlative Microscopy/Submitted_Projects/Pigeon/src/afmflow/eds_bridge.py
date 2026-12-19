"""Bridge: export afmflow AFM results onto the native EDS grid used by the EDS notebooks.

Produces exactly what EDS/04_Correlative_ML_and_Team_Integration.ipynb accepts as "team input":
    <eds_root>/results/<Sample>_team_inputs/afm_on_eds_grid.npz
        height [ny,nx] float  mean levelled AFM height per EDS cell (um), NaN where not valid
        valid  [ny,nx] bool   cell has >= min_coverage AFM coverage
        coverage [ny,nx]      fraction of the cell footprint covered by valid AFM pixels (extra, informative)
        x_pixel, y_pixel, x_stage_sem_frame, y_stage_sem_frame   copied verbatim from the 03B export
    <eds_root>/results/<Sample>_team_inputs/afm_on_eds_grid.json
        height_unit, alignment_evidence (+ provenance)

Conventions (from afmflow.io.Grid): pixel i of the reference (SEM) grid sits at x0 + i*dx (pixel centre), um.
The EDS cell centres are the 03B arrays x_stage_sem_frame / y_stage_sem_frame (1-D, per column / per row).
"""
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .io import Grid

TEAM_KEYS = ("x_pixel", "y_pixel", "x_stage_sem_frame", "y_stage_sem_frame")


def load_afm_field(field_dir):
    """Read one afmflow field output folder (<out>/<field>/exports)."""
    ex = Path(field_dir) / "exports"
    reg = json.loads((ex / "registration.json").read_text(encoding="utf-8"))
    g = Grid(**{k: reg["ref_grid"][k] for k in ("x0", "y0", "dx", "dy", "nx", "ny")})
    h = np.load(ex / "afm_on_ref_grid_um.npy").astype(float)
    m = np.load(ex / "afm_valid_mask_on_ref.npy").astype(bool) & np.isfinite(h)
    if h.shape != (g.ny, g.nx):
        raise ValueError(f"AFM export shape {h.shape} != ref grid {(g.ny, g.nx)}")
    return h, m, g, reg


def load_eds_grid(npz_03b):
    """Read the native EDS grid definition from the 03B (or 03) export."""
    with np.load(npz_03b, allow_pickle=False) as z:
        missing = [k for k in TEAM_KEYS if k not in z.files]
        if missing:
            raise KeyError(f"{npz_03b} lacks {missing}; run 03B through its export cell")
        e = {k: np.asarray(z[k]) for k in TEAM_KEYS}
    ny, nx = len(e["y_pixel"]), len(e["x_pixel"])
    if e["x_stage_sem_frame"].shape != (nx,) or e["y_stage_sem_frame"].shape != (ny,):
        raise ValueError("expected 1-D per-axis stage arrays; got "
                         f"{e['x_stage_sem_frame'].shape}, {e['y_stage_sem_frame'].shape}")
    return e, (ny, nx)


def _edges(c):
    """Cell edges from (monotonic) cell centres; works for ascending or descending axes."""
    c = np.asarray(c, float)
    if len(c) < 2:
        raise ValueError("need >= 2 EDS cells per axis")
    mid = (c[1:] + c[:-1]) / 2
    return np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])


def _overlap_weights(edges, start, step, n):
    """Sparse matrix of overlap fractions along one physical axis."""
    if not np.isfinite(start) or not np.isfinite(step):
        raise ValueError("Nonfinite reference geometry")
    if step == 0 or n < 1:
        raise ValueError("Invalid reference grid")

    edges = np.asarray(edges, dtype=float)

    if not np.all(np.isfinite(edges)):
        raise ValueError("Nonfinite EDS cell edges")

    diffs = np.diff(edges)
    if not (np.all(diffs > 0) or np.all(diffs < 0)):
        raise ValueError("EDS cell edges must be strictly monotonic")

    ref_edges = start + (np.arange(n + 1) - 0.5) * step

    if step < 0:
        ref_edges = ref_edges[::-1]

    rows, cols, weights = [], [], []

    for k in range(len(edges) - 1):
        lo, hi = sorted((edges[k], edges[k + 1]))
        width = hi - lo

        i0 = max(
            0, np.searchsorted(ref_edges, lo, side="right") - 1
        )
        i1 = min(
            n, np.searchsorted(ref_edges, hi, side="left")
        )

        for i in range(i0, i1):
            overlap = max(
                0.0,
                min(hi, ref_edges[i + 1])
                - max(lo, ref_edges[i])
            )
            if overlap > 0:
                rows.append(k)
                cols.append(i if step > 0 else n - 1 - i)
                weights.append(overlap / width)

    return csr_matrix(
        (weights, (rows, cols)),
        shape=(len(edges) - 1, n)
    )


def afm_to_eds_grid(h, m, g, eds, shape, unit_scale=1.0,
                    afm_offset_um=(0.0, 0.0), min_coverage=0.8):
    """Area-weighted AFM height on the EDS grid.

    Treat each AFM sample as constant over its rectangular
    pixel footprint. Coverage is valid overlap divided by
    the complete EDS cell area, including areas outside AFM.
    """
    h = np.asarray(h, dtype=float)
    m = np.asarray(m, dtype=bool)

    if h.shape != (g.ny, g.nx) or m.shape != h.shape:
        raise ValueError("AFM height/mask shape mismatch")

    if not np.isfinite(unit_scale) or unit_scale <= 0:
        raise ValueError("unit_scale must be finite and positive")

    if not np.isfinite(min_coverage) or not 0 <= min_coverage <= 1:
        raise ValueError("min_coverage must be between zero and one")

    ox, oy = afm_offset_um
    if not np.all(np.isfinite([ox, oy])):
        raise ValueError("Nonfinite AFM offset")

    ny, nx = shape

    xs = np.asarray(eds["x_stage_sem_frame"], dtype=float)
    ys = np.asarray(eds["y_stage_sem_frame"], dtype=float)

    if xs.shape != (nx,) or ys.shape != (ny,):
        raise ValueError("EDS coordinate shape mismatch")

    for axis in (xs, ys):
        d = np.diff(axis)
        if not (np.all(d > 0) or np.all(d < 0)):
            raise ValueError("EDS centres must be strictly monotonic")

    xe = _edges(xs * unit_scale) - ox
    ye = _edges(ys * unit_scale) - oy

    wx = _overlap_weights(xe, g.x0, g.dx, g.nx)
    wy = _overlap_weights(ye, g.y0, g.dy, g.ny)

    m = m & np.isfinite(h)
    hz = np.where(m, h, 0.0)

    def project(values):
        return (wx @ (wy @ values).T).T

    coverage = np.clip(project(m.astype(float)), 0.0, 1.0)
    weighted_height = project(hz)

    height = np.full((ny, nx), np.nan)
    np.divide(
        weighted_height, coverage,
        out=height, where=coverage > 0
    )

    valid = (
        (coverage >= min_coverage - 1e-12)
        & (coverage > 0)
        & np.isfinite(height)
    )

    height = np.where(valid, height, np.nan)

    return height, valid, coverage


def locate(eds, x_um, y_um, unit_scale=1.0):
    """Nearest EDS cell (x_pixel, y_pixel) to a SEM-frame point, and its distance (um) - for sanity checks."""
    xs, ys = eds["x_stage_sem_frame"] * unit_scale, eds["y_stage_sem_frame"] * unit_scale
    i, j = int(np.argmin(abs(xs - x_um))), int(np.argmin(abs(ys - y_um)))
    return i, j, float(np.hypot(xs[i] - x_um, ys[j] - y_um))


def export_for_eds(field_dir, npz_03b, team_dir, unit_scale=1.0, afm_offset_um=(0.0, 0.0),
                   min_coverage=0.8, summary_row=None, check_point_um=None):
    """Write afm_on_eds_grid.npz/.json for EDS notebook 04. Returns a small report dict."""
    h, m, g, reg = load_afm_field(field_dir)
    eds, shape = load_eds_grid(npz_03b)
    height, valid, cov = afm_to_eds_grid(h, m, g, eds, shape, unit_scale, afm_offset_um, min_coverage)

    n_valid = int(valid.sum())
    if n_valid == 0:
        raise RuntimeError("No EDS cell received AFM coverage: check unit_scale (um vs nm/mm), "
                           "y orientation and that both exports are for the same sample/field.")

    team_dir = Path(team_dir); team_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(team_dir / "afm_on_eds_grid.npz", height=height, valid=valid, coverage=cov,
                        **{k: eds[k] for k in TEAM_KEYS})   # verbatim copies: notebook 04 uses np.array_equal

    flag = (summary_row or {}).get("registration_flag", "n/a")
    detail = (summary_row or {}).get("registration_detail", "")
    evidence = (f"afmflow {reg.get('method')} ({reg.get('final')}); registration check: {flag} {detail}; "
                f"AFM offset applied before export: {list(afm_offset_um)} um; "
                f"EDS unit_scale {unit_scale}; min coverage {min_coverage}; {n_valid} valid EDS cells")
    report = dict(height_unit="um", alignment_evidence=evidence, field=reg.get("field"),
                  source=str(Path(field_dir).resolve()), eds_grid_source=str(Path(npz_03b).resolve()),
                  eds_shape=list(shape), n_valid_cells=n_valid, afm_offset_um=list(afm_offset_um),
                  unit_scale=unit_scale, min_coverage=min_coverage,
                  registration_status="provisional; not metrology-certified")
    if check_point_um is not None:                       # e.g. the top decision-table feature
        i, j, d = locate(eds, *check_point_um, unit_scale=unit_scale)
        report["check_point"] = dict(sem_um=list(check_point_um), nearest_eds_xy=[i, j], distance_um=d,
                                     afm_height_there_um=None if not valid[j, i] else float(height[j, i]))
    (team_dir / "afm_on_eds_grid.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report
