"""Measure the instrument-profile values the controller needs, from images only.

    python -m sem_s1.calibrate --kv 15 --out my_tool.yaml [--base gemini500_twin.yaml] [--seed 1]

Uses only standard SmartSEM calls (AP_WD, AP_STIG_X/Y, AP_IPROBE, AP_MAG, Grab) and the
focus model, so it runs the same way on a real tool. On the challenge twin it connects
through the harness; on a real tool pass a connected SmartSEM remote object to
`calibrate(twin, ...)`. It measures:

  alpha_rad               convergence semi-angle, from how the blur grows through focus
  stig_matrix_um_per_pct  astigmatism (um of line-focus separation) per % of each stigmator axis
  focus_shift_m           best-focus WD shift versus probe current
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

from sem_s1.analytical.model import Frames, fit
from sem_s1.profile import load_instrument
from sem_s1.scope import Scope
from sem_s1.solvers.rose_adaptive import focus_frames

UM, NM = 1e-6, 1e-9


def _focus(scope: Scope, alpha: float, px: float, centre: float) -> tuple[float, np.ndarray]:
    """Best WD and astigmatism (ax, ay in m) from a fine focus pair around `centre`."""
    fr = focus_frames(scope, px, alpha, [centre - 0.6 * UM, centre + 0.6 * UM])
    (wd, ax, ay), _, _ = fit(fr, centre, 1.2 * UM, n_grid=49)
    return wd, np.array([ax, ay])


def measure_alpha(scope: Scope, centre: float, px: float, grid=np.linspace(4e-3, 14e-3, 21)) -> float:
    """Convergence angle that best explains a four-frame through-focus series with known WD steps."""
    fr = focus_frames(scope, px, 1.0, [centre + o * UM for o in (-1.2, -0.4, 0.4, 1.2)])
    costs = []
    for a in grid:
        fr.alpha = float(a)
        _, _, c = fit(fr, centre, 1.0 * UM, fit_astig=False, n_grid=41)
        costs.append(c)
    i = int(np.argmin(costs))
    if 0 < i < len(grid) - 1:                                   # parabolic refinement
        c0, c1, c2 = costs[i - 1], costs[i], costs[i + 1]
        d = (c0 - c2) / (2 * (c0 - 2 * c1 + c2)) if c0 - 2 * c1 + c2 > 0 else 0.0
        return float(grid[i] + d * (grid[1] - grid[0]))
    return float(grid[i])


def measure_stig_matrix(scope: Scope, alpha: float, px: float, wd: float, step_pct: float = 2.0) -> np.ndarray:
    """2x2 matrix: change of the fitted astigmatism (um of separation) per % on each stigmator axis.

    Symmetric steps (+step and -step around the current setting) cancel the fit's bias to first order.
    """
    cols = []
    for axis in ("AP_STIG_X", "AP_STIG_Y"):
        v0 = scope.get(axis)
        a = {}
        for sign in (+1, -1):
            scope.set(axis, v0 + sign * step_pct)
            _, a[sign] = _focus(scope, alpha, px, wd)
        scope.set(axis, v0)
        cols.append((a[+1] - a[-1]) * 2e6 / (2 * step_pct))    # m of astigmatism -> um of line separation
    return -np.column_stack(cols)                                # the controller cancels: step = M^-1 * (2e6 * A)


def measure_focus_shift(scope: Scope, alpha: float, px: float, wd: float, currents) -> list[list[float]]:
    """[[current_A, WD shift (m)], ...] of best focus relative to the first current."""
    out, ref = [], None
    for current in currents:
        scope.set("AP_IPROBE", float(current))
        actual = scope.get("AP_IPROBE")
        w, _ = _focus(scope, alpha, px, wd)
        ref = w if ref is None else ref
        out.append([float("%.4g" % actual), float(w - ref)])
    return out


def calibrate(twin, kv: float, base="gemini500_twin.yaml", currents=(None, 5e-9, 11e-9), px=3e-9) -> dict:
    tool = load_instrument(base)
    scope = Scope(twin, tool)
    scope.set("DP_IMAGE_STORE", tool["focus_store"])
    scope.scan_rate(tool["focus_scan_rate"])
    wd0 = scope.get("AP_WD")
    fr = focus_frames(scope, 20 * NM, 8e-3, [wd0 - 6 * UM, wd0 + 6 * UM])  # rough alpha is enough here
    (wd, _, _), _, _ = fit(fr, wd0, 16 * UM, fit_astig=False, n_grid=161)
    alpha = measure_alpha(scope, wd, px)
    wd, astig = _focus(scope, alpha, px, wd)
    scope.add_stigmation(astig)
    stig = measure_stig_matrix(scope, alpha, px, wd)
    ref_current = scope.get("AP_IPROBE")
    shift = measure_focus_shift(scope, alpha, px, wd, [ref_current if c is None else c for c in currents])
    return dict(alpha_rad={float(kv): float("%.4g" % alpha)},
                stig_matrix_um_per_pct=np.round(stig, 4).tolist(),
                focus_shift_m={float(kv): shift})


def merge_into(path, result: dict) -> None:
    """Write measured values into a profile YAML: per-kV tables are merged, the matrix is replaced."""
    p = Path(path)
    prof = yaml.safe_load(p.read_text()) or {}
    for key in ("alpha_rad", "focus_shift_m"):
        prof[key] = {**{float(k): v for k, v in (prof.get(key) or {}).items()}, **result[key]}
    prof["stig_matrix_um_per_pct"] = result["stig_matrix_um_per_pct"]
    p.write_text(yaml.safe_dump(prof, sort_keys=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kv", type=float, default=15.0)
    ap.add_argument("--base", default="gemini500_twin.yaml", help="profile to start from")
    ap.add_argument("--out", required=True, help="YAML with the measured values")
    ap.add_argument("--seed", type=int, default=1, help="twin seed (practice seeds only)")
    ap.add_argument("--merge-into", help="also write the measured values into this profile YAML (kept keys: "
                                         "all others; tables are merged per kV)")
    a = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "MLM3_Challenges"))
    from mlm3.sem import open_session
    task = "S1-a" if a.kv > 10 else "S1-b"
    twin = open_session(task, seed=a.seed, prefer="harness").twin
    truth = {"alpha_rad": float(twin.Get("AP_TWIN_ALPHA", 0)[1])}     # twin-only readback, for comparison
    result = calibrate(twin, a.kv, a.base)
    Path(a.out).write_text(yaml.safe_dump(result, sort_keys=False))
    print(yaml.safe_dump(result, sort_keys=False))
    if a.merge_into:
        merge_into(a.merge_into, result)
        print("merged into", a.merge_into)
    print("twin readback for comparison:", truth)


if __name__ == "__main__":
    main()
