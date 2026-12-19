"""2-D temperature profiles along x and y, how fast the in-hole drop forms, and model checks.

    python profiles_2d.py        # about 3-4 minutes; needs scikit-fem
Same 2-D finite-element model as hybrid_offset.py (scikit-fem, linear triangles, 0.5 mm window, edges at 298 K),
beam centred on the imaged hole, coated MoSe2 (S2) at the nominal inputs, 9.2 mW.

Writes
  outputs/prof2d_timeseries.csv   hole centre, hole edge (x and y), hole average, web between holes (x and y), step response x 9.2 mW
  outputs/prof2d_lines.csv        temperature along y = 0 and along x = 0 at several times
  outputs/prof2d_checks.csv       zero power, 17 K/mW calibration, energy balance, 2-D vs axisymmetric
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heatmodel as hm  # noqa: E402
import hybrid as hy  # noqa: E402
import hybrid_offset as ho  # noqa: E402

OUT = Path(__file__).resolve().parent / "outputs"
P = 9.2
T_GRID = np.unique(np.concatenate([[0.0], np.geomspace(1e-10, 40e-3, 300), [10e-9, 100e-9, 1e-6, 10e-6, 100e-6, 300e-6, 10e-3]]))
SNAP = (10e-9, 100e-9, 1e-6, 10e-6, 100e-6, 300e-6, 10e-3)
PTS = {"centre": (0, 0), "edge_x": (1.25e-6, 0), "edge_y": (0, 1.25e-6), "web_x": (2.25e-6, 0), "web_y": (0, 2.25e-6)}


def probe_rows(basis, pts):
    return {k: np.asarray(basis.probes(np.array([[x], [y]])).todense()).ravel() for k, (x, y) in pts.items()}


def line(basis, axis, L=9e-6, n=721):
    s = np.linspace(-L, L, n)
    pts = np.vstack([s, 0 * s]) if axis == "x" else np.vstack([0 * s, s])
    return s, basis.probes(pts)


def main():
    basis, free = ho.mesh(); p = hy.draw()
    eta, raw_cw = ho.calibrate(basis, free, p)

    # checks on the calibration case (bare suspended MoSe2, steady state)
    K0, M0, f0, wh = ho.assemble(basis, ho.fields(p, False), 0.0)
    Tcw = np.zeros(basis.N); Tcw[free] = spla.spsolve(K0[free][:, free], f0[free])
    cw_scaled = eta * float((wh * Tcw).sum() / wh.sum())
    T_zero = np.zeros(basis.N); T_zero[free] = spla.spsolve(K0[free][:, free], 0.0 * f0[free])
    bnd = np.setdiff1d(np.arange(basis.N), free)
    q_out = -float((K0 @ Tcw)[bnd].sum()); q_in = float(f0.sum())          # W per mW incident, before eta

    # coated MoSe2: unit step response (per mW), snapshots and probes
    K, M, f, wh = ho.assemble(basis, ho.fields(p, True), 0.0)
    Kf, Mf, ff = K[free][:, free], M[free][:, free], f[free]
    pr = probe_rows(basis, PTS)
    T = np.zeros(basis.N); rows = [dict(t_s=0.0, **{k: 0.0 for k in PTS}, hole_avg=0.0)]; snaps = {}
    for t0, t1 in zip(T_GRID[:-1], T_GRID[1:]):
        dt = t1 - t0
        T[free] = spla.splu((Mf + dt * Kf).tocsc()).solve(Mf @ T[free] + dt * ff)
        rows.append(dict(t_s=t1, **{k: float(w @ T) for k, w in pr.items()}, hole_avg=float((wh * T).sum() / wh.sum())))
        for ts in SNAP:
            if np.isclose(t1, ts, rtol=1e-9):
                snaps[ts] = T.copy()
    S = pd.DataFrame(rows)
    ts_cols = list(PTS) + ["hole_avg"]
    S[ts_cols] *= eta * P                                    # rise in K for a 9.2 mW step
    S.to_csv(OUT / "prof2d_timeseries.csv", index=False)

    out = []
    for axis in ("x", "y"):
        s, Pm = line(basis, axis)
        for ts, Tv in snaps.items():
            out.append(pd.DataFrame(dict(axis=axis, pos_um=s * 1e6, t_s=ts, T_K=hm.T0 + eta * P * np.asarray(Pm @ Tv).ravel())))
    pd.concat(out).to_csv(OUT / "prof2d_lines.csv", index=False)

    at = lambda col, t: float(np.interp(t, S.t_s, S[col]))
    ax_sym = pd.read_csv(OUT / "hybrid_summary.csv"); ax_sym = ax_sym[ax_sym.version == "base"].set_index("case")
    ck = dict(
        zero_power_max_rise_K=float(np.abs(T_zero).max()),
        cw_unscaled_K_per_mW=raw_cw, eta=eta, cw_scaled_K_per_mW=cw_scaled,
        energy_in_W_per_mW=q_in, energy_out_W_per_mW=q_out, energy_balance_rel_error=abs(q_out - q_in) / q_in,
        hole_avg_300us_2d_K=hm.T0 + at("hole_avg", 300e-6), hole_avg_10ms_2d_K=hm.T0 + at("hole_avg", 10e-3),
        hole_avg_300us_axisym_K=float(ax_sym.loc["S2 MoSe2, 300 us"].T_9p2mW_K),
        hole_avg_10ms_axisym_K=float(ax_sym.loc["S2 MoSe2, 10 ms"].T_9p2mW_K),
    )
    for t in (10e-9, 100e-9, 1e-6, 300e-6, 10e-3):
        ck[f"centre_minus_edge_x_at_{t:g}s_K"] = at("centre", t) - at("edge_x", t)
        ck[f"centre_minus_edge_y_at_{t:g}s_K"] = at("centre", t) - at("edge_y", t)
    d = S.centre - S.edge_x
    d300 = at("centre", 300e-6) - at("edge_x", 300e-6)
    ck["time_centre_minus_edge_reaches_90pct_of_300us_value_s"] = float(S.t_s[(d >= 0.9 * d300).idxmax()])
    ck["time_centre_minus_edge_reaches_50pct_of_300us_value_s"] = float(S.t_s[(d >= 0.5 * d300).idxmax()])
    ck["time_hole_avg_reaches_50pct_of_10ms_value_s"] = float(S.t_s[(S.hole_avg >= 0.5 * at("hole_avg", 10e-3)).idxmax()])
    pd.DataFrame([ck]).to_csv(OUT / "prof2d_checks.csv", index=False)
    print(pd.Series(ck).to_string())


if __name__ == "__main__":
    main()
