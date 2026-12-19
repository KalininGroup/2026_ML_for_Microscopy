"""Does the 11.6 K theory fit better closer to 11.6 K? Choi 2021 Fig. 4f-i. Lab log entries 28-29.

    PYTHONPATH=src python scripts/real_choi_temperature.py \
        --work ~/ch-data-scout/choi2021/extracted

One spot (1.07 deg, B = 0) at 2, 7, 9.5 and 20 K. Protocol fixed in entry 28 before C's matcher was
run on these folders: common window, common calibration, primary score r* = the largest warped
correlation over all cascades and broadening banks. C's code is used read-only (origin/c/inference
d6e6046). Both trees name their package ch_team, so A's realaxes is registered under
ch_team.realaxes by file path before the Choi loader (which imports it) is loaded.
"""
import argparse, copy, sys, importlib.util
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
import ch_team                                                     # C's package, from PYTHONPATH
from ch_team.inference import CascadeMatcher

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return mod

_load("ch_team.realaxes", ROOT / "src" / "ch_team" / "realaxes.py")
rc = _load("real_choi_twist", ROOT / "scripts" / "real_choi_twist.py")
import cascade_hunters as ch

CASES = (("Fig4f", 2.0), ("Fig4g", 7.0), ("Fig4h", 9.5), ("Fig4i", 20.0))
GATE = np.round(np.arange(-6.0, 1.9 + 1e-9, 0.1), 2)
BIAS_LIM = 100.0
DV = 1.287 * (1.07 / 1.06) ** 2
TOL_DV, TOL_VC = 0.10, 0.5


def window(pe):
    """Crop to the common gate columns (exact matches only) and |bias| <= 100 mV."""
    g = np.round(pe["gate"], 2)
    cols = [int(np.flatnonzero(np.isclose(g, x))[0]) for x in GATE]
    rows = np.abs(pe["bias"]) <= BIAS_LIM + 1e-6
    return dict(bias=pe["bias"][rows], gate=GATE.copy(), didv=pe["didv"][np.ix_(rows, cols)])


def noise_proxy(D, bias):
    step = float(np.median(np.diff(bias)))
    S = gaussian_filter1d(D, 5.0 / step, axis=0, mode="nearest")
    return float(np.median(np.sqrt(np.mean((D - S) ** 2, axis=0)) / np.abs(D.mean(axis=0))))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True, type=Path)
    work = ap.parse_args().work.expanduser()
    meta = copy.deepcopy(ch.load_experiment("choi2021natphys", "fig4a")["panel_meta"])
    meta["gate_to_filling"]["V_per_nu"] = DV
    M = CascadeMatcher()
    from cascade_hunters.io import theory_index
    grid = {k: sorted({r[k] for r in theory_index()}) for k in ("theta", "eps", "w0w1")}
    rows = []
    print(f"common window: gate {GATE[0]}..{GATE[-1]} V ({GATE.size}), |bias| <= {BIAS_LIM} mV; "
          f"calibration v_cnp {meta['gate_to_filling']['V_g_cnp']} V, {DV:.3f} V/nu (+-{TOL_DV:.0%}, +-{TOL_VC} V)")
    for folder, T in CASES:
        pe = window(rc.load_folder(work / "Fig4" / folder)); pe["panel_meta"] = meta
        pr, ax, diag = M.infer_diagnostics(pe, dv_rel_tol=TOL_DV, vcnp_tol=TOL_VC)
        r_star = diag["r_star"]
        edges = [n for n, v in (("theta", pr.theta), ("eps", pr.eps), ("w0w1", pr.w0w1))
                 if np.isclose(v, grid[n][0]) or np.isclose(v, grid[n][-1])]
        if abs(ax.gamma_tip) >= 2.45: edges.append("gamma_tip")
        if abs(ax.dv_per_nu / DV - 1) >= 0.98 * TOL_DV: edges.append("dv")
        if abs(ax.v_cnp - meta["gate_to_filling"]["V_g_cnp"]) >= 0.98 * TOL_VC: edges.append("v_cnp")
        nz = noise_proxy(pe["didv"], pe["bias"])
        maxp = max(pr.posterior.values()) if pr.posterior else float("nan")
        rows.append((folder, T, r_star, nz))
        print(f"{folder} {T:5.1f} K  r* {r_star:.4f}  noise {nz:.4f}  | theta {pr.theta:.2f} (vs 1.07: {pr.theta - 1.07:+.2f}) "
              f"eps {pr.eps:4.1f} w {pr.w0w1:.1f} max_p {maxp:.2f} | dv {ax.dv_per_nu:.3f} v_cnp {ax.v_cnp:+.2f} "
              f"gamma {ax.gamma_tip:+.2f} de0 {ax.de0:+.2f} | at edge/bound: {', '.join(edges) or 'none'}")
    three = [r for r in rows if r[1] < 15]
    r_rank = sorted(three, key=lambda r: r[2]); n_rank = sorted(three, key=lambda r: -r[3])
    low, high = r_rank[0][1], r_rank[-1][1]
    verdict = "SUPPORTS" if low == 2.0 else ("CONTRADICTS" if high == 2.0 else "MIXED")
    confounded = [r[0] for r in r_rank] == [r[0] for r in n_rank]
    print(f"r* order (low -> high) over 2/7/9.5 K: {', '.join(f'{r[1]:g} K' for r in r_rank)}; "
          f"noise order (high -> low): {', '.join(f'{r[1]:g} K' for r in n_rank)}")
    print(f"VERDICT: {'CONFOUNDED' if confounded else verdict}" + (f" (raw direction: {verdict})" if confounded else ""))


if __name__ == "__main__":
    main()
