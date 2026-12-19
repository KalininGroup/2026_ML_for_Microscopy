"""SHAPE study, row-level disclosure (post hoc; requested in review): per-row gains, leverage of single rows,
tipping points for the missing rows, paired imputation from 11.6 K, smoothness of the shift profile and of the
interpolated reference.

    python scripts/fields_rows.py [--runs DIR] [--data DIR]

Reads results/fields_shape/confirm.json (no refit), writes rows.json and ROWS.md beside it.
"""
import json

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from fields_common import (DW, G_MATERIAL, G_NEGLIGIBLE, OUT, QMC_MAX_GAP, SCHEMES, T_TEST, T_TRAIN, TARGETS, Grid,
                           Source, apply_map, blocks_of, dump, interp_rows, load_qmc, load_run, parser, qmc_padded,
                           qmc_support, tv)

TT, TR = str(T_TEST), str(T_TRAIN)


def main():
    a = parser(__doc__).parse_args()
    conf = json.loads((OUT / "confirm.json").read_text())
    t, R = np.array(conf["targets"]), conf["rows"]
    g = Grid()
    src = {S: {T: Source(load_run(a.runs, S, T), g) for T in (T_TRAIN, T_TEST)} for S in SCHEMES}
    arr = lambda k, S, T=TT: np.array(R[k][S][T])
    out = {"targets": t.tolist(), "blocks": blocks_of(t).tolist(), "schemes": {}}
    N, n = len(TARGETS), len(t)
    missing = np.array([x for x in TARGETS if not np.any(np.abs(t - x) < 1e-9)])
    ok116 = qmc_support(a.data, T_TRAIN) & np.all([src[S][T_TRAIN].has_row(TARGETS) for S in SCHEMES], axis=0)
    lost = np.array([x for x in missing if ok116[np.argmin(np.abs(TARGETS - x))]])      # missing rows known at 11.6 K
    Q116 = g.window(qmc_padded(a.data, T_TRAIN, lost, g))
    for S in ("HF", "HF2"):
        c = {"anch": arr("c0", "LMF") - arr("c0", S), "disp": arr("c0", "LMF") - arr("cD", S),
             "shape": arr("cD", S) - arr("c0", S), "cal": arr("cA", "LMF") - arr("cA", S),
             "prof": arr("c1", "LMF") - arr("c1", S)}
        res = {"rows": {k: v.tolist() for k, v in c.items()}, "leave_one_row_out": {}, "missing": {}}
        for k, v in c.items():
            loo = (v.sum() - v) / (n - 1)
            order = np.argsort(-v)
            cum = [(v.sum() - v[order[:j]].sum()) / (n - j) for j in range(0, 9)]
            res["leave_one_row_out"][k] = {
                "mean": float(v.mean()), "min": float(loo.min()), "max": float(loo.max()),
                "most_influential_row": float(t[np.argmax(np.abs(loo - v.mean()))]),
                "mean_after_removing_top_j_rows": [float(x) for x in cum],
                "rows_to_remove_to_fall_below_material": int(next((j for j, x in enumerate(cum) if x < G_MATERIAL), -1)),
                "rows_to_remove_to_fall_below_negligible": int(next((j for j, x in enumerate(cum) if x < G_NEGLIGIBLE), -1))}
        # paired imputation: the contrast of a missing row at 46.4 K is replaced by its value at 11.6 K
        L, P = src["LMF"][T_TRAIN], src[S][T_TRAIN]
        cL, cS = tv(g.window(L.at(lost)[0]), Q116), tv(g.window(P.at(lost)[0]), Q116)
        D, fb = apply_map(L, lost, conf["maps"][S]["B_" + TR])
        imp = {"anch": cL - cS, "shape": tv(D, Q116) - cS}
        for k in ("anch", "shape"):
            v, m = c[k], N - n
            res["missing"][k] = {
                "observed_mean": float(v.mean()), "n_observed": n, "n_planned": N, "n_missing": m,
                "missing_rows": missing.tolist(),
                "tipping_mean_of_missing_rows": {str(tau): float((N * tau - v.sum()) / m)
                                                 for tau in (G_MATERIAL, G_NEGLIGIBLE, 0.0)},
                "bound_all_planned_rows_contrast_in_[-1,1]": [float((v.sum() - m) / N), float((v.sum() + m) / N)],
                "if_missing_rows_equal_worst_observed_row": float((v.sum() + m * v.min()) / N),
                "if_missing_rows_equal_best_observed_row": float((v.sum() + m * v.max()) / N),
                "observed_row_range": [float(v.min()), float(v.max())],
                "paired_imputation_rows": lost.tolist(), "paired_values_11.6K": imp[k].tolist(),
                "paired_imputation_mean": float((v.sum() + imp[k].sum()) / (n + len(lost))),
                "paired_imputation_n": int(n + len(lost)),
                "paired_imputation_all_planned_worst_case": float((v.sum() + imp[k].sum() + (m - len(lost)) * v.min()) / N),
                "paired_fallback_rows": int(fb.sum())}
        out["schemes"][S] = res
    # smoothness of the shift profile (46.4 K) and of the interpolated reference (11.6 K table has 0.5 meV steps)
    sm = {}
    Qw = g.window(qmc_padded(a.data, T_TEST, t, g))
    for S in SCHEMES:
        prof = tv(g.all_shifts(src[S][T_TEST].at(t)[0]), Qw[None])                    # (n_shift, n_rows)
        i = np.argmin(prof, axis=0)
        inner = (i > 0) & (i < len(prof) - 1)
        j, r = i[inner], np.flatnonzero(inner)
        y0, y1, y2 = prof[j - 1, r], prof[j, r], prof[j + 1, r]
        vertex_gain = np.where(y0 - 2 * y1 + y2 > 0, (y0 - y2) ** 2 / (8 * (y0 - 2 * y1 + y2)), 0.0)
        nmin = ((prof[1:-1] < prof[:-2]) & (prof[1:-1] <= prof[2:])).sum(axis=0)
        sm[S] = {"rows_with_interior_minimum": int(inner.sum()), "rows_at_range_limit": int((~inner).sum()),
                 "sub_lattice_gain_mean": float(vertex_gain.mean()) if inner.any() else 0.0,
                 "sub_lattice_gain_max": float(vertex_gain.max()) if inner.any() else 0.0,
                 "largest_step_between_adjacent_shifts": float(np.abs(np.diff(prof, axis=0)).max()),
                 "rows_with_more_than_one_local_minimum": int((nmin > 1).sum())}
    nu, w, A = load_qmc(a.data, T_TRAIN)
    rows = gaussian_filter1d(interp_rows(nu, A, t, QMC_MAX_GAP), 1.5 / (w[1] - w[0]), axis=-1, mode="nearest")
    lin = g.window(np.clip(np.array([np.interp(g.Epad, w, r) for r in rows]), 0, None))
    cub = g.window(np.clip(CubicSpline(w, rows, axis=1)(g.Epad), 0, None))
    P = g.window(src["LMF"][T_TRAIN].at(t)[0])
    sm["reference_11.6K_linear_vs_cubic_interpolation"] = {
        "mean_tv_between_versions": float(tv(lin, cub).mean()), "max_tv_between_versions": float(tv(lin, cub).max()),
        "change_of_lmf_cost": float(tv(P, cub).mean() - tv(P, lin).mean())}
    out["smoothness"] = sm
    dump(out, OUT / "rows.json")
    L = ["# SHAPE study: per-row benefits over LMF at 46.4 K (generated by scripts/fields_rows.py)", "",
         "| ν | block | HF anchored | HF shape | HF2 anchored | HF2 displacement | HF2 shape | HF2 calibrated | HF2 profiled |",
         "|---|---|---|---|---|---|---|---|---|"]
    h, h2 = out["schemes"]["HF"]["rows"], out["schemes"]["HF2"]["rows"]
    for i, x in enumerate(t):
        L.append(f"| {x:.1f} | {out['blocks'][i]} | {h['anch'][i]:+.3f} | {h['shape'][i]:+.3f} | {h2['anch'][i]:+.3f} | "
                 f"{h2['disp'][i]:+.3f} | {h2['shape'][i]:+.3f} | {h2['cal'][i]:+.3f} | {h2['prof'][i]:+.3f} |")
    (OUT / "ROWS.md").write_text("\n".join(L) + "\n")
    for S in ("HF", "HF2"):
        m, l = out["schemes"][S]["missing"], out["schemes"][S]["leave_one_row_out"]
        print(S, "shape LOO-row", round(l["shape"]["min"], 4), round(l["shape"]["max"], 4), "top-j", [round(x, 4) for x in l["shape"]["mean_after_removing_top_j_rows"][:6]])
        for k in ("anch", "shape"):
            print("  ", k, {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in m[k].items() if kk not in ("missing_rows",)})
    print(json.dumps(sm))


if __name__ == "__main__":
    main()
