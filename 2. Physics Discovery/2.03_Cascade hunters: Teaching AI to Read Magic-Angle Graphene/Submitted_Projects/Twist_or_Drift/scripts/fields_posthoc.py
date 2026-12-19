"""SHAPE study: analyses added after the confirmatory run (all labelled post hoc or optional in docs/SHAPE.md).

    python scripts/fields_posthoc.py [--runs DIR] [--data DIR] [--cache DIR] [--conditional conditional.json]

Writes results/fields_shape/posthoc.json with
  parity         cost at 11.6 K on Codex's rows against his conditional.json (only with --conditional)
  gap_tolerance  the primary analysis when a nominal gap of 0.2 between converged rows is always interpolated (the
                 stamped rule compares actual occupations with 0.2, so a gap of 0.20005 is refused)
  hf_state       effect of removing the HF 46.4 K state whose occupation missed its target (nominal 0.5 -> 0.4846),
                 evaluated with that gap tolerance so that the neighbouring rows are still interpolated
  missing_rows   what the common-row rule removes: 11.6 K costs on the rows lost to 46.4 K convergence failures, and
                 anchored gains on pairwise row sets
  mirror         every estimand against the particle-hole mirrored CT-QMC reference (rows with nu <= 3)
  leave_block    the registered rule with one integer-interval block of rows left out (maps not refitted)
  thermal        reference-free displacement fraction of the scheme difference at each available temperature
  row_shift      surrogate B again, but with one free energy shift per row (still fitted scheme-to-scheme, never
                 against the reference) on top of the common timing warp; ranges +-10 and +-20 meV; also applied to
                 the MIX, BROAD and SHIFT+TIME controls
"""
import json
from pathlib import Path

import numpy as np

import fields_common as fc
from fields_common import (G_MATERIAL, G_NEGLIGIBLE, OUT, SCHEMES, T_TEST, T_TRAIN, TARGETS, Grid, Source, analyse,
                           apply_map, blocks_of, build, fit_map, load_run, qmc_padded, qmc_support, run_name,
                           summarize_diff, tv, verdict)

KEYS = ("anch", "cal", "disp", "shape", "prof", "self", "ctrl")


def brief(res):
    return {S: {"verdict": r["verdict"], **{T: {k: r[T][k]["mean"] for k in KEYS} for T in (str(T_TRAIN), str(T_TEST))}}
            for S, r in res["schemes"].items()}


def main():
    p = fc.parser(__doc__)
    p.add_argument("--cache", default="")
    p.add_argument("--conditional", default="")
    a = p.parse_args()
    if a.cache:
        from fields_resume import memoised
        fc.fit_map = memoised(fc.fit_map, a.cache)
    out, tt, tr = {}, str(T_TEST), str(T_TRAIN)
    src, Qpad, targets = build(a.runs, a.data, SCHEMES)
    g = src["LMF"][T_TRAIN].grid
    base = analyse(src, Qpad, targets)

    # ---- parity with Codex's table (11.6 K, his rows)
    if a.conditional:
        c = json.loads(Path(a.conditional).read_text())
        rows = np.array(c["rows"])
        Q = g.window(qmc_padded(a.data, T_TRAIN, rows, g))
        out["parity"] = {"n_rows": len(rows)}
        for S in SCHEMES:
            mine = tv(g.window(src[S][T_TRAIN].at(rows)[0]), Q)
            his = np.array(c["comparison"]["main"][S]["values"])
            out["parity"][S] = {"mine": float(mine.mean()), "codex": float(his.mean()),
                                "max_row_difference": float(np.abs(mine - his).max())}

    # ---- the HF 46.4 K state with an occupation error
    hf = src["HF"][T_TEST]
    nom = load_run(a.runs, "HF", T_TEST)["nu_nom"]
    off = np.abs(hf.nu - nom) > 2e-3
    src2 = {S: dict(v) for S, v in src.items()}
    src2["HF"][T_TEST] = hf.derived("HF", hf.rows[~off])
    src2["HF"][T_TEST].nu = hf.nu[~off]
    fc.MAX_GAP = 0.2 + 1e-3
    tol, alt = analyse(src, Qpad, targets), analyse(src2, Qpad, targets)
    fc.MAX_GAP = 0.2
    out["gap_tolerance"] = {"stamped_rule": brief(base), "nominal_gap_always_interpolated": brief(tol),
                            "fallback_rows": {S: {k: [m["n_fallback"], m.get("n_fallback_test")]
                                                  for k, m in v.items()} for S, v in base["maps"].items()},
                            "fallback_rows_with_tolerance": {S: {k: [m["n_fallback"], m.get("n_fallback_test")]
                                                                 for k, m in v.items()} for S, v in tol["maps"].items()}}
    out["hf_state"] = {"states_off_target": [[float(x), float(y)] for x, y in zip(nom[off], hf.nu[off])],
                       "with_state": brief(tol)["HF"], "without_state": brief(alt)["HF"],
                       "fallback_rows_without_state": alt["maps"]["HF"]["A"]["n_fallback_test"]}

    # ---- what the common-row rule removes
    ok116 = qmc_support(a.data, T_TRAIN) & np.all([src[S][T_TRAIN].has_row(TARGETS) for S in SCHEMES], axis=0)
    t116 = TARGETS[ok116]
    Q116 = g.window(qmc_padded(a.data, T_TRAIN, t116, g))
    c116 = {S: tv(g.window(src[S][T_TRAIN].at(t116)[0]), Q116) for S in SCHEMES}
    lost = ~np.isin(np.round(t116, 1), np.round(targets, 1))
    mr = {"rows_11.6K_all_schemes": int(len(t116)), "rows_lost_to_46.4K_failures": t116[lost].tolist(),
          "cost_11.6K_on_lost_rows": {S: c116[S][lost].tolist() for S in SCHEMES}, "gain_11.6K": {}, "pairwise_46.4K": {}}
    for S in ("HF", "HF2"):
        d = c116["LMF"] - c116[S]
        mr["gain_11.6K"][S] = {"common_rows": float(d[~lost].mean()), "all_rows": float(d.mean()),
                               "lost_rows": float(d[lost].mean())}
        ok = qmc_support(a.data, T_TEST) & src["LMF"][T_TEST].has_row(TARGETS) & src[S][T_TEST].has_row(TARGETS)
        t = TARGETS[ok]
        Q = g.window(qmc_padded(a.data, T_TEST, t, g))
        d = tv(g.window(src["LMF"][T_TEST].at(t)[0]), Q) - tv(g.window(src[S][T_TEST].at(t)[0]), Q)
        mr["pairwise_46.4K"][S] = {"n_rows": int(len(t)), "anchored_gain": float(d.mean()),
                                   "rows_added": t[~np.isin(np.round(t, 1), np.round(targets, 1))].tolist(),
                                   "gain_on_added_rows": d[~np.isin(np.round(t, 1), np.round(targets, 1))].tolist()}
    out["missing_rows"] = mr

    # ---- particle-hole mirrored reference
    neg = {T: qmc_padded(a.data, T, -targets, g) for T in (T_TRAIN, T_TEST)}
    keep = np.isfinite(neg[T_TRAIN]).all(axis=1) & np.isfinite(neg[T_TEST]).all(axis=1)
    sub = targets[keep]
    Q_orig = {T: Qpad[T][keep] for T in Qpad}
    Q_mirr = {T: neg[T][keep][:, ::-1].copy() for T in neg}
    out["mirror"] = {"n_rows": int(keep.sum()), "rows": sub.tolist(),
                     "reference_self_distance": {str(T): float(tv(g.window(Q_orig[T]), g.window(Q_mirr[T])).mean())
                                                 for T in Q_orig},
                     "original_reference": brief(analyse(src, Q_orig, sub)),
                     "mirrored_reference": brief(analyse(src, Q_mirr, sub))}

    # ---- the rule with one block of rows left out (same maps)
    rows, b = base["rows"], blocks_of(targets)
    lb = {}
    for S in ("HF", "HF2"):
        d = {"cal": np.array(rows["cA"]["LMF"][tt]) - np.array(rows["cA"][S][tt]),
             "shape": np.array(rows["cD"][S][tt]) - np.array(rows["c0"][S][tt]),
             "prof": np.array(rows["c1"]["LMF"][tt]) - np.array(rows["c1"][S][tt])}
        lb[S] = {}
        for k in np.unique(b):
            sel = b != k
            test = {name: summarize_diff(v[sel], targets[sel]) for name, v in d.items()}
            lb[S][f"without_block_{int(k)}"] = {"verdict": verdict(test), **{n: test[n]["mean"] for n in d}}
    out["leave_block"] = lb

    # ---- reference-free displacement fraction at every available temperature
    th = {}
    for T in (6.0, T_TRAIN, 23.2, T_TEST):
        if not all((Path(a.runs) / run_name(S, T) / "spectrum.npz").exists() for S in SCHEMES):
            continue
        s = {S: Source(load_run(a.runs, S, T), g) for S in SCHEMES}
        t = TARGETS[np.all([s[S].has_row(TARGETS) for S in SCHEMES], axis=0)]
        P = {S: g.window(s[S].at(t)[0]) for S in SCHEMES}
        th[str(T)] = {"n_rows": int(len(t))}
        for S in ("HF", "HF2"):
            m = fit_map(s["LMF"], t, P[S])
            raw = float(tv(P["LMF"], P[S]).mean())
            th[str(T)][S] = {"scheme_distance": raw, "residual_distance": m["cost"], "q": m["q"], "d0": m["d0"],
                             "fraction_removed": 1.0 - m["cost"] / raw}
    out["thermal"] = th
    # ---- surrogate with a free origin per row (reference-free)
    from scipy.ndimage import gaussian_filter1d
    from fields_selftest import BROAD, LAM, Q0, SHIFT_MEV, mixed, shifted, timed
    rs = {}
    for R in (10.0, 20.0):
        gR = Grid(40.0, R)
        sR = {S: {T: Source(load_run(a.runs, S, T), gR) for T in (T_TRAIN, T_TEST)} for S in SCHEMES}
        for T in (T_TRAIN, T_TEST):
            l = sR["LMF"][T]
            Qs = qmc_padded(a.data, T, l.nu, gR)
            sR.setdefault("MIX", {})[T] = mixed(l, "MIX", Qs, LAM)
            sR.setdefault("BROAD", {})[T] = l.derived("BROAD", gaussian_filter1d(l.rows, BROAD / fc.DW, axis=1, mode="nearest"))
            sR.setdefault("SHIFT+TIME", {})[T] = shifted(timed(l, "x", Q0), "SHIFT+TIME", SHIFT_MEV)
        rs[str(R)] = {}
        for S in ("HF", "HF2", "MIX", "BROAD", "SHIFT+TIME"):
            rs[str(R)][S] = {}
            for T in (T_TRAIN, T_TEST):
                Qw = gR.window(qmc_padded(a.data, T, targets, gR))
                PS = gR.window(sR[S][T].at(targets)[0])
                best = None
                for q in fc.q_candidates():
                    r0, _ = sR["LMF"][T].at(targets, q)
                    c = tv(gR.all_shifts(r0), PS[None])
                    i = np.argmin(c, axis=0)
                    tot = float(c[i, np.arange(len(targets))].mean())
                    if best is None or tot < best[0] - 1e-12:
                        best = (tot, q, gR.shifts[i], gR.window(r0, np.rint(gR.shifts[i] / fc.DW).astype(int)))
                cL, cS, cD = tv(gR.window(sR["LMF"][T].at(targets)[0]), Qw), tv(PS, Qw), tv(best[3], Qw)
                rs[str(R)][S][str(T)] = {
                    "q": list(best[1]), "row_shifts_meV": best[2].tolist(), "residual_distance": best[0],
                    "scheme_distance": float(tv(gR.window(sR["LMF"][T].at(targets)[0]), PS).mean()),
                    "anch": summarize_diff(cL - cS, targets), "disp": summarize_diff(cL - cD, targets),
                    "shape": summarize_diff(cD - cS, targets),
                    "rows_at_shift_limit": int((np.abs(best[2]) >= R - 1e-9).sum())}
    out["row_shift"] = rs
    out["thresholds"] = {"material": G_MATERIAL, "negligible": G_NEGLIGIBLE}
    fc.dump(out, OUT / "posthoc.json")
    print("written", OUT / "posthoc.json")


if __name__ == "__main__":
    main()
