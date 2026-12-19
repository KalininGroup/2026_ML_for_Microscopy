"""Tip gating and lever arm against the authors' per-pixel filling (Xiao et al. 2026). Log entry 23.

    PYTHONPATH=src python scripts/real_xiao_tip.py

Xiao et al. (Ilani group), Nature 653, 68 (2026), quantum twisting microscope; data shared by the
authors for MIC Hackathon 3, NOT openly licensed (read from the dataset cache, never committed;
cite the paper and Zondiner et al., Nature 582, 203 (2020)). Fig4a/4b: dI/dV(V_b, gate step) with
the authors' filling per pixel `nu_2d`, which already includes their bias-gating correction; the
organisers' README calls it "a real case of the tip-gating distortion".

Reference, from a least-squares plane nu_2d = a + b*step + c*V_b over the map:
    lever arm  d(step)/d(nu)          = 1/b
    shear      d(step)/dV_b at fixed nu = -c/b      (features sit at step = const + kappa*V_b)
realaxes works in gate units, so with the gate axis set to the step number its dv and kappa are
directly comparable.

Criteria fixed before the single run (realaxes.py frozen since 672533d): kappa same sign as the
reference and within 25 % of it; lever arm within 5 %; a refusal is not a pass.
"""
import numpy as np
import cascade_hunters as ch
from ch_team.realaxes import fit_gate_axis, fit_tip_gating


def main():
    for p in ("fig4a", "fig4b"):
        e = ch.load_experiment("xiao2026", p)
        bias = np.asarray(e["bias"], float); step = np.asarray(e["gate_index"], float)
        nu = np.asarray(e["nu_2d"], float)
        S, B = np.meshgrid(step, bias)
        A = np.column_stack([np.ones(S.size), S.ravel(), B.ravel()])
        (a0, b, c), res, *_ = np.linalg.lstsq(A, nu.ravel(), rcond=None)
        rms = np.sqrt(np.mean((A @ np.array([a0, b, c]) - nu.ravel()) ** 2))
        ref_dv, ref_kappa = 1 / b, -c / b
        pe = dict(bias=bias, gate=step, didv=np.asarray(e["didv"], float))
        g = fit_gate_axis(pe)
        print(f"== xiao2026/{p}: reference plane nu = {a0:+.3f} + {b:.4f}*step + {c:+.5f}*V_b (rms {rms:.3f}); "
              f"ref lever arm {ref_dv:.3f} steps/nu, ref shear {ref_kappa:+.4f} steps/mV")
        print(f"   gate axis: {g.verdict} ({g.reason})")
        if g.dv_per_nu is None:
            continue
        err = g.dv_per_nu / ref_dv - 1
        print(f"   lever arm {g.dv_per_nu:.3f} ± {g.sigma['dv_per_nu']:.3f} steps/nu -> {100 * err:+.1f} %  "
              f"{'PASS' if abs(err) <= 0.05 else 'FAIL'}")
        t = fit_tip_gating(pe, g)
        if t.kappa is None:
            print(f"   tip gating: {t.verdict} ({t.reason})")
            continue
        ok = np.sign(t.kappa) == np.sign(ref_kappa) and abs(t.kappa / ref_kappa - 1) <= 0.25
        print(f"   tip gating {t.kappa:+.4f} ± {t.sigma:.4f} steps/mV ({t.verdict}; {t.reason}) vs ref {ref_kappa:+.4f} "
              f"-> ratio {t.kappa / ref_kappa:.2f}  {'PASS' if ok else 'FAIL'}; per edge {t.per_edge}")


if __name__ == "__main__":
    main()


def single_edge():
    """Post-hoc, narrower test (designed after both maps were refused because nu = -4 lies outside the
    scan): tilt of the nu = +4 edge alone. Edge position = our own deepest zero-bias dip beyond the
    midpoint of the scan (no reference input); window +-5 steps; the same tilt estimator as
    fit_tip_gating; criterion fixed before running: same sign as the reference, within 25 %.
    """
    from scipy.ndimage import gaussian_filter
    from ch_team.realaxes import zero_bias_ratio, _dips, _edge_slope, REF_MEV
    print("\nsingle-edge tilt test (post hoc, labelled as such):")
    for p in ("fig4a", "fig4b"):
        e = ch.load_experiment("xiao2026", p)
        bias = np.asarray(e["bias"], float); step = np.asarray(e["gate_index"], float)
        nu = np.asarray(e["nu_2d"], float); didv = np.asarray(e["didv"], float)
        S, B = np.meshgrid(step, bias)
        A = np.column_stack([np.ones(S.size), S.ravel(), B.ravel()])
        (_, b, c), *_ = np.linalg.lstsq(A, nu.ravel(), rcond=None)
        ref = -c / b
        r = zero_bias_ratio(didv, bias)
        upper = [d for d in _dips(r, step) if d[0] > 0.5 * (step[0] + step[-1])]
        edge = min(upper, key=lambda d: d[1])[0]
        D = np.clip(didv, 0, None)
        D = gaussian_filter(D / (D[np.abs(bias) <= REF_MEV].mean(0, keepdims=True) + 1e-12), (1, 1))
        rows = np.where(np.abs(bias) <= 12)[0]
        lev = np.interp(edge, step, nu[np.argmin(np.abs(bias))])
        ref_local = np.polyfit(bias[rows], [np.interp(lev, nu[i], step) for i in rows], 1)[0]
        res = _edge_slope(D, bias, step, edge, 5.0)
        if res is None:
            print(f"   {p}: edge at step {edge:.1f}; fewer than 6 rows with a resolved gap - no estimate")
            continue
        k, se, n = res
        ok = np.sign(k) == np.sign(ref) and abs(k / ref - 1) <= 0.25
        print(f"   {p}: edge at step {edge:.1f} (nu {np.interp(edge, step, nu[np.argmin(np.abs(bias))]):+.2f}); "
              f"tilt {k:+.4f} ± {se:.4f} steps/mV over {n} rows vs ref {ref:+.4f} (global plane) / "
              f"{ref_local:+.4f} (authors' nu contour over the same rows) -> ratio {k / ref:.2f} / {k / ref_local:.1f}  "
              f"{'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    single_edge()
