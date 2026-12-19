"""Independent limiting cases, convergence and conservation. No fitted tolerances."""

from dataclasses import replace
import numpy as np
import pandas as pd
from scipy.special import jn_zeros, j1
from scipy.integrate import quad, dblquad
from verify import run_physics_checks
from .disk import Membrane, Disk, implicit_axis
from .study import (
    BEAM,
    Config,
    SLOPE,
    baseline,
    calibration,
    cw_forward,
    setup,
    DATA,
    T0,
    point_green,
    required,
    D_MO,
)


def bessel_test(n=80):
    """Uniform step, isothermal boundary. Fourier-Bessel series at centre and in mean."""
    m = Membrane(59 * D_MO, 0.0026)
    d = Disk(m, BEAM, n, uniform=True)
    fo = np.array([0.005, 0.02, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0])
    t = fo * BEAM.R**2 * m.capacity / m.sheet
    z = jn_zeros(0, 250)
    p = 100e-6
    scale = p / (4 * np.pi * m.sheet)
    # Subtract decaying modes from the known parabolic steady state.
    transient = np.exp(-np.outer(fo, z * z))
    centre = scale * (1 - transient @ (8 / (z**3 * j1(z))))
    avg = scale / 2 * (1 - transient @ (32 / z**4))
    obs = d.observe(d.response(t, 2 * t[-1], p))
    return pd.DataFrame(
        dict(
            Fo=fo,
            time_ns=t * 1e9,
            series_centre_K=centre,
            FV_centre_K=obs["centre"],
            series_mean_K=avg,
            FV_mean_K=obs["mean"],
        )
    )


def max_relative(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def mesh_test(cfg):
    """Convergence at switch-off and over both thermal scales against a finer mesh."""
    w = cfg.short_us * 1e-6
    axis = np.unique(
        np.r_[0, np.geomspace(1e-11, w, 110), w + np.geomspace(1e-11, 0.01, 110)]
    )

    def evaluate(n):
        d, p = setup(replace(cfg, rings=n), "mose2")
        return d.observe(d.response(axis, w, p))

    ref = evaluate(320)
    rows = []
    for n in sorted(set([10, 20, 40, 80, 160, cfg.rings])):
        v = evaluate(n)
        row = dict(rings=n)
        for k in v:
            row[k + "_max_rel_pct"] = 100 * max_relative(v[k], ref[k])
            row[k + "_at_off_K"] = float(v[k][np.searchsorted(axis, w)])
        rows.append(row)
    return pd.DataFrame(rows)


def time_test(cfg):
    """Backward Euler vs exact modal solution on the same FV mesh, including cooling."""
    w = cfg.short_us * 1e-6
    rows = []
    d, p = setup(cfg, "mose2")
    for count in (12, 24, 48, 96, 192):
        t = implicit_axis(w, cfg.tau_us * 1e-6, count)
        y, bal = d.backward(t, w, p)
        v = d.observe(y)
        ref = d.observe(d.response(t, w, p))
        row = dict(
            steps_per_decade=count,
            steps=t.size - 1,
            energy_rel=np.max(abs(bal["residual_J"])) / bal["input_J"][-1],
        )
        for k in v:
            row[k + "_max_rel_pct"] = 100 * max_relative(v[k], ref[k])
            row[k + "_at_off_K"] = float(v[k][np.searchsorted(t, w)])
        rows.append(row)
    return pd.DataFrame(rows)


def property_test(cfg):
    """Illustrative nonlinear transport laws, with no claim of fitted hot coefficients."""
    w = cfg.short_us * 1e-6
    rows = []
    d, p = setup(cfg, "mose2")
    for exponent, growth in [(0, 0), (0.5, 0.05), (1.0, 0.05)]:
        for nd in (48, 96, 192):
            t = implicit_axis(w, cfg.tau_us * 1e-6, nd)
            states, bal = d.backward(t, w, p, exponent, growth, T0)
            o = d.observe(states[np.searchsorted(t, w)])
            rows.append(
                dict(
                    exponent=exponent,
                    capacity_slope=growth,
                    steps_per_decade=nd,
                    centre_K=T0 + o["centre"],
                    mean_K=T0 + o["mean"],
                    edge_K=T0 + o["edge"],
                    gradient_K=o["gradient"],
                    energy_rel=np.max(np.abs(bal["residual_J"])) / bal["input_J"][-1],
                )
            )
    return pd.DataFrame(rows)


def checks(cfg):
    """Independent checks refer to the fixed challenge, even when controls are changed."""
    ref = Config()
    old = run_physics_checks()
    reference = pd.read_csv(DATA.parent / "results/summary.csv")
    b, _ = baseline(ref)
    cols = ["end_nominal_K", "end_low_K", "end_high_K", "nominal_absorbed_uW"]
    v = []

    def record(name, value, tol, unit):
        v.append(
            dict(
                test=name,
                error=float(abs(value)),
                tolerance=tol,
                unit=unit,
                passed=bool(np.isfinite(value) and abs(value) <= tol),
            )
        )

    record(
        "Archived case endpoints",
        np.abs(b[cols[:3]].values - reference[cols[:3]].values).max(),
        1e-9,
        "K",
    )
    record(
        "Archived absorption",
        np.abs(b[cols[-1]] - reference[cols[-1]]).max(),
        1e-9,
        "µW",
    )
    record("Original ODE midpoint", old["ode_max_abs_error_K"], 1e-3, "K")
    record(
        "Original energy closure",
        old["energy_balance_relative_error"],
        1e-7,
        "fraction",
    )
    record(
        "One-node equilibrium",
        old["long_pulse_rise_K"] - old["cw_equilibrium_rise_K"],
        1e-10,
        "K",
    )
    record("One-node zero power", old["zero_power_max_error_K"], 0.0, "K")
    z0 = replace(ref, power_mW=0)
    _, z = baseline(z0)
    record(
        "Archived grid zero power",
        abs(z[["low_K", "mean_K", "high_K"]].values - T0).max(),
        0.0,
        "K",
    )
    z = required(z0)[1]
    record(
        "Spatial zero power",
        np.abs(z[["mean_K", "edge_K", "centre_K", "local_K"]].values - T0).max(),
        0.0,
        "K",
    )
    a = BEAM.wx / BEAM.R
    b = BEAM.wy / BEAM.R
    f = dblquad(
        lambda y, x: 2 / (np.pi * a * b) * np.exp(-2 * ((x / a) ** 2 + (y / b) ** 2)),
        -1,
        1,
        lambda x: -np.sqrt(1 - x * x),
        lambda x: np.sqrt(1 - x * x),
        epsabs=1e-12,
        epsrel=1e-12,
    )[0]
    full = quad(
        lambda u: 2 * np.pi * u * BEAM.R**2 * BEAM.density(BEAM.R * u),
        0,
        np.inf,
        epsabs=1e-13,
    )[0]
    record("Gaussian normalization", full - 1, 1e-11, "fraction")
    record("Independent Cartesian aperture", BEAM.overlap() - f, 1e-11, "fraction")
    record(
        "2-D Green centre vs radial kernel",
        point_green(BEAM, 0) - BEAM.shape(0),
        1e-8,
        "dimensionless",
    )
    c = calibration()
    record(
        "CW coth root reconstruction",
        (c.root_K - c.inferred_bare_cw_temperature_K).abs().max(),
        1e-9,
        "K",
    )
    record(
        "Bare FV refits for passive cases",
        (cw_forward().fitted_FV_K_mW.dropna() / SLOPE - 1).abs().max(),
        0.001,
        "fraction",
    )
    d, p = setup(ref, "mose2")
    u = Disk(Membrane(d.m.sheet, d.m.capacity), BEAM, ref.rings, uniform=True)
    state = u.steady(p)
    exact = p / (4 * np.pi * d.m.sheet) * (1 - (u.r / BEAM.R) ** 2)
    record("Uniform steady profile", max_relative(state, exact), 0.001, "fraction")
    record(
        "Uniform disk area average",
        u.observe(state)["mean"] / (p / (8 * np.pi * d.m.sheet)) - 1,
        0.001,
        "fraction",
    )
    z = bessel_test()
    for k in ["mean", "centre"]:
        record(
            "Bessel transient " + k,
            max_relative(z["FV_" + k + "_K"], z["series_" + k + "_K"]),
            0.001,
            "fraction",
        )
    for boundary in ("fixed", "static", "dynamic"):
        d, p = setup(ref, "mose2", boundary=boundary)
        steady = d.steady(p)
        test = d.observe(steady)
        record(
            boundary + " Gaussian gradient",
            test["gradient"] * d.m.sheet / (BEAM.shape(0.0) * p) - 1,
            0.001,
            "fraction",
        )
        record(
            boundary + " Gaussian average",
            test["mean"] / (p * (d.m.edge + BEAM.shape("mean") / d.m.sheet)) - 1,
            0.001,
            "fraction",
        )
        record(
            boundary + " long-time limit",
            max_relative(d.response([0.02], 0.02, p)[0], steady),
            1e-9,
            "fraction",
        )
        # Integrate the outgoing flux using the evolving nodal state, independently
        # of the backward Euler energy accounting, on separate on and off intervals.
        w = 300e-6
        loss = 0.0
        for start, end, pin in [(0.0, w, p), (w, w + 0.0002, 0.0)]:

            def flux(age):
                return d.losses(d.response([start + age], w, p)[0], pin)

            # Add breakpoints near each switch to resolve the fast jump.
            loss += quad(
                flux,
                0,
                end - start,
                points=[1e-9, 1e-8, 1e-7, 1e-6],
                epsabs=1e-19,
                epsrel=1e-9,
            )[0]
        stored = d.capacity @ d.response([end], w, p)[0]
        record(
            boundary + " modal energy closure",
            (stored + loss) / (p * w) - 1,
            1e-7,
            "fraction",
        )
    return pd.DataFrame(v)


def physical_limits(cfg):
    """Diagnostic magnitudes, without assigning an unmeasured interface conductance."""
    from scipy.constants import Stefan_Boltzmann
    from .study import AF, areal_capacity

    w = cfg.short_us * 1e-6
    d, p = setup(cfg, "mose2")
    apex = d.observe(d.response([w], w, p)[0])["centre"] + T0
    q0 = cfg.power_mW * 1e-3 * AF * BEAM.density(0.0)
    radiation = 2 * np.pi * BEAM.R**2 * Stefan_Boltzmann * (apex**4 - T0**4)
    se_rich = areal_capacity("mose2") + areal_capacity("wsex") * (1 + 4.2) / 3
    e = Disk(replace(d.m, capacity=se_rich, reservoir=0.0), BEAM, cfg.rings)
    f = Disk(replace(d.m, capacity=se_rich), BEAM, cfg.rings)
    change = (
        f.observe(f.response([w], w, p)[0])["mean"]
        - d.observe(d.response([w], w, p)[0])["mean"]
    )
    return pd.DataFrame(
        [
            dict(
                precursor_peak_MW_m2=q0 / 1e6,
                interface_for_10K_MW_m2K=q0 / 1e7,
                far_field_blackbody_uW=radiation * 1e6,
                radiation_over_power=radiation / p if p else np.nan,
                Se_rich_capacity_fJ_K=e.capacity.sum() * 1e15,
                Se_rich_film_ns=1e9 / e._basis()[0][0],
                Se_rich_mean_shift_K=change,
            )
        ]
    )


def alternate_calibration():
    """Passivity changes under leave-one-out and choice of regression observable."""
    from .study import MO_ABS, CW

    c = calibration()
    slopes = {
        "origin": SLOPE,
        "free intercept": CW["free_intercept_slope_K_per_mW"],
        "leave-out minimum": c.leave_one_out_slope_K_mW.min(),
        "leave-out maximum": c.leave_one_out_slope_K_mW.max(),
        "paper estimate": 17.0,
    }
    rows = []
    for fit, s in slopes.items():
        factor = BEAM.overlap() * MO_ABS / (1000 * s * D_MO)
        rows.append(
            dict(
                fit=fit,
                K_per_mW=s,
                min_mean_k=BEAM.shape("mean") * factor,
                min_centre_k=BEAM.shape(0.0) * factor,
            )
        )
    return pd.DataFrame(rows)


def cw_laws(n=48):
    """Test hypothetical k(T) against the full CW series without fitting an exponent.

    Integrate the Kirchhoff variable, invert it pointwise and only then
    average temperature. The two literature scales are kept independent.
    A passive edge is chosen to reproduce the through-origin projection
    of temperature rise on laser setting. All residuals are in kelvin.
    """
    from scipy.optimize import brentq
    from .study import CW, MO_ABS
    from .optics import quad as nodes

    tab = calibration().iloc[1:]
    x = tab.reported_power_mW.to_numpy()
    y = tab.inferred_rise_K.to_numpy()
    bath = float(CW["mount_temperature_K"])
    p = 1e-3 * MO_ABS * BEAM.overlap() * x
    r, wt = nodes(n)
    b = np.array([BEAM.shape(float(u)) for u in r])
    families = []
    observations = []
    for probe, coeff, weights in [
        ("mean", b, 2 * r * wt),
        ("centre", np.array([BEAM.shape(0.0)]), np.ones(1)),
    ]:
        for kstar, tstar in [(59.0, 300.0), (20.0, 400.0)]:
            for exponent in [0.0, 0.5, 1.0]:
                # Integral of k(T)*d dT from the rim to the observing radius.
                z = np.outer(p, coeff) / (kstar * tstar**exponent * D_MO)

                def predicted(edge):
                    tr = (bath + p * edge * 1e6)[:, None]
                    e = 1 - exponent
                    field = tr * np.exp(z) if e == 0 else (tr**e + e * z) ** (1 / e)
                    return (field - bath) @ weights

                def estimate(mask):
                    def residual(edge):
                        return x[mask] @ (predicted(edge)[mask] - y[mask])

                    if residual(0.0) > 0:
                        return np.nan
                    # At this bound the rim alone accounts for the slope.
                    upper = (x[mask] @ y[mask]) / (x[mask] @ p[mask]) / 1e6
                    return brentq(residual, 0.0, upper, xtol=1e-14)

                indices = np.arange(len(x))
                edge = estimate(indices)
                fixed = predicted(0.0)
                fitted = (
                    predicted(edge) if np.isfinite(edge) else np.full_like(x, np.nan)
                )
                held = np.full_like(x, np.nan)
                for j in indices:
                    rb = estimate(indices[indices != j])
                    if np.isfinite(rb):
                        held[j] = predicted(rb)[j]
                params = dict(
                    probe=probe, k_ref_W_mK=kstar, T_ref_K=tstar, exponent=exponent
                )
                families.append(
                    dict(
                        **params,
                        min_slope_K_mW=x @ fixed / (x @ x),
                        edge_MK_W=edge,
                        matched_slope_K_mW=x @ fitted / (x @ x),
                        residual_rms_K=np.sqrt(np.mean((fitted - y) ** 2)),
                        passive_folds=int(np.isfinite(held).sum()),
                        held_out_rms_K=np.sqrt(np.mean((held - y) ** 2)),
                    )
                )
                for i in indices:
                    observations.append(
                        dict(
                            **params,
                            power_mW=x[i],
                            observed_rise_K=y[i],
                            fixed_edge_rise_K=fixed[i],
                            matched_rise_K=fitted[i],
                            held_out_rise_K=held[i],
                        )
                    )
    return pd.DataFrame(families), pd.DataFrame(observations)


def consistent_transfer(laws, cfg=Config(), steps=192):
    """Transfer each passive mean law from 77 K to 298 K without changing its k(T).

    Common contact and fixed nominal support time in this counterfactual.
    Compare with the hot-only stress test. No fitting of the pulse itself.
    """
    base, p = setup(cfg, "mose2")
    w = cfg.short_us * 1e-6
    tau = cfg.tau_us * 1e-6
    t = implicit_axis(w, tau, steps)
    vals = []
    for row in laws.query("probe=='mean' and edge_MK_W>0").itertuples():
        rb = row.edge_MK_W * 1e6
        k298 = row.k_ref_W_mK * (row.T_ref_K / T0) ** row.exponent
        m = replace(base.m, sheet=D_MO * k298, edge=rb, reservoir=tau / rb)
        d = Disk(m, BEAM, cfg.rings)
        full, energy = d.backward(
            t,
            w,
            p,
            exponent=row.exponent,
            heat_growth=0.05 if row.exponent else 0.0,
            bath=T0,
        )
        obs = d.observe(full[np.searchsorted(t, w)])
        vals.append(
            dict(
                k_ref_W_mK=row.k_ref_W_mK,
                exponent=row.exponent,
                edge_MK_W=row.edge_MK_W,
                k298_W_mK=k298,
                centre_K=T0 + obs["centre"],
                mean_K=T0 + obs["mean"],
                edge_K=T0 + obs["edge"],
                gradient_K=obs["gradient"],
                energy_rel=np.max(np.abs(energy["residual_J"])) / (w * p) if p else 0.0,
            )
        )
    return pd.DataFrame(vals)
