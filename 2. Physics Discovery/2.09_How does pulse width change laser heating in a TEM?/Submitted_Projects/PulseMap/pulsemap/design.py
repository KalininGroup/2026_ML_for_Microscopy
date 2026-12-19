"""Paired pulse design. Percentages in designed samples are not posterior probabilities."""

from dataclasses import replace
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.optimize import brentq
from scipy.stats import qmc
from scipy.constants import physical_constants
from .study import BEAM, T0, Transfer, setup
from .disk import time_axis


def fraction(width, tau):
    return -np.expm1(-np.asarray(width) / tau)


def crossing(f, tau, instant=0.0):
    """Time to fraction f for a fast fraction instant plus a single slow mode."""
    if not 0 < f < 1:
        raise ValueError("Target must be strictly between zero and one")
    return tau * np.maximum(0.0, np.log(np.maximum(1.0 - instant, 1e-300) / (1 - f)))


def one_dwell(width, tau, f=0.9):
    u = fraction(width, tau)
    on = np.maximum(0.0, width - crossing(f, tau))
    tail = tau * np.maximum(0.0, np.log(u / f))
    return on, tail


def modal_readout(d, p, where="mean"):
    """Scalar state evaluator. Vectorised projection avoids repeated full solves."""
    lam, V, q = d._basis()
    weights = d.observe(V.T)[where]
    if where == "edge" and d.m.external and not d.dynamic:
        raise ValueError(
            "A static edge with a direct source has a discontinuous output"
        )
    amp = p * q * weights

    def output(t, w):
        t = np.asarray(t)
        return (
            -np.expm1(-np.minimum(t, w)[..., None] * lam)
            * np.exp(-np.maximum(t - w, 0.0)[..., None] * lam)
        ) @ amp

    return output, float(amp.sum())


def dwell(d, p, w, threshold, where="mean"):
    """On-time and cooling time above any absolute temperature rise, seconds."""
    if threshold <= 0:
        raise ValueError("Specify a positive rise threshold")
    fun, ss = modal_readout(d, p, where)
    if fun(w, w) <= threshold:
        return 0.0, 0.0
    t1 = brentq(lambda t: fun(t, w) - threshold, 0.0, w, xtol=1e-14)
    end = w + max(1e-6, 40 / d._basis()[0][0])
    t2 = brentq(lambda t: fun(t, w) - threshold, w, end, xtol=1e-14)
    return w - t1, t2 - w


def widths(cfg):
    return dict(short=cfg.short_us * 1e-6, intermediate=1e-3, long=cfg.long_ms * 1e-3)


def pulse_table(cfg):
    rows = []
    for tau in sorted(set([1.0, 10.0, 30.0, 100.0, 300.0, 1000.0, cfg.tau_us])):
        d, p = setup(cfg, "mose2", tau_us=tau)
        mean, ss = modal_readout(d, p)
        for key, w in widths(cfg).items():
            f = fraction(w, tau * 1e-6)
            a, b = one_dwell(w, tau * 1e-6)
            i, j = dwell(d, p, w, 0.9 * ss) if p else (0.0, 0.0)
            h, g = dwell(d, p, w, 500 - T0)
            rows.append(
                dict(
                    case=key,
                    width_us=w * 1e6,
                    tau_us=tau,
                    lumped_fraction=f,
                    lumped_t90_us=crossing(0.9, tau),
                    lumped_t95_us=crossing(0.95, tau),
                    lumped_on90_us=1e6 * a,
                    lumped_tail90_us=1e6 * b,
                    spatial_mean_K=T0 + mean(w, w),
                    spatial_fraction=mean(w, w) / ss if ss else np.nan,
                    spatial_on90_us=i * 1e6,
                    spatial_tail90_us=j * 1e6,
                    spatial_dwell500_us=(h + g) * 1e6,
                    integrated_mean_excess_K_ms=ss * w * 1e3,
                )
            )
    return pd.DataFrame(rows)


def alternatives(cfg):
    """Disjoint physical hypotheses. No averaging or pooling of inferred boundaries."""
    out = []
    base = Transfer()
    cases = [
        ("Dynamic rim", base, "dynamic"),
        ("Fixed rim", base, "fixed"),
        ("Static rim", base, "static"),
        ("Half load", replace(base, loading=0.5), "dynamic"),
        ("Parallel 10", replace(base, k_film=10.0), "dynamic"),
        ("Connected crystal limit", replace(base, k_film=43.0), "dynamic"),
        ("Centre CW at 5%", replace(base, obs=0.0, anchor_a=0.05), "dynamic"),
        ("Local CW at R/2", replace(base, obs=0.5), "dynamic"),
        ("Low k hot only", replace(base, k_mo=20.0), "dynamic"),
        (
            "Low k, half delivery",
            replace(
                base, k_mo=20.0, anchor_k=20.0, delivery_cw=0.5, delivery_pulse=0.5
            ),
            "dynamic",
        ),
        (
            "Low k, outer probe",
            replace(base, k_mo=20.0, anchor_k=20.0, obs=0.9),
            "dynamic",
        ),
        ("Beam shifted by R/2", replace(base, drift_x_um=0.625), "dynamic"),
        ("Rim extra both", replace(base, eta_cw=1.0, eta_pulse=1.0), "dynamic"),
        ("Rim extra pulse only", replace(base, eta_pulse=1.0), "dynamic"),
        ("Weak sink", replace(base, edge_factor=2.0), "dynamic"),
        ("Strong sink", replace(base, edge_factor=0.5), "dynamic"),
    ]
    for label, m, edge in cases:
        for tau in (
            [cfg.tau_us, 1000.0]
            if edge == "dynamic" and cfg.tau_us != 1000
            else [cfg.tau_us]
        ):
            d, p = setup(cfg, "mose2", m, tau, edge)
            for key, w in widths(cfg).items():
                ob = d.observe(d.response([w], w, p)[0], p)
                ss = d.observe(d.steady(p), p)
                out.append(
                    dict(
                        hypothesis=label,
                        case=key,
                        tau_us=tau if edge == "dynamic" else 0.0,
                        width_us=1e6 * w,
                        edge_MK_W=d.m.edge / 1e6,
                        absorbed_uW=p * 1e6,
                        centre_K=ob["centre"] + T0,
                        edge_K=ob["edge"] + T0,
                        mean_K=ob["mean"] + T0,
                        gradient_K=ob["gradient"],
                        mean_fraction=ob["mean"] / ss["mean"] if ss["mean"] else np.nan,
                    )
                )
    return pd.DataFrame(out)


BOUNDS = {
    "k_CW": (41.0, 77.0),
    "A_CW": (0.05, 0.07),
    "delivery": (0.7, 1.0),
    "k_hot_factor": (0.65, 1.1),
    "A_hot": (0.05, 0.07),
    "loading": (0.5, 1.0),
    "connection": (0.0, 0.25),
    "edge_factor": (0.5, 2.0),
    "offset_R": (0.0, 0.5),
    "log10_tau_us": (0.0, 3.0),
    "k_graphene": (920.0, 3600.0),
}
METRICS = [
    "mean_short_K",
    "centre_short_K",
    "gradient_K",
    "rise_ratio",
    "dwell500_us",
    "dose_K_ms",
    "margin95",
    "graphene_long_K",
]


def ensemble(cfg):
    """Stratified designs on stated axes. Direct FV solves with the same draw at each width."""
    limits = np.array(list(BOUNDS.values()))
    design = qmc.LatinHypercube(len(limits), seed=cfg.seed).random(cfg.samples)
    lhs = pd.DataFrame(qmc.scale(design, *limits.T), columns=BOUNDS)
    rows = []
    for r in lhs.itertuples(index=False):
        tau = 10**r.log10_tau_us
        m = Transfer(
            anchor_k=r.k_CW,
            anchor_a=r.A_CW,
            k_mo=r.k_CW * r.k_hot_factor,
            delivery_cw=r.delivery,
            delivery_pulse=r.delivery,
            a_mo=r.A_hot,
            loading=r.loading,
            edge_factor=r.edge_factor,
            k_film=43 * r.connection,
            drift_x_um=r.offset_R * BEAM.R * 1e6,
            k_gr=r.k_graphene,
        )
        # Within this box the most restrictive average-observation K_min is <41.
        # Raising ValueError on an inadmissible future setting prevents silent rejection.
        d, p = setup(cfg, "mose2", m, tau)
        peak = {}
        for key, w in widths(cfg).items():
            peak[key] = d.observe(d.response([w], w, p)[0])
        x = peak["short"]
        ss = d.observe(d.steady(p))
        a, b = dwell(d, p, cfg.short_us * 1e-6, 500 - T0)
        gr, pg = setup(cfg, "graphene", m, tau)
        w = cfg.long_ms * 0.001
        yg = gr.observe(gr.response([w], w, pg)[0])
        rows.append(
            dict(
                edge_MK_W=m.rim * 1e-6,
                tau_us=tau,
                mean_short_K=T0 + x["mean"],
                mean_1ms_K=T0 + peak["intermediate"]["mean"],
                mean_long_K=T0 + peak["long"]["mean"],
                centre_short_K=T0 + x["centre"],
                edge_short_K=T0 + float(x["edge"]),
                gradient_K=x["gradient"],
                centre_long_K=T0 + peak["long"]["centre"],
                graphene_long_K=T0 + yg["mean"],
                graphene_centre_K=T0 + yg["centre"],
                dwell500_us=(a + b) * 1e6,
                dose_K_ms=ss["mean"] * cfg.short_us * 0.001,
                rise_ratio=x["mean"] / peak["long"]["mean"] if p else np.nan,
                margin95=x["mean"] - 0.95 * ss["mean"],
                intermediate_margin95=peak["intermediate"]["mean"] - 0.95 * ss["mean"],
            )
        )
    return pd.concat([lhs, pd.DataFrame(rows)], axis=1)


def sensitivity(samples):
    """Marginal rank associations under this design. Include non-monotonicity caveat."""
    return (
        samples[list(BOUNDS) + METRICS]
        .corr(method="spearman")
        .loc[list(BOUNDS), METRICS]
    )


def ranges(samples, points):
    rows = []
    for i, slug in enumerate(["graphene_long", "long", "short"]):
        v = samples[slug + "_K" if i == 0 else "mean_" + slug + "_K"]
        c = samples["graphene_centre_K" if i == 0 else "centre_" + slug + "_K"]
        row = points.iloc[i]
        rows.append(
            dict(
                case=row["case"],
                width_ms=row.width_ms,
                mean_K=row.mean_K,
                design_min_K=v.min(),
                design_max_K=v.max(),
                centre_K=row.centre_K,
                centre_min_K=c.min(),
                centre_max_K=c.max(),
                gradient_K=row.gradient_K,
            )
        )
    return pd.DataFrame(rows)


def selection(cfg):
    """End-of-pulse fractions and passive CW branch in (width, response time)."""
    tau = np.geomspace(1.0, 2000.0, 80)
    ws = np.geomspace(10.0, 1e4, 100)
    rows = []
    for t in tau:
        d, p = setup(cfg, "mose2", tau_us=t)
        read, ss = modal_readout(d, p or 1e-6)
        y = read(ws * 1e-6, ws * 1e-6) / ss

        def exact(f):
            return 1e6 * brentq(
                lambda w: read(w, w) / ss - f, 0.0, max(0.02, 20 * t * 1e-6), xtol=1e-15
            )

        rows.append(
            pd.DataFrame(
                dict(
                    width_us=ws,
                    tau_us=t,
                    spatial_fraction=y,
                    lumped_fraction=fraction(ws, t),
                    t90_us=exact(0.9),
                    t95_us=exact(0.95),
                )
            )
        )
    return pd.concat(rows, ignore_index=True)


def fisher(times, tau, B, noise=10.0, gate=0.0):
    """Local information on ln tau after projecting out unknown offset and amplitude.

    For t >= 1 µs after turn-on the nominal fast disk modes have decayed.
    A gate of width g samples the preceding [t-g, t] interval in µs.
    Assumes independent, equal-variance Gaussian noise solely for design.
    """
    if min(tau, noise) <= 0 or gate < 0 or np.min(times) < gate:
        raise ValueError("Check integration window, time constant and noise")
    t = np.asarray(times) / tau
    h = gate / tau
    if gate:
        # Mean exponential over a trailing boxcar. Differentiate w.r.t. ln(tau).
        decay = np.exp(-(t - h)) * (-np.expm1(-h) / h)
        derivative = -B * decay * (t - h + 1 - h * np.exp(-h) / (-np.expm1(-h)))
        rise = 1 - decay
    else:
        rise = -np.expm1(-t)
        derivative = -B * t * np.exp(-t)
    nuisance = np.column_stack([np.ones(len(t)), rise])
    resid = derivative - nuisance @ np.linalg.lstsq(nuisance, derivative, rcond=None)[0]
    return np.dot(resid, resid) / noise**2


def experiment(cfg, earliest=1.0, noise=10.0, gate=0.0):
    """Enumerate one or two interior samples with early and late anchors fixed."""
    d, p = setup(cfg, "mose2")
    B = p * d.m.edge
    candidates = [
        v
        for v in [
            3,
            10,
            20,
            30,
            50,
            75,
            100,
            150,
            200,
            300,
            500,
            750,
            1000,
            1500,
            2000,
            3000,
            5000,
        ]
        if v > earliest
    ]
    if gate:
        # Include the earliest non-overlapping read-outs even between grid values.
        if not (0 < gate < earliest and earliest + 3 * gate <= 1e4):
            raise ValueError(
                "A positive gate must leave room for the first observation and two interior readings"
            )
        candidates = sorted(set(candidates + [earliest + j * gate for j in (1, 2)]))
    records = []
    for count in (1, 2):
        for middle in combinations(candidates, count):
            ts = [earliest, *middle, 10000.0]
            if gate and np.min(np.diff(ts)) < gate:
                continue
            info = {
                f"I_{tau}us": fisher(ts, tau, B, noise, gate)
                for tau in [30, 100, 300, 1000]
            }
            records.append(
                dict(
                    n_middle=count,
                    first_us=earliest,
                    gate_us=gate,
                    middle_us=" + ".join(map(str, middle)),
                    last_us=10000,
                    noise_K=noise,
                    slow_amplitude_K=B,
                    **info,
                    min_information=min(info.values()),
                )
            )
    return (
        pd.DataFrame(records)
        .sort_values(["n_middle", "min_information"], ascending=[True, False])
        .reset_index(drop=True)
    )


def exposure(cfg, model=Transfer(), n=240):
    """Hypothetical excess Arrhenius exposure. Average the rates over disk area first."""
    kb = physical_constants["Boltzmann constant in eV/K"][0]
    d, p = setup(cfg, "mose2", model)
    rec = []
    for case, w in widths(cfg).items():
        t = time_axis(w, cfg.tau_us * 1e-6, n)
        y = d.response(t, w, p)
        for E in (0.5, 1.0, 1.5):

            def integral(rise):
                # Stable excess over unheated reference, no dimensional prefactor.
                rate = np.exp(-E / (kb * T0)) * np.expm1(
                    (E / kb) * rise / (T0 * (T0 + rise))
                )
                if rate.ndim == 2:
                    rate = rate @ d.weights
                return trapezoid(rate, t)

            avg = integral(y[:, : d.n])
            avgT = integral(d.observe(y)["mean"])
            rec.append(
                dict(
                    case=case,
                    width_us=w * 1e6,
                    E_eV=E,
                    area_rate_integral_s=avg,
                    mean_temperature_integral_s=avgT,
                    heterogeneity_factor=avg / avgT if p else np.nan,
                )
            )
    tab = pd.DataFrame(rec)
    tab["relative_to_long"] = tab.area_rate_integral_s / tab.E_eV.map(
        tab[tab.case == "long"].set_index("E_eV").area_rate_integral_s
    )
    return tab


def decision_limits(cfg):
    """Maximum support tau compatible with a specified fractional mean rise."""
    rows = []
    for key, w in widths(cfg).items():
        for f in (0.90, 0.95):

            def residual(logtau):
                d, p = setup(cfg, "mose2", tau_us=np.exp(logtau))
                read, ss = modal_readout(d, p or 1e-6)
                return read(w, w) / ss - f

            lo, hi = np.log([0.01, 1e6])
            val = (
                np.exp(brentq(residual, lo, hi))
                if residual(lo) * residual(hi) <= 0
                else np.nan
            )
            rows.append(
                dict(
                    case=key,
                    width_us=w * 1e6,
                    target=f,
                    one_node_max_tau_us=-w * 1e6 / np.log1p(-f),
                    support_max_tau_us=val,
                )
            )
    return pd.DataFrame(rows)


def hypothesis_separation(cfg, noise=10.0, fast=False):
    """Pairwise, unknown amplitude, one extra readout plus a 10 ms reference.

    Compute worst-case projected separation across two response shapes and
    four time constants in either direction. A single mechanism with known
    time constant is never assumed to identify the response. Estimates are
    local, homoscedastic and conditional on a common 10 ms reference signal.
    """
    taus = ([1.0, 10.0] if fast else []) + [30.0, 100.0, 300.0, 1000.0]
    solvers = [setup(cfg, "mose2", tau_us=t) for t in taus]
    reads = [modal_readout(d, p or 1e-6)[0] for d, p in solvers]
    target = reads[taus.index(100.0)](0.01, 0.01) if cfg.power_mW else 0.0
    out = []
    for w in [
        1.0,
        10.0,
        30.0,
        50.0,
        100.0,
        200.0,
        300.0,
        500.0,
        1000.0,
        2000.0,
        5000.0,
    ]:
        u = np.array([w, 10000.0])
        lumped = np.array([fraction(u, t) / fraction(10000.0, t) for t in taus])
        disk = np.array([fn(u * 1e-6, u * 1e-6) / fn(0.01, 0.01) for fn in reads])

        def distance(f, g):
            # For a true normalized f response, refit alternative g amplitude.
            return target * np.linalg.norm(f - g * np.dot(g, f) / np.dot(g, g)) / noise

        pairs = [
            (min(distance(f, g), distance(g, f)), a, b)
            for a, f in zip(taus, lumped)
            for b, g in zip(taus, disk)
        ]
        sep, ta, tb = min(pairs)
        out.append(
            dict(
                readout_us=w,
                noise_K=noise,
                matched_reference_rise_K=target,
                min_projected_separation_sigma=sep,
                confusable_one_tau_us=ta,
                confusable_rim_tau_us=tb,
            )
        )
    return pd.DataFrame(out)


def filtered_rise(d, p, elapsed, ramp=0.0, gate=0.0, where="mean"):
    """Read during heating after a linear turn-on and a trailing rectangular gate.

    Durations in seconds. A ramp driver averages shifted step responses.
    For t >= ramp + gate, the exponential deficit separates into a product.
    This is exact for each FV mode. No source overshoot or falling edge is assumed.
    """
    if min(ramp, gate, p) < 0 or elapsed + 1e-18 < ramp + gate:
        raise ValueError("Trailing gate must start after the optical ramp")
    rates, vectors, amplitudes = d._basis()
    coeff = p * amplitudes * d.observe(vectors.T)[where]

    def average(width):
        if not width:
            return 1.0
        z = rates * width
        return -np.expm1(-z) / z

    start = max(0.0, elapsed - ramp - gate)
    deficit = np.exp(-rates * start) * average(ramp) * average(gate)
    return float((1 - deficit) @ coeff)


def measurement_stress(cfg):
    """Illustrative integration times and turn-on ramps, not device specifications."""
    w = cfg.short_us * 1e-6
    rows = []
    for tau in sorted({cfg.tau_us, 1000.0}):
        d, p = setup(cfg, "mose2", tau_us=tau)
        mean_inf = d.observe(d.steady(p))["mean"]
        for a, b in [(0, 0), (0, 30), (30, 0), (0, 100), (100, 0), (100, 100)]:
            if a + b > cfg.short_us:
                continue
            peak = filtered_rise(d, p, w, a * 1e-6)
            measured = filtered_rise(d, p, w, a * 1e-6, b * 1e-6)
            rows.append(
                dict(
                    tau_us=tau,
                    ramp_us=a,
                    gate_us=b,
                    energy_nJ=1e9 * p * (w - a * 0.5e-6),
                    true_mean_K=T0 + peak,
                    gate_mean_K=T0 + measured,
                    bias_K=measured - peak,
                    apparent_fraction=measured / mean_inf if p else np.nan,
                )
            )
    return pd.DataFrame(rows)
