"""Case definitions, optical thermometry, passive inverse problem and scenario models."""

from dataclasses import dataclass, replace
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.constants import Avogadro, R as GAS
from scipy.optimize import brentq
from thermal import load_exposures, bare_conductance, scenarios, run_case
from cw_reference import analyze_cw
from .optics import Spot, infer_edge, stack, point_green
from .disk import Membrane, Disk, time_axis

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SETTINGS = json.loads((ROOT / "settings.json").read_text())
D_MO = SETTINGS["mose2_thickness_nm"] * 1e-9
D_GR = SETTINGS["graphene_thickness_nm"] * 1e-9
EXPOSURES = load_exposures(DATA)
META = pd.read_csv(DATA / "published-exposure-metadata.csv").set_index("record_id")
M = META.loc["S2-c"]
BEAM = Spot(
    M.grid_hole_diameter_um * 0.5e-6,
    M.reported_spot_a_um * 1e-6,
    M.reported_spot_b_um * 1e-6,
)
CW = analyze_cw(DATA)
SLOPE = CW["fitted_slope_K_per_mW"]
T0 = SETTINGS["start_temperature_K"]
MO_ABS = EXPOSURES["mose2"].substrate_abs[1]
GR_ABS = EXPOSURES["graphene"].substrate_abs[1]
AF = EXPOSURES["mose2"].film_abs


@dataclass(frozen=True)
class Config:
    power_mW: float = float(M.reported_laser_power_mW)
    long_ms: float = float(M.pulse_width_ms)
    short_us: float = 300.0
    tau_us: float = 100.0
    rings: int = 80
    seed: int = 2909
    samples: int = 512

    def __post_init__(self):
        if (
            not np.isfinite(list(vars(self).values())).all()
            or self.power_mW < 0
            or min(self.long_ms, self.short_us, self.tau_us) <= 0
            or self.rings < 8
            or self.samples < 8
        ):
            raise ValueError(
                "Check power, widths, time constant, sample count and mesh"
            )

    @property
    def cases(self):
        return [
            ("S1", "graphene", self.long_ms * 1e-3),
            ("S2", "mose2", self.long_ms * 1e-3),
            ("short", "mose2", self.short_us * 1e-6),
        ]


def areal_capacity(material):
    """Room-temperature proxy in J m⁻² K⁻¹ from one primitive cell's molar capacity."""
    # Liu et al. p.8640. MoSe2 bulk proxy, graphite proxy and classical
    # 3 atoms x 3 modes per WSe2 formula unit. One formula unit or two C per cell.
    a_A, molar = {
        "mose2": (3.283, 16.87 * 4.184),
        "graphene": (2.445, 2 * 8.11),
        "wsex": (3.297, 9 * GAS),
    }[material]
    return molar / (Avogadro * np.sqrt(3) / 2 * (a_A * 1e-10) ** 2)


def edge_for(
    k=59.0,
    a=MO_ABS,
    obs="mean",
    delivery=1.0,
    spot=BEAM,
    d=D_MO,
    slope=SLOPE,
    external=0.0,
):
    return infer_edge(slope, spot, k * d, a, obs, delivery) / (1 + external)


def inverse_map():
    """Signed edge resistance in K/W for each hypothesized CW observation and delivery."""
    out = []
    k = np.unique(np.r_[np.arange(10, 101), 20, 41, 59, 77])
    aa = np.linspace(0.03, 0.085, 56)
    for obs in ("mean", 0.0, 0.5, 0.75, 0.9):
        for delivery in (0.5, 0.75, 1.0):
            a, x = np.meshgrid(aa, k)
            r = edge_for(x.ravel(), a.ravel(), obs, delivery)
            out.append(
                pd.DataFrame(
                    dict(
                        observation=str(obs),
                        delivery=delivery,
                        k_W_mK=x.ravel(),
                        absorptance=a.ravel(),
                        edge_K_W=r,
                        passive=r >= 0,
                    )
                )
            )
    return pd.concat(out, ignore_index=True)


def thresholds():
    out = []
    for obs in ("mean", 0.0, 0.5, 0.75, 0.9):
        b = BEAM.shape(obs)
        req = b * BEAM.overlap() * MO_ABS / (SLOPE * 1e3)
        out.append(
            dict(
                observation=str(obs),
                b=b,
                min_sheet_nW_K=req * 1e9,
                min_k_W_mK=req / D_MO,
                edge_at_59_MK_W=edge_for(obs=obs) * 1e-6,
                max_delivery_k20=20 * D_MO / req,
                max_A_k20_pct=100 * MO_ABS * 20 * D_MO / req,
                edge_at_20_MK_W=edge_for(20, obs=obs) * 1e-6,
            )
        )
    return pd.DataFrame(out)


def probe_scan():
    """Local linear read-out. Move probe and laser together as an alignment alternative."""
    out = []
    for u in [0.0, 0.25, 0.5, 0.75, 0.85, 0.9]:
        for follows in (False, True):
            b = replace(BEAM, dx=BEAM.R * u if follows else 0.0)
            g = point_green(b, u)
            out.append(
                dict(
                    probe_r_R=u,
                    beam_follows=follows,
                    overlap=b.overlap(),
                    point_b=g,
                    azimuthal_b=b.shape(u),
                    min_k_W_mK=g * b.overlap() * MO_ABS / (1e3 * SLOPE * D_MO),
                )
            )
    return pd.DataFrame(out)


def calibration():
    """Repeat the inversion by scalar root-finding on the original coth expression."""
    d = pd.DataFrame(CW["points"])
    p = d.reported_power_mW.to_numpy()
    e = d.digitized_exciton_A_eV.to_numpy()
    ep = CW["phonon_energy_eV"]
    S = CW["electron_phonon_coupling"]
    Tm = CW["mount_temperature_K"]

    def shift(t):
        return S * ep * (1 / np.tanh(ep / (2 * 8.617333262145e-5 * t)) - 1)

    d["root_K"] = [
        brentq(lambda t: shift(t) - shift(Tm) - v, 1, 2000) for v in e[0] - e
    ]
    dr = d.root_K.to_numpy() - Tm
    d["leave_one_out_slope_K_mW"] = [
        np.delete(p, i) @ np.delete(dr, i) / (np.delete(p, i) @ np.delete(p, i))
        for i in range(len(p))
    ]
    d["SI_approx_rise_K"] = 17 * p
    return d


def cw_forward(n=80):
    """Independent steady FV predictions for bare film, with and without a fitted edge."""
    rows = []
    for k, a, obs, eta in [
        (59, 0.06, "mean", 1),
        (59, 0.06, 0.0, 1),
        (59, 0.05, 0.0, 1),
        (77, 0.06, 0.0, 1),
        (59, 0.06, 0.5, 1),
        (20, 0.06, "mean", 1),
        (20, 0.06, "mean", 0.5),
        (20, 0.06, 0.9, 1),
    ]:
        edge = edge_for(k, a, obs, eta)
        power = 1e-3 * eta * BEAM.overlap() * a

        def slope_at(boundary):
            d = Disk(Membrane(k * D_MO, areal_capacity("mose2"), boundary), BEAM, n)
            field = d.observe(d.steady(power), local=0.0 if obs == "mean" else obs)
            return field["mean" if obs == "mean" else "local"]

        rows.append(
            dict(
                k_W_mK=k,
                absorption=a,
                observation=str(obs),
                delivery=eta,
                fixed_edge_K_mW=slope_at(0.0),
                required_edge_MK_W=edge * 1e-6,
                compatible=bool(edge >= 0),
                fitted_FV_K_mW=slope_at(edge) if edge >= 0 else np.nan,
            )
        )
    return pd.DataFrame(rows)


def baseline(cfg):
    """Use the archived one-temperature implementation and its original uncertainty grid."""
    g = bare_conductance(EXPOSURES["mose2"], SLOPE)
    rows = []
    traces = []
    for key, support, width in cfg.cases:
        series = list(scenarios(support, EXPOSURES, SETTINGS, g))
        c, row, _ = run_case(support, key, cfg.power_mW, width * 1e3, series, T0)
        s = next(s for s in series if s.nominal)
        rows.append(dict(case=key, **row, G_uW_K=s.g_W_K * 1e6, C_pJ_K=s.c_J_K * 1e12))
        traces.append(
            pd.DataFrame(
                dict(
                    case=key,
                    elapsed_ms=c["time_ms"],
                    low_K=c["temp_low_K"],
                    mean_K=c["temp_nominal_K"],
                    high_K=c["temp_high_K"],
                )
            )
        )
    return pd.DataFrame(rows), pd.concat(traces, ignore_index=True)


@dataclass(frozen=True)
class Transfer:
    """All changes describe hypotheses. CW and pulse optical delivery can differ."""

    anchor_k: float = 59.0
    anchor_a: float = MO_ABS
    obs: object = "mean"
    delivery_cw: float = 1.0
    delivery_pulse: float = 1.0
    k_mo: float = 59.0
    k_gr: float = 2000.0
    k_film: float = 0.0  # parallel pathway at one connected layer-equivalent
    loading: float = 1.0  # equivalent areal loading relative to the 40-shot deposit
    a_mo: float = MO_ABS
    a_film: float = AF
    edge_factor: float = 1.0
    drift_x_um: float = 0.0
    eta_cw: float = 0.0
    eta_pulse: float = 0.0

    @property
    def rim(self):
        raw = edge_for(
            self.anchor_k,
            self.anchor_a,
            self.obs,
            self.delivery_cw,
            external=self.eta_cw,
        )
        if raw < 0:
            raise ValueError("Incompatible CW observation and transport parameters")
        return raw * self.edge_factor


def setup(cfg, support, model=Transfer(), tau_us=None, boundary="dynamic"):
    """Build the same material for both MoSe₂ pulses. No pulse width enters here."""
    if support not in EXPOSURES or boundary not in ("fixed", "static", "dynamic"):
        raise ValueError("Unknown substrate or edge")
    if (
        min(
            model.loading,
            model.k_film,
            model.delivery_pulse,
            model.edge_factor,
            model.eta_cw,
            model.eta_pulse,
        )
        < 0
    ):
        raise ValueError("Parameters must be nonnegative")
    if min(model.k_mo, model.k_gr) <= 0 or (tau_us is not None and tau_us < 0):
        raise ValueError(
            "Sheet conductivity must be positive and response time nonnegative"
        )
    mo = support == "mose2"
    k = model.k_mo * D_MO if mo else model.k_gr * D_GR
    ca = areal_capacity(support) + model.loading * areal_capacity("wsex")
    k += model.k_film * D_MO * model.loading
    a = stack(model.a_mo if mo else GR_ABS, model.a_film, model.loading)
    spot = replace(BEAM, dx=model.drift_x_um * 1e-6)
    p = cfg.power_mW * 1e-3 * model.delivery_pulse * spot.overlap() * a
    rim = 0.0 if boundary == "fixed" else model.rim
    tau = (cfg.tau_us if tau_us is None else tau_us) * 1e-6
    c = tau / rim if boundary == "dynamic" and rim > 0 else 0.0
    m = Membrane(k, ca, rim, c, model.eta_pulse if rim else 0.0)
    return Disk(m, spot, cfg.rings), p


def required(cfg, model=Transfer()):
    rows, curves, profiles = [], [], []
    for name, support, w in cfg.cases:
        d, p = setup(cfg, support, model)
        tau = cfg.tau_us * 1e-6
        times = time_axis(w, tau)
        states = d.response(times, w, p)
        tr = d.observe(states, p * (times <= w))
        idx = np.searchsorted(times, w)
        point = {
            key + "_K": v[idx] + (0.0 if key == "gradient" else T0)
            for key, v in tr.items()
        }
        rows.append(
            dict(
                case=name,
                width_ms=1e3 * w,
                absorbed_uW=p * 1e6,
                absorbed_nJ=p * w * 1e9,
                **point,
            )
        )
        curves.append(
            pd.DataFrame(
                dict(
                    case=name,
                    elapsed_ms=times * 1e3,
                    **{
                        k + "_K": v + (0.0 if k == "gradient" else T0)
                        for k, v in tr.items()
                    },
                )
            )
        )
        profiles.append(
            pd.DataFrame(
                dict(
                    case=name,
                    r_um=1e6 * np.r_[0, d.r, d.spot.R],
                    temperature_K=T0
                    + np.r_[tr["centre"][idx], states[idx, : d.n], tr["edge"][idx]],
                )
            )
        )
    return (
        pd.DataFrame(rows),
        pd.concat(curves, ignore_index=True),
        pd.concat(profiles, ignore_index=True),
    )


def capacities(cfg):
    base, _ = baseline(cfg)
    rows = []
    for support in ("mose2", "graphene"):
        d, p = setup(cfg, support, boundary="static")
        cf = d.capacity.sum()
        eff = base.loc[base.substrate == support, "C_pJ_K"].iloc[0] * 1e-12
        cb = cfg.tau_us * 1e-6 / d.m.edge
        rows.append(
            dict(
                substrate=support,
                sheet_nW_K=d.m.sheet * 1e9,
                substrate_mJ_m2K=areal_capacity(support) * 1e3,
                precursor_mJ_m2K=areal_capacity("wsex") * 1e3,
                stack_fJ_K=cf * 1e15,
                slow_film_mode_ns=1e9 / d._basis()[0][0],
                archived_pJ_K=eff * 1e12,
                archived_to_stack=eff / cf,
                reservoir_pJ_K=cb * 1e12,
                SiN_equivalent_radius_um=1e6
                * np.sqrt(BEAM.R**2 + cb / (np.pi * 200e-9 * 3100 * 700)),
            )
        )
    return pd.DataFrame(rows)


def eels_mixing(n=160):
    """Proxy for unresolved spectral mixing, not a reconstruction of the raw line shape."""
    d = Disk(Membrane(59 * D_MO, areal_capacity("mose2"), edge_for()), BEAM, n)
    s = calibration()
    ep = CW["phonon_energy_eV"]
    kb = 8.617333262145e-5
    p = s.reported_power_mW.to_numpy()
    dt = np.outer(p, d.steady(BEAM.overlap() * MO_ABS * 1e-3))
    # If local peaks received equal area weight, a first moment averages phonon occupation.
    nbar = (1 / np.expm1(ep / (kb * (77.0 + dt)))) @ d.weights
    effective = ep / (kb * np.log1p(1 / nbar)) - 77.0
    return pd.DataFrame(
        dict(
            power_mW=p,
            mean_rise_K=dt @ d.weights,
            spectral_proxy_rise_K=effective,
            difference_K=effective - dt @ d.weights,
        )
    )


def audit_optics():
    """Power and overlap consequences of interpretations, labelled counterfactuals."""
    cases = [
        ("Projected radii", BEAM),
        ("Axial offset R/2", replace(BEAM, dx=0.5 * BEAM.R)),
        ("Transverse offset R/2", replace(BEAM, dy=0.5 * BEAM.R)),
        ("Radii up 10%", replace(BEAM, wx=1.1 * BEAM.wx, wy=1.1 * BEAM.wy)),
        ("Radii down 10%", replace(BEAM, wx=0.9 * BEAM.wx, wy=0.9 * BEAM.wy)),
        ("Error: dimensions halved", replace(BEAM, wx=0.5 * BEAM.wx, wy=0.5 * BEAM.wy)),
        (
            "Error: tilt applied twice",
            replace(BEAM, wx=BEAM.wx / np.cos(np.deg2rad(40))),
        ),
    ]
    return pd.DataFrame(
        [
            dict(
                geometry=label,
                F=spot.overlap(),
                mean_b=spot.shape("mean"),
                min_k_W_mK=spot.shape("mean")
                * spot.overlap()
                * MO_ABS
                / (1000 * SLOPE * D_MO),
                on_disk_uW=9200 * spot.overlap(),
                absorbed_Mo_uW=9200 * spot.overlap() * stack(MO_ABS),
            )
            for label, spot in cases
        ]
    )


def protocol():
    tab = pd.read_csv(DATA / "movie-frame-pulse-map.csv")
    steps = pd.read_csv(DATA / "figure-s5-pulse-schedule.csv").set_index("power_step")
    out = []
    for movie in ("S1", "S2"):
        row = META.loc[movie + "-c"]
        for step in (15, 16):
            s = steps.loc[step]
            frames = tab[(tab.movie_id == movie) & (tab.figure_s5_step == step)]
            sequence = np.arange(s.first_pulse_number, s.last_pulse_number + 1)
            if not (
                np.array_equal(frames.inferred_nominal_pulse_ordinal, sequence)
                and np.array_equal(frames.frame_index_0_based, sequence)
                and np.all(frames.power_label_mW == s.approx_laser_power_mW)
                and s.pulse_width_ms == row.pulse_width_ms
                and s.repetition_rate_Hz == row.repetition_rate_Hz
            ):
                raise ValueError(f"Input mismatch at {movie}, step {step}")
            out.append(
                dict(
                    movie=movie,
                    step=step,
                    frames=f"{sequence[0]}–{sequence[-1]}",
                    playback_s=f"{frames.playback_time_s.min():.2f}–{frames.playback_time_s.max():.2f}",
                    mW=s.approx_laser_power_mW,
                    pulses=s.pulses_per_step,
                    width_ms=s.pulse_width_ms,
                    spacing_s=s.pulse_spacing_s,
                )
            )
    return pd.DataFrame(out)
