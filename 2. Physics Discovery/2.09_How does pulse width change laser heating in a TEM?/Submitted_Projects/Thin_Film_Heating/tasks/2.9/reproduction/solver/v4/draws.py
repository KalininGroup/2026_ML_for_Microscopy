"""500 paired pulse draws and a 200-draw synthetic measurement design check."""
import json
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from heat2 import Radial, T0

HERE = Path(__file__).resolve().parent
SEED = 290417
N_TRAIN, N_HIDDEN = 500, 200
CW_TARGET = 16.85656713270249
INPUT_CSV = HERE.parent / "inputs.csv"
with INPUT_CSV.open(newline="") as handle:
    INPUTS = {row["name"]: row for row in csv.DictReader(handle)}

def input_limits(name):
    row = INPUTS[name]
    return float(row["low"]), float(row["mid"]), float(row["high"])

def loguniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

def sample_draw(rng):
    ka_lo, _, ka_hi = input_limits("MoSe2_conductivity")
    ks_lo, _, ks_hi = input_limits("SiN_conductivity")
    cs_lo, _, cs_hi = input_limits("SiN_volumetric_heat_capacity")
    a_lo, _, a_hi = input_limits("absorptance_substrate")
    eta_lo, _, eta_hi = input_limits("delivered_power_fraction")
    _, _, eps_hi = input_limits("emissivity")
    eps_lo, _, _ = input_limits("emissivity")
    _, precursor_pct, _ = input_limits("absorptance_precursor")
    return {
        "ka": loguniform(rng, ka_lo, ka_hi), "ks": loguniform(rng, ks_lo, ks_hi),
        "cs": float(rng.uniform(cs_lo, cs_hi)),
        "substrate_abs": float(rng.uniform(a_lo, a_hi)) / 100,
        "precursor_abs": precursor_pct / 100,
        "eta": float(rng.uniform(eta_lo, eta_hi)),
        # Metadata does not say whether the reported axes are 1/e^2 radii
        # or diameters; diameter interpretation halves the beam radii.
        "spot_scale": float(0.5 if rng.random() < 0.5 else 1.0),
        "emissivity": float(rng.uniform(eps_lo, eps_hi)),
    }

def effective_absorb(d):
    return (d["substrate_abs"] + d["precursor_abs"]) * d["eta"]

def forward(d, trace=False):
    absorb = effective_absorb(d)
    m = Radial(ka=d["ka"], ks=d["ks"], cs=d["cs"], absorb=absorb,
               spot_scale=d["spot_scale"], emissivity=d["emissivity"])
    long = m.solve(power=0.0092, width=0.010, t_end=0.010,
                   dt=0.002 if trace else 0.010)
    short = m.solve(power=0.0092, width=0.0003, t_end=0.0003, dt=0.0003)
    rise_long = float(long[-1, 1] - T0)
    rise_short = float(short[-1, 1] - T0)
    out = {
        "delta_short_minus_long_K": rise_short - rise_long,
        "rise_long_K": rise_long, "rise_short_K": rise_short,
        "absorbed_mW": 9.2 * absorb,
        "pcrit_mW": (500.0 - T0) / (rise_long / 9.2),
    }
    if trace:
        out["trace_K"] = long[1:, 1].tolist()
    cw = Radial(ka=d["ka"], ks=d["ks"], cs=d["cs"],
                absorb=d["substrate_abs"], spot_scale=d["spot_scale"],
                emissivity=d["emissivity"])
    bare_rise = cw.steady(power=0.001)
    out["cw_K_per_mW"] = float(np.average(bare_rise[cw.hole], weights=cw.area[cw.hole]))
    return out

def weighted_q(x, w, qs=(0.05, 0.5, 0.95)):
    order = np.argsort(x)
    x, w = np.asarray(x)[order], np.asarray(w)[order]
    cdf = (np.cumsum(w) - 0.5 * w) / np.sum(w)
    return np.interp(qs, cdf, x).tolist()

def likelihood_weights(pred, obs, sigma):
    z = (np.asarray(pred) - np.asarray(obs)) / np.asarray(sigma)
    logw = -0.5 * np.sum(z * z, axis=tuple(range(1, z.ndim))) if z.ndim > 1 else -0.5 * z * z
    logw -= np.max(logw)
    w = np.exp(logw)
    return w / w.sum()

def measurement_study(train_y, hidden_y, rng):
    prior = np.array([x["delta_short_minus_long_K"] for x in train_y])
    prior_q = np.quantile(prior, [0.05, 0.95])
    prior_width = float(prior_q[1] - prior_q[0])
    train_trace = np.array([x["trace_K"] for x in train_y])
    train_pcrit = np.array([x["pcrit_mW"] for x in train_y])
    train_abs = np.array([x["absorbed_mW"] for x in train_y])
    candidates = {name: {"coverage": [], "width": []} for name in
                  ("temperature_trace", "known_transition_power", "absorbed_power")}
    hidden_delta = np.array([x["delta_short_minus_long_K"] for x in hidden_y])
    for j, truth in enumerate(hidden_y):
        sigma_trace = 20.0
        obs = np.array(truth["trace_K"]) + rng.normal(0, sigma_trace, len(truth["trace_K"]))
        w = likelihood_weights(train_trace, obs, np.full(len(obs), sigma_trace))
        q = weighted_q(prior, w)
        candidates["temperature_trace"]["coverage"].append(q[0] <= hidden_delta[j] <= q[2])
        candidates["temperature_trace"]["width"].append(q[2] - q[0])

        sigma = max(0.08 * truth["pcrit_mW"], 0.02)
        obs = truth["pcrit_mW"] + rng.normal(0, sigma)
        sigmas = np.maximum(0.08 * train_pcrit, 0.02)
        w = likelihood_weights(train_pcrit, obs, sigmas)
        q = weighted_q(prior, w)
        candidates["known_transition_power"]["coverage"].append(q[0] <= hidden_delta[j] <= q[2])
        candidates["known_transition_power"]["width"].append(q[2] - q[0])

        sigma = max(0.10 * truth["absorbed_mW"], 0.005)
        obs = truth["absorbed_mW"] + rng.normal(0, sigma)
        sigmas = np.maximum(0.10 * train_abs, 0.005)
        w = likelihood_weights(train_abs, obs, sigmas)
        q = weighted_q(prior, w)
        candidates["absorbed_power"]["coverage"].append(q[0] <= hidden_delta[j] <= q[2])
        candidates["absorbed_power"]["width"].append(q[2] - q[0])

    result = {}
    for key, value in candidates.items():
        coverage = float(np.mean(value["coverage"]))
        width = float(np.median(value["width"]))
        result[key] = {
            "coverage_90": coverage, "median_interval_width_K": width,
            "prior_interval_width_K": prior_width,
            "width_reduction_fraction": 1 - width / prior_width,
            "passes_limits": bool(0.85 <= coverage <= 0.95 and width <= 0.9 * prior_width),
        }
    result["assumed_measurement_noise"] = {
        "temperature_trace": "20 K independent error at 0.2, 0.4, 0.6, 0.8, and 1.0 pulse widths",
        "known_transition_power": "8% relative power error, known 500 K transition, 10 ms pulse",
        "absorbed_power": "10% relative error in effective absorbed power",
    }
    return result

def main():
    rng = np.random.default_rng(SEED)
    train = [sample_draw(rng) for _ in range(N_TRAIN)]
    train_y = [forward(d, trace=True) for d in train]
    hidden = [sample_draw(rng) for _ in range(N_HIDDEN)]
    hidden_y = [forward(d, trace=True) for d in hidden]
    delta = np.array([x["delta_short_minus_long_K"] for x in train_y])
    cw = np.array([x["cw_K_per_mW"] for x in train_y])
    # Factor-of-two log scatter is a deliberately broad, explicit transfer model.
    logs = -0.5 * (np.log(cw / CW_TARGET) / np.log(2.0)) ** 2
    weights = np.exp(logs - logs.max())
    weights /= weights.sum()
    ess = float(1 / np.sum(weights**2))
    with_point = weighted_q(delta, weights)
    without_point = np.quantile(delta, [0.05, 0.5, 0.95]).tolist()
    long_rises = np.array([x["rise_long_K"] for x in train_y])
    short_rises = np.array([x["rise_short_K"] for x in train_y])

    result = {
        "seed": SEED, "draws": N_TRAIN, "hidden_draws": N_HIDDEN,
        "pulse_power_mW": 9.2, "long_width_s": 0.010, "short_width_s": 0.0003,
        "difference_definition": "T(short) minus T(long), paired same-draw end-of-pulse hole mean (K)",
        "difference_90_interval_K_without_CW": [without_point[0], without_point[2]],
        "difference_median_K_without_CW": without_point[1],
        "share_short_cooler_without_CW": float(np.mean(delta < 0)),
        "end_temperature_90_interval_K_without_CW": {
            "10ms": (T0 + np.quantile(long_rises, [0.05, 0.95])).tolist(),
            "300us": (T0 + np.quantile(short_rises, [0.05, 0.95])).tolist(),
        },
        "end_temperature_90_interval_K_with_CW": {
            "10ms": (T0 + np.asarray(weighted_q(long_rises, weights, (0.05, 0.95)))).tolist(),
            "300us": (T0 + np.asarray(weighted_q(short_rises, weights, (0.05, 0.95)))).tolist(),
        },
        "difference_90_interval_K_with_CW": [with_point[0], with_point[2]],
        "difference_median_K_with_CW": with_point[1],
        "share_short_cooler_with_CW": float(np.sum(weights[delta < 0])),
        "CW_target_K_per_mW": CW_TARGET,
        "CW_weighting": "factor-of-two log-scatter likelihood; comparison only, not validation",
        "CW_weight_ESS": ess,
        "CW_predicted_prior_quantiles_K_per_mW": np.quantile(cw, [0.05, 0.5, 0.95]).tolist(),
        "nominal_incident_energy_long_J": 9.2e-3 * 0.010,
        "nominal_incident_energy_short_J": 9.2e-3 * 0.0003,
        "nominal_absorbed_energy_quantiles_long_J": np.quantile([9.2e-3 * 0.010 * effective_absorb(d) for d in train], [0.05, 0.5, 0.95]).tolist(),
        "nominal_absorbed_energy_quantiles_short_J": np.quantile([9.2e-3 * 0.0003 * effective_absorb(d) for d in train], [0.05, 0.5, 0.95]).tolist(),
        "measurement_design": measurement_study(train_y, hidden_y, rng),
        "input_file": "inputs.csv",
        "sampled_inputs": ["MoSe2 conductivity low–high from inputs.csv, log-uniform",
                           "SiN conductivity low–high from inputs.csv, log-uniform",
                           "SiN volumetric heat capacity low–high from inputs.csv, uniform",
                           "substrate absorptance low–high from inputs.csv, uniform percent converted to fraction",
                           "precursor absorptance mid from inputs.csv",
                           "delivered power fraction low–high from inputs.csv, uniform",
                           "reported spot axes interpreted as radii or diameters, equal probability",
                           "emissivity low–high from inputs.csv, uniform"],
        "limitations": ["no sample-specific thermal property or absorptance measurements", "no transient temperature observation",
                        "linear properties and linearized radiation", "CW point is from bare suspended MoSe2 at 77 K, and weighted condition has transfer uncertainty"],
    }
    (HERE / "draws.json").write_text(json.dumps(result, indent=2))
    med_idx = int(np.argmin(np.abs(delta - np.median(delta))))
    d = train[med_idx]
    model = Radial(ka=d["ka"], ks=d["ks"], cs=d["cs"], absorb=effective_absorb(d),
                   spot_scale=d["spot_scale"], emissivity=d["emissivity"])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for width, color, label in ((0.010, "#c74a3b", "10 ms pulse"), (0.0003, "#287b67", "300 µs pulse")):
        curve = model.solve(power=0.0092, width=width, t_end=1.5 * width, dt=width / 200)
        ax.plot(curve[:, 0] * 1e3, curve[:, 1], color=color, lw=2.2, label=label)
        ax.axvline(width * 1e3, color=color, ls="--", alpha=.55)
    ax.set_xlabel("time since pulse start (ms)")
    ax.set_ylabel("simulated mean temperature over hole (K)")
    ax.set_title("Simulation: same incident power, shorter pulse")
    ax.text(.99, .97, "simulation, not a measured temperature", transform=ax.transAxes,
            ha="right", va="top", fontsize=9, color="#8a2f2c")
    ax.grid(alpha=.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "pulse_curves.png", dpi=180)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
