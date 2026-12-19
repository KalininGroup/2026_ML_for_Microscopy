"""Train and test contact point detectors on the digital twin, then run on real curves.

Usage: python detect.py <sbs_ps|ps_ldpe_106> [n_train]

Writes results/<name>.json and results/<name>_real.npz.
"""
import json
import pathlib
import sys

import joblib
import numpy as np
from sklearn.neural_network import MLPRegressor

from contact import wavemode as W

FEATURES = 150  # samples of the approach half that the network sees


def drive_stats(x, ns):
    t = np.arange(ns)
    free = (t < 0.2 * ns) | (t > 0.8 * ns)
    _, c = W.remove_drive(x, free)
    return (float(np.median(c[0])), float(np.median(np.hypot(c[1], c[2]))),
            float(np.median(np.arctan2(c[2], c[1])))), free


def real_noise_pools(real, free, ns, lines):
    """What the real instrument adds in free air: noise, drive distortion, leftover ringing.

    Returns stretches from even scan lines (training) and odd scan lines (testing).
    """
    pools = []
    for parity in (0, 1):
        parts = []
        for x in real.values():
            r, _ = W.remove_drive(x, free)
            line = np.repeat(np.arange(lines), len(x) // lines)
            r = r[line % 2 == parity]
            # end of one cycle followed by the start of the next: one stretch in free air
            parts.append(np.concatenate([r[:, int(0.8 * ns) :], r[:, : int(0.2 * ns)]], axis=1))
        pools.append(np.concatenate(parts))
    return pools


def add_noise(rng, x, pool):
    """Add random real stretches to each curve, joined by a smooth cross-fade."""
    n, ns = x.shape
    m = pool.shape[1]
    win = np.sin(np.pi * (np.arange(m) + 0.5) / m)
    out = np.zeros((n, ns + 2 * m))
    for start in range(0, ns + m, m // 2):
        out[:, start : start + m] += pool[rng.integers(len(pool), size=n)] * win
    return x + out[:, m : m + ns]


def generate(rng, n, probe, drive, mismatch=False, pool=None, jitter=False, batch=500, law=(1.0, 2.0)):
    xs, touches = [], []
    for lo in range(0, n, batch):
        p = W.sample_params(rng, min(batch, n - lo), *drive, law=law)
        pr = probe
        if mismatch:  # probe constants wrong by a few percent, noisier detector
            pr = dict(probe, f0=probe["f0"] * 1.03, q=probe["q"] * 0.85, k=probe["k"] * 1.05)
            p["noise"] = p["noise"] * 2
        if jitter:  # train for probe constants that are not quite what the file says
            pr = dict(probe, f0=probe["f0"] * rng.uniform(0.96, 1.04),
                      q=probe["q"] * rng.uniform(0.8, 1.2), k=probe["k"] * rng.uniform(0.93, 1.07))
        if pool is not None:
            p["noise"] = p["noise"] * 0.3
        x, _, touch = W.simulate(p, pr, rng)
        keep = touch > 0
        x, touch = x[keep], touch[keep]
        if pool is not None:
            x = add_noise(rng, x, pool)
        xs.append(x)
        touches.append(touch)
    return np.concatenate(xs), np.concatenate(touches)


# ---- the simple methods, on the raw curve with the free swing subtracted ----

def approach_window(ns):
    return int(0.1 * ns), int(0.55 * ns)


def threshold(x, free, ns, nsig=5.0):
    r, _ = W.remove_drive(x, free)
    sig = r[:, free].std(1, keepdims=True)
    lo, hi = approach_window(ns)
    above = np.abs(r[:, lo:hi]) > nsig * sig
    return np.where(above.any(1), lo + above.argmax(1), hi).astype(float)


def turning_point(x, free, ns):
    r, _ = W.remove_drive(x, free)
    lo, hi = approach_window(ns)
    return lo + r[:, lo:hi].argmin(1).astype(float)


def force_minimum(x, probe, free, ns):
    """Physics step only: deepest attraction before the push, ringing removed."""
    y, _ = W.remove_drive(W.inverse_force(x, probe), free)
    lo, hi = approach_window(ns)
    return lo + y[:, lo:hi].argmin(1).astype(float)


# ---- networks ----

def features(y, ns):
    lo, hi = approach_window(ns)
    idx = np.linspace(lo, hi - 1, FEATURES).round().astype(int)
    return y[:, idx]


def net_input(x, probe, free, ns, physics):
    y = W.inverse_force(x, probe) if physics else x
    r, _ = W.remove_drive(y, free)
    f = features(r, ns)
    return f / 5.0  # fixed scale (nN or nm), so curve size stays informative


def fit_ensemble(a, t, ns, members=5):
    nets = []
    for seed in range(members):
        rows = np.random.default_rng(seed).integers(len(a), size=len(a))
        net = MLPRegressor(hidden_layer_sizes=(128, 128, 64), batch_size=256, max_iter=60, alpha=1e-4,
                           early_stopping=True, n_iter_no_change=8, random_state=seed)
        net.fit(a[rows], t[rows] / ns * 10)
        nets.append(net)
    return nets


def predict(nets, a, ns):
    out = np.stack([n.predict(a) for n in nets]) * ns / 10
    return out.mean(0), out.std(0)


def force_threshold(x, probe, free, ns, nsig):
    """The same threshold, applied after the ringing is removed. No network, no model."""
    return threshold(W.inverse_force(x, probe), free, ns, nsig)


def outside(basis, mean, a):
    """How far a network input lies from anything the simulator produced."""
    c = a - mean
    return np.linalg.norm(c - c @ basis.T @ basis, axis=1)


def height_error(x_clean_est, est, touch):
    """nm between the tip height at the estimated and the true contact sample."""
    t = np.arange(x_clean_est.shape[1])
    return np.array([abs(np.interp(e, t, row) - np.interp(tr, t, row))
                     for row, e, tr in zip(x_clean_est, est, touch)])


def summarise(x, est, touch, probe):
    us = 1e6 / probe["fm"] / probe["samples"]
    smooth = W.inverse_force(x, dict(probe, f0=1e12, q=1e12, k=1.0))  # low-pass only
    e_us = np.abs(est - touch) * us
    e_nm = height_error(smooth, est, touch)
    return dict(median_us=float(np.median(e_us)), p90_us=float(np.percentile(e_us, 90)),
                median_nm=float(np.median(e_nm)), p90_nm=float(np.percentile(e_nm, 90)))


def main(name, n_train):
    real, probe = W.load(name)
    ns = probe["samples"]
    drive, free = drive_stats(real["forward"], ns)
    rng = np.random.default_rng(1)

    pool_train, pool_test = real_noise_pools(real, free, ns, probe["lines"])
    # half the training curves carry white noise, half carry real instrument noise
    parts = [generate(rng, n_train // 2, probe, drive, jitter=True),
             generate(rng, n_train // 2, probe, drive, jitter=True, pool=pool_train)]
    x_tr, t_tr = (np.concatenate(v) for v in zip(*parts))
    print("train curves", len(x_tr), flush=True)
    sets = {"test": generate(rng, 3000, probe, drive),
            "mismatched": generate(rng, 3000, probe, drive, mismatch=True),
            "real_noise": generate(rng, 3000, probe, drive, pool=pool_test),
            "unseen_law": generate(rng, 3000, probe, drive, law=(2.2, 2.5))}
    cal = [generate(rng, 1000, probe, drive, jitter=True),
           generate(rng, 1000, probe, drive, jitter=True, pool=pool_train)]
    x_cal, t_cal = (np.concatenate(v) for v in zip(*cal))

    nets = {}
    for label, physics in (("net_raw", False), ("net_physics", True)):
        nets[label] = fit_ensemble(net_input(x_tr, probe, free, ns, physics), t_tr, ns)
        print("trained", label, flush=True)

    # conformal calibration: scale so that 90% of calibration errors fall inside
    mean, sd = predict(nets["net_physics"], net_input(x_cal, probe, free, ns, True), ns)
    scale = float(np.quantile(np.abs(mean - t_cal) / (sd + 1), 0.9))

    settings = (2, 3, 5, 8, 12, 20, 40)
    nsig = min(settings, key=lambda s: np.median(np.abs(threshold(x_cal, free, ns, s) - t_cal)))
    nsig_f = min(settings, key=lambda s: np.median(np.abs(force_threshold(x_cal, probe, free, ns, s) - t_cal)))

    # flag rules, all limits set on simulations only
    a_tr = net_input(x_tr[:8000], probe, free, ns, True)
    centre = a_tr.mean(0)
    basis = np.linalg.svd(a_tr - centre, full_matrices=False)[2][:30]
    a_cal = net_input(x_cal, probe, free, ns, True)
    limits = dict(
        wide=float(np.quantile(scale * (sd + 1), 0.95)),
        unfamiliar=float(np.quantile(outside(basis, centre, a_cal), 0.99)),
        disagree=float(np.quantile(np.abs(mean - force_threshold(x_cal, probe, free, ns, nsig_f)), 0.95)),
    )

    def flags(x, est, half):
        a = net_input(x, probe, free, ns, True)
        return dict(wide=half > limits["wide"],
                    unfamiliar=outside(basis, centre, a) > limits["unfamiliar"],
                    disagree=np.abs(est - force_threshold(x, probe, free, ns, nsig_f)) > limits["disagree"])

    results = {"n_train": len(x_tr), "interval_scale": scale, "threshold_nsig": nsig, "flag_limits": limits}
    for label, (x, t) in sets.items():
        # the threshold gets its best setting on each test set, which favours it
        best = min(settings, key=lambda s: np.median(np.abs(threshold(x, free, ns, s) - t)))
        est = {"threshold": threshold(x, free, ns, best),
               "turning_point": turning_point(x, free, ns),
               "force_minimum": force_minimum(x, probe, free, ns)}
        est["clean_threshold"] = force_threshold(x, probe, free, ns, min(
            settings, key=lambda s: np.median(np.abs(force_threshold(x, probe, free, ns, s) - t))))
        for k, physics in (("net_raw", False), ("net_physics", True)):
            mean, sd = predict(nets[k], net_input(x, probe, free, ns, physics), ns)
            est[k] = mean
        results[label] = {k: summarise(x, v, t, probe) for k, v in est.items()}
        half = scale * (sd + 1)  # sd belongs to net_physics, the last one predicted
        err = np.abs(est["net_physics"] - t)
        results[label]["coverage_of_90pct_interval"] = float(np.mean(err <= half))
        sure = half <= np.median(half)
        bad = np.any(list(flags(x, est["net_physics"], half).values()), axis=0)
        us = 1e6 / probe["fm"] / ns
        results[label]["flagged_share"] = float(bad.mean())
        results[label]["median_us_flagged"] = float(np.median(err[bad]) * us) if bad.any() else None
        results[label]["median_us_unflagged"] = float(np.median(err[~bad]) * us)
        results[label]["share_of_misses_over_2us_flagged"] = (
            float(bad[err * us > 2].mean()) if (err * us > 2).any() else None)
        results[label]["median_us_confident_half"] = float(
            np.median(err[sure]) * 1e6 / probe["fm"] / ns)

    # same generosity on real data: the threshold's best forward/backward agreement
    with np.errstate(invalid="ignore"):
        results["real_fwd_bwd_r_threshold_best"] = float(max(np.nan_to_num(np.corrcoef(
            threshold(real["forward"], free, ns, s), threshold(real["backward"], free, ns, s))[0, 1])
            for s in settings))

    out = pathlib.Path("results")
    out.mkdir(exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(results, indent=2))
    joblib.dump(dict(nets=nets["net_physics"], scale=scale, drive=drive), out / f"{name}.nets")
    real_out = {}
    for direction, x in real.items():
        mean, sd = predict(nets["net_physics"], net_input(x, probe, free, ns, True), ns)
        real_out[direction] = mean
        real_out[direction + "_half"] = scale * (sd + 1)
        real_out[direction + "_threshold"] = threshold(x, free, ns, nsig)
        real_out[direction + "_turning"] = turning_point(x, free, ns)
        real_out[direction + "_clean_threshold"] = force_threshold(x, probe, free, ns, nsig_f)
        for k, v in flags(x, mean, real_out[direction + "_half"]).items():
            real_out[f"{direction}_flag_{k}"] = v
    np.savez(out / f"{name}_real.npz", **real_out)
    us = 1e6 / probe["fm"] / ns
    results["real_fwd_bwd_median_us"] = {
        k: float(np.median(np.abs(real_out["forward" + s] - real_out["backward" + s])) * us)
        for k, s in (("ours", ""), ("threshold", "_threshold"), ("clean_threshold", "_clean_threshold"))}
    flagged = {k: float(np.mean([real_out[f"{d}_flag_{k}"] for d in real]))
               for k in ("wide", "unfamiliar", "disagree")}
    flagged["any"] = float(np.mean([np.any([real_out[f"{d}_flag_{k}"] for k in ("wide", "unfamiliar", "disagree")], axis=0)
                                    for d in real]))
    results["real_flagged_share"] = flagged
    results["real_fwd_bwd_r_ours"] = float(np.corrcoef(real_out["forward"], real_out["backward"])[0, 1])
    (out / f"{name}.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 30000)
