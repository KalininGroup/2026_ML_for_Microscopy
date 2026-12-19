"""A WaveMode digital twin: a driven, damped cantilever tapping a surface.

    x''/w0^2 + x'/(w0 Q) + x = u(t) + F_ts(x) / k

x is deflection in nm (positive away from the surface), u is the drive (what the
cantilever would do in air), F_ts is the tip-sample force in nN, positive when
repulsive. Probe constants w0, Q, k come from the metadata of the real files.

The inverse, F_ts = k (x''/w0^2 + x'/(w0 Q) + x - u), removes the ringing.
"""
import json

import numpy as np

A0 = 0.3  # nm, tip-surface separation at which contact starts


def load(name, data="data"):
    """Real curves as deflection in nm, shape (curves, samples), plus probe constants."""
    d = np.load(f"{data}/{name}.npz")
    m = json.load(open(f"{data}/{name}.json"))
    scale = 5.0 / 32767 * float(m["spm_probe_calibration_deflection_sensitivity"]) * 1e9
    x = {k: d[k].astype(float).reshape(-1, d[k].shape[-1]) * scale for k in ("forward", "backward")}
    probe = dict(
        k=float(m["spm_probe_calibration_spring_constant"]),
        f0=float(m["spm_probe_calibration_resonance_frequency"]),
        q=float(m["spm_probe_calibration_q_factor"]),
        fm=float(m["wavemode_frequency"]),
        samples=int(m["samples"]),
        lines=int(d["forward"].shape[0]),  # scan lines fetched, per direction
    )
    return x, probe


def sample_params(rng, n, offset, amp, phase, law=(1.0, 2.0)):
    """Random surfaces and drives around the drive measured in the real file."""
    logu = lambda lo, hi: 10 ** rng.uniform(np.log10(lo), np.log10(hi), n)
    amp_i = amp * rng.uniform(0.93, 1.07, n)
    e_mpa, radius = logu(0.3, 5000), rng.uniform(8, 60, n)  # soft rubber to glassy polystyrene
    # damping time of the contact, capped so stiff contacts stay numerically stable
    eta = np.minimum(logu(3e-2, 3.0), 10 / (4.0 / 3.0 * e_mpa * 1e-3 * np.sqrt(radius)))
    return dict(
        amp=amp_i,
        offset=offset + rng.uniform(-4, 4, n),
        phase=phase + rng.uniform(-0.1, 0.1, n),
        h2=rng.uniform(0, 10, n),
        ph2=rng.uniform(0, 2 * np.pi, n),
        # how far the free swing would pass below the surface
        depth=amp_i * rng.uniform(0.2, 0.9, n),
        e_mpa=e_mpa,
        radius=radius,
        law=rng.uniform(*law, n),           # force rises as indentation to this power
        f_adh=rng.uniform(0.1, 3, n),       # attraction on the way in, nN
        lam=rng.uniform(0.5, 8, n),         # its range, nm
        f_ret=rng.uniform(0.5, 14, n),      # sticking on the way out, nN
        neck=rng.uniform(1, 20, n),         # how far the contact stretches, nm
        eta=eta,                            # contact dissipation
        noise=logu(0.08, 0.5),
    )


def tip_force(x, v, p, surface, stuck):
    """Power-law contact (1.5 is Hertz/DMT), short-range attraction going in, adhesive neck going out.

    v is in nm/us; stuck marks tips that have touched and not yet pulled free.
    """
    gap = x - surface - A0
    delta = np.clip(-gap, 0.0, None)
    out = np.clip(gap, 0.0, None)
    leaving = 1.0 / (1.0 + np.exp(-np.clip(v / 2.0, -30, 30)))
    stuck = (stuck | (delta > 0)) & (out < p["neck"])
    adhesion_in = p["f_adh"] * np.exp(-out / p["lam"])
    adhesion_out = p["f_ret"] * np.clip(1 - out / p["neck"], 0, 1)
    adhesion = np.where(stuck, adhesion_in + leaving * (adhesion_out - adhesion_in), adhesion_in)
    stiff = 4.0 / 3.0 * p["e_mpa"] * 1e-3 * np.sqrt(p["radius"])
    repel = stiff * delta ** p["law"] - p["eta"] * stiff * np.sqrt(delta) * v
    return np.where(delta > 0, repel, 0.0) - adhesion, stuck


def simulate(p, probe, rng, periods=8, substeps=24):
    """Steady-state deflection for every parameter set, plus the true touch sample.

    Returns x (n, samples), force (n, samples), touch (n,) fractional sample index.
    """
    ns = probe["samples"]
    n = len(p["amp"])
    w0 = 2 * np.pi * probe["f0"] * 1e-6  # rad/us
    period = 1e6 / probe["fm"]  # us
    dt = period / (ns * substeps)
    theta = 2 * np.pi * np.arange(ns * substeps) / (ns * substeps)
    u = (p["offset"][:, None] + p["amp"][:, None] * np.cos(theta[None] - p["phase"][:, None])
         + p["h2"][:, None] * np.cos(2 * theta[None] - p["ph2"][:, None])).T
    surface = p["offset"] - p["amp"] + p["depth"]
    x, v = u[0].copy(), np.zeros(n)
    stuck = np.zeros(n, bool)
    out = np.empty((ns, n))
    force = np.empty((ns, n))
    for cycle in range(periods):
        last = cycle == periods - 1
        for i in range(ns * substeps):
            f, stuck = tip_force(x, v, p, surface, stuck)
            v += dt * w0**2 * (u[i] + f / probe["k"] - x - v / (w0 * probe["q"]))
            x += dt * v
            if last and i % substeps == 0:
                out[i // substeps] = x
                force[i // substeps] = f
    out, force = out.T, force.T
    inside = out - surface[:, None] <= A0
    # first entry into contact, searching from the top of the swing downwards
    entry = inside & ~np.roll(inside, 1, axis=1)
    idx = np.where(entry.any(1), entry.argmax(1), -1)
    touch = idx.astype(float)
    for j in np.flatnonzero(idx > 0):
        i = idx[j]
        g0, g1 = out[j, i - 1] - surface[j], out[j, i] - surface[j]
        touch[j] = i - 1 + (g0 - A0) / (g0 - g1)
    noisy = out + p["noise"][:, None] * rng.standard_normal(out.shape)
    return noisy, force, touch


def inverse_force(x, probe, harmonics=40):
    """k (x''/w0^2 + x'/(w0 Q) + x) by Fourier transform, high harmonics removed.

    This is drive + tip force; subtracting the fitted drive leaves the force.
    """
    ratio = np.arange(probe["samples"] // 2 + 1) * probe["fm"] / probe["f0"]
    inv = 1 - ratio**2 + 1j * ratio / probe["q"]
    h = np.arange(len(ratio))
    taper = np.where(h < harmonics, 1.0, 0.0)
    soft = (h >= 0.7 * harmonics) & (h < harmonics)
    taper[soft] = 0.5 * (1 + np.cos(np.pi * (h[soft] - 0.7 * harmonics) / (0.3 * harmonics)))
    spec = np.fft.rfft(x, axis=-1) * inv * taper
    return probe["k"] * np.fft.irfft(spec, n=probe["samples"], axis=-1)


def remove_drive(y, free):
    """Fit offset + two harmonics on the samples marked free and subtract them."""
    theta = 2 * np.pi * np.arange(y.shape[-1]) / y.shape[-1]
    basis = np.stack([np.ones_like(theta), np.cos(theta), np.sin(theta),
                      np.cos(2 * theta), np.sin(2 * theta)], 1)
    coef = np.linalg.lstsq(basis[free], y[..., free].T, rcond=None)[0]
    return y - (basis @ coef).T, coef
