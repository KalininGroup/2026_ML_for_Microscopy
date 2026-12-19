"""Registry of named, unit-carrying observables computed from acquisitions (black-box only).

A measure maps (acquisition, optional reference acquisition, args) to a scalar in a declared physical unit,
plus the spatial frequency it probes (``k_feature``, 1/Å) so the runner can apply Nyquist / finite-FOV
controls automatically. ``repro`` is the code a standalone script runs (names: ``acq``/``ref`` = raw
temview_kit acquisitions, ``cal = acq.meta['calibration']``, ``tem``); ``inline`` lists the functions from
:mod:`mic3.instrument.observables` (and :mod:`mic3.physics`) that the script must embed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from mic3 import physics
from mic3.instrument import observables as ob
from mic3.instrument.client import Acquisition


@dataclass
class MeasureResult:
    value: float
    unit: str
    uncertainty: float | None = None
    k_feature: float | None = None
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Measure:
    name: str
    unit: str
    description: str
    fn: Callable[[Acquisition, Acquisition | None, dict], MeasureResult]
    modes: tuple[str, ...] = ()
    needs_reference: bool = False
    needs_second_exposure: bool = False
    repro: str = ""
    inline: tuple[str, ...] = ()
    required_args: tuple[str, ...] = ()


MEASURES: dict[str, Measure] = {}


def measure(name, unit, description, modes=(), needs_reference=False, needs_second_exposure=False, repro="",
            inline=(), required_args=()):
    def deco(fn):
        MEASURES[name] = Measure(name, unit, description, fn, tuple(modes), needs_reference,
                                 needs_second_exposure, repro, tuple(inline), tuple(required_args))
        return fn
    return deco


def _px(acq: Acquisition) -> float:
    p = acq.calibration.get("pixel_A")
    if p is None:
        raise ValueError(f"acquisition ({acq.mode}) has no pixel_A calibration")
    return float(p)


def _sampling(acq: Acquisition) -> dict:
    p = _px(acq)
    n = min(acq.image.shape)
    return {"pixel_A": p, "k_nyquist": ob.nyquist_k(p), "k_fov": 1.0 / (n * p)}


# ---------------------------------------------------------------------------------------------------------
# TEM imaging
# ---------------------------------------------------------------------------------------------------------
@measure("thon_zero_k", "1/Å", "k of the n-th minimum of the radial power spectrum (Thon ring zero)",
         modes=("tem",), required_args=("n", "k_min", "k_max"), inline=("power_spectrum", "radial_average",
         "radial_power_spectrum", "nyquist_k", "_detrend_log", "thon_ring_minima"),
         repro="zs = thon_ring_minima(acq.arrays['image'], cal['pixel_A'], k_min={k_min}, k_max={k_max})\n"
               "value = zs[{n} - 1]")
def _thon_zero(acq, ref, a):
    zs = ob.thon_ring_minima(acq.arrays["image"], _px(acq), a["k_min"], a["k_max"],
                             a.get("min_prominence", 1.0))
    n = int(a["n"])
    s = _sampling(acq)
    dk = s["k_fov"]
    val = float(zs[n - 1]) if len(zs) >= n else float("nan")
    return MeasureResult(val, "1/Å", uncertainty=dk / 2, k_feature=val,
                         extras={"all_minima": zs.tolist(), **s})


@measure("envelope_delta_sq_diff", "Å^2",
         "delta^2 - delta_ref^2 from ln[PS/PS_ref] = c0 - pi^2 lam^2 k^4 * c1 (temporal envelope, rms convention)",
         modes=("tem",), needs_reference=True, required_args=("k_min", "k_max", "kV"),
         inline=("power_spectrum", "radial_average", "radial_power_spectrum", "nyquist_k", "_detrend_log",
                 "envelope_log_ratio", "wavelength_A"),
         repro="lam = wavelength_A({kV})\n"
               "fit = envelope_log_ratio(acq.arrays['image'], ref.arrays['image'], cal['pixel_A'], {k_min}, {k_max},\n"
               "                         basis_fn=lambda k: (np.pi * lam) ** 2 * k ** 4)\n"
               "value = fit['c1']")
def _env_delta(acq, ref, a):
    lam = physics.wavelength_A(a["kV"])
    fit = ob.envelope_log_ratio(acq.arrays["image"], ref.arrays["image"], _px(acq), a["k_min"], a["k_max"],
                                basis_fn=lambda k: (np.pi * lam) ** 2 * k**4)
    s = _sampling(acq)
    return MeasureResult(fit["c1"], "Å^2", uncertainty=fit["c1_err"], k_feature=min(a["k_max"], s["k_nyquist"]),
                         extras={"c0": fit["c0"], "k": fit["k"].tolist(), "log_ratio": fit["log_ratio"].tolist(),
                                 **s})


@measure("envelope_alpha_sq_diff", "mrad^2",
         "alpha^2 - alpha_ref^2 from ln[PS/PS_ref] = c0 - 2(pi/lam)^2 (df lam k + Cs lam^3 k^3)^2 * c1 "
         "(spatial envelope, 1/e semi-angle convention)",
         modes=("tem",), needs_reference=True, required_args=("k_min", "k_max", "kV", "df_A", "Cs_A"),
         inline=("power_spectrum", "radial_average", "radial_power_spectrum", "nyquist_k", "_detrend_log",
                 "envelope_log_ratio", "wavelength_A"),
         repro="lam = wavelength_A({kV})\n"
               "b = lambda k: 2 * (np.pi / lam) ** 2 * ({df_A} * lam * k + {Cs_A} * lam ** 3 * k ** 3) ** 2 * 1e-6\n"
               "fit = envelope_log_ratio(acq.arrays['image'], ref.arrays['image'], cal['pixel_A'], {k_min}, {k_max},"
               " basis_fn=b)\n"
               "value = fit['c1']")
def _env_alpha(acq, ref, a):
    lam = physics.wavelength_A(a["kV"])
    df, cs = a["df_A"], a["Cs_A"]
    fit = ob.envelope_log_ratio(acq.arrays["image"], ref.arrays["image"], _px(acq), a["k_min"], a["k_max"],
                                basis_fn=lambda k: 2 * (np.pi / lam) ** 2 * (df * lam * k + cs * lam**3 * k**3) ** 2
                                * 1e-6)
    s = _sampling(acq)
    return MeasureResult(fit["c1"], "mrad^2", uncertainty=fit["c1_err"], k_feature=min(a["k_max"], s["k_nyquist"]),
                         extras={"c0": fit["c0"], "k": fit["k"].tolist(), "log_ratio": fit["log_ratio"].tolist(),
                                 **s})


@measure("info_limit_k", "1/Å", "highest k with Thon-ring modulation above a fraction of its maximum",
         modes=("tem",), required_args=("k_min",), inline=("power_spectrum", "radial_average",
         "radial_power_spectrum", "nyquist_k", "_detrend_log", "information_limit_from_ps"),
         repro="value = information_limit_from_ps(acq.arrays['image'], cal['pixel_A'], {k_min})")
def _info_limit(acq, ref, a):
    v = ob.information_limit_from_ps(acq.arrays["image"], _px(acq), a["k_min"], a.get("noise_floor_frac", 0.1))
    s = _sampling(acq)
    return MeasureResult(v, "1/Å", uncertainty=s["k_fov"], k_feature=v, extras=s)


@measure("image_lattice_d", "Å", "real-space period (Å) of the strongest power-spectrum peak in [k_min, k_max]",
         modes=("tem", "stem"), required_args=("k_min", "k_max"),
         inline=("power_spectrum", "radial_average", "radial_power_spectrum", "nyquist_k"),
         repro="k, p = radial_power_spectrum(acq.arrays['image'], cal['pixel_A'])\n"
               "m = (k >= {k_min}) & (k <= {k_max})\nvalue = 1 / k[m][np.argmax(p[m])]")
def _lattice_d(acq, ref, a):
    k, p = ob.radial_power_spectrum(acq.image, _px(acq))
    m = (k >= a["k_min"]) & (k <= a["k_max"])
    kp = float(k[m][np.argmax(p[m])])
    s = _sampling(acq)
    return MeasureResult(1 / kp, "Å", uncertainty=s["k_fov"] / 2 / kp**2, k_feature=kp, extras=s)


# ---------------------------------------------------------------------------------------------------------
# Diffraction
# ---------------------------------------------------------------------------------------------------------
def _kpp(acq):
    k = acq.calibration.get("k_per_px_invA")
    if k is None:
        raise ValueError("diffraction acquisition has no k_per_px_invA calibration")
    return float(k)


@measure("bragg_d_spacing", "Å", "d-spacing (Å) of the detected Bragg peak nearest to g_expected (1/Å)",
         modes=("diff",), required_args=("g_expected",), inline=("pattern_center", "bragg_peaks"),
         repro="pk = bragg_peaks(acq.arrays['pattern'], cal['k_per_px_invA'])\n"
               "value = min(pk, key=lambda p: abs(p['k'] - {g_expected}))['d']")
def _bragg_d(acq, ref, a):
    pk = ob.bragg_peaks(acq.arrays["pattern"], _kpp(acq))
    p = min(pk, key=lambda q: abs(q["k"] - a["g_expected"]))
    return MeasureResult(p["d"], "Å", uncertainty=_kpp(acq) / 2 * p["d"] ** 2, k_feature=p["k"],
                         extras={"k": p["k"], "n_peaks": len(pk)})


@measure("friedel_max_asymmetry", "1", "max |I(g)-I(-g)|/(I(g)+I(-g)) over Friedel pairs with k <= k_max",
         modes=("diff",), required_args=("k_max",), inline=("pattern_center", "bragg_peaks", "friedel_pairs"),
         repro="pk = [p for p in bragg_peaks(acq.arrays['pattern'], cal['k_per_px_invA']) if p['k'] <= {k_max}]\n"
               "value = max(abs(q['asymmetry']) for q in friedel_pairs(pk, 2 * cal['k_per_px_invA']))")
def _friedel(acq, ref, a):
    k = _kpp(acq)
    pk = [p for p in ob.bragg_peaks(acq.arrays["pattern"], k) if p["k"] <= a["k_max"]]
    pairs = ob.friedel_pairs(pk, 2 * k)
    v = max((abs(q["asymmetry"]) for q in pairs), default=float("nan"))
    return MeasureResult(v, "1", k_feature=a["k_max"], extras={"pairs": pairs, "k_nyquist": k * 128})


@measure("ring_intensity_ratio", "1", "I(|g|) / I_ref(|g|): annulus intensity ratio vs a reference acquisition",
         modes=("diff",), needs_reference=True, required_args=("g", "half_width"),
         inline=("pattern_center", "ring_intensity"),
         repro="value = ring_intensity(acq.arrays['pattern'], cal['k_per_px_invA'], {g}, {half_width}) / "
               "ring_intensity(ref.arrays['pattern'], ref.meta['calibration']['k_per_px_invA'], {g}, {half_width})")
def _ring_ratio(acq, ref, a):
    i1 = ob.ring_intensity(acq.arrays["pattern"], _kpp(acq), a["g"], a["half_width"])
    i0 = ob.ring_intensity(ref.arrays["pattern"], _kpp(ref), a["g"], a["half_width"])
    return MeasureResult(i1 / i0, "1", k_feature=a["g"], extras={"I": i1, "I_ref": i0})


# ---------------------------------------------------------------------------------------------------------
# STEM / probe
# ---------------------------------------------------------------------------------------------------------
@measure("probe_fwhm", "Å", "FWHM (Å) of the reported probe intensity (equivalent-circle of the half-max area)",
         modes=("stem",), inline=("fwhm_2d",),
         repro="value = fwhm_2d(acq.arrays['probe'], cal['probe_pixel_A'])")
def _probe_fwhm(acq, ref, a):
    p = float(acq.calibration["probe_pixel_A"])
    v = ob.fwhm_2d(acq.arrays["probe"], p)
    return MeasureResult(v, "Å", uncertainty=p, k_feature=1.0 / v if v > 0 else None,
                         extras={"probe_pixel_A": p, "k_nyquist": 1 / (2 * p), "k_fov": 1 / (p * acq.arrays["probe"].shape[0])})


@measure("image_mean_ratio", "1", "mean(image) / mean(ref image), e.g. HAADF signal vs specimen Z",
         modes=("stem", "tem"), needs_reference=True,
         repro="value = acq.arrays['image'].mean() / ref.arrays['image'].mean()")
def _mean_ratio(acq, ref, a):
    return MeasureResult(float(acq.image.mean() / ref.image.mean()), "1")


@measure("image_mean", "a.u.", "mean detector signal of the main image", modes=("stem", "tem"),
         repro="value = acq.arrays['image'].mean()")
def _mean(acq, ref, a):
    return MeasureResult(float(acq.image.mean()), "a.u.")


# ---------------------------------------------------------------------------------------------------------
# Counting statistics
# ---------------------------------------------------------------------------------------------------------
@measure("noise_electrons_per_pixel", "e-/px",
         "N_eff = mean^2 / var_noise from two consecutive exposures (var_noise = var(a-b)/2)",
         modes=("tem", "stem"), needs_second_exposure=True, inline=("noise_pair_stats",),
         repro="tem.step(1)\nacq2 = tem.acquire()\n"
               "value = noise_pair_stats(acq.arrays['image'], acq2.arrays['image'])['N_eff']")
def _noise_pair(acq, ref, a):
    st = ob.noise_pair_stats(acq.image, ref.image)
    return MeasureResult(st["N_eff"], "e-/px", extras=st)


@measure("noise_electrons_per_pixel_single", "e-/px",
         "N_eff = mean^2 / var_noise from one exposure (high-pass residual noise estimate)",
         modes=("tem", "stem"), inline=("noise_highpass_stats",),
         repro="value = noise_highpass_stats(acq.arrays['image'])['N_eff']")
def _noise_single(acq, ref, a):
    st = ob.noise_highpass_stats(acq.image, a.get("sigma_px", 2.0))
    return MeasureResult(st["N_eff"], "e-/px", extras=st)


# ---------------------------------------------------------------------------------------------------------
# Spectroscopy
# ---------------------------------------------------------------------------------------------------------
def _eels_axis(acq):
    c = acq.calibration
    s = acq.arrays["spectrum"]
    return ob.energy_axis(len(s), float(c["energy_start_eV"]), float(c["energy_eV_per_channel"]))


@measure("eels_t_over_lambda", "1", "log-ratio t/lambda = ln(I_total / I_ZLP) from the low-loss spectrum",
         modes=("eels",), required_args=("zlp_half_window_eV", "plasmon_eV"),
         inline=("energy_axis", "eels_lowloss_ratios"),
         repro="E = energy_axis(len(acq.arrays['spectrum']), cal['energy_start_eV'], cal['energy_eV_per_channel'])\n"
               "value = eels_lowloss_ratios(acq.arrays['spectrum'], E, {zlp_half_window_eV}, {plasmon_eV})"
               "['t_over_lambda']")
def _eels_tl(acq, ref, a):
    r = ob.eels_lowloss_ratios(acq.arrays["spectrum"], _eels_axis(acq), a["zlp_half_window_eV"], a["plasmon_eV"])
    return MeasureResult(r["t_over_lambda"], "1", extras={**r, "saturated_channels": acq.calibration.get(
        "saturated_channels"), "reported_t_over_lambda": acq.calibration.get("t_over_lambda")})


@measure("eels_plural_ratio", "1", "I_n / I_0: n-th plasmon window integral over the ZLP integral",
         modes=("eels",), required_args=("n", "zlp_half_window_eV", "plasmon_eV"),
         inline=("energy_axis", "eels_lowloss_ratios"),
         repro="E = energy_axis(len(acq.arrays['spectrum']), cal['energy_start_eV'], cal['energy_eV_per_channel'])\n"
               "value = eels_lowloss_ratios(acq.arrays['spectrum'], E, {zlp_half_window_eV}, {plasmon_eV})"
               "['P{n}_over_P0']")
def _eels_pn(acq, ref, a):
    r = ob.eels_lowloss_ratios(acq.arrays["spectrum"], _eels_axis(acq), a["zlp_half_window_eV"], a["plasmon_eV"],
                               n_max=max(3, int(a["n"])))
    return MeasureResult(r[f"P{int(a['n'])}_over_P0"], "1", extras={**r, "saturated_channels": acq.calibration.get(
        "saturated_channels"), "reported_t_over_lambda": acq.calibration.get("t_over_lambda")})


@measure("eds_peak_fwhm", "eV", "FWHM (eV) of a Gaussian fit to the EDS line near E_center_eV",
         modes=("eds",), required_args=("E_center_eV", "half_window_eV"), inline=("gaussian_peak_fit",),
         repro="E = 1000 * cal['energy_keV_per_bin'] * np.arange(len(acq.arrays['spectrum']))\n"
               "value = gaussian_peak_fit(acq.arrays['spectrum'], E, {E_center_eV}, {half_window_eV})['fwhm']")
def _eds_fwhm(acq, ref, a):
    s = acq.arrays["spectrum"]
    E = 1000 * float(acq.calibration["energy_keV_per_bin"]) * np.arange(len(s)) + 1000 * float(
        acq.calibration.get("energy_start_keV", 0.0))
    r = ob.gaussian_peak_fit(s, E, a["E_center_eV"], a["half_window_eV"])
    bin_eV = 1000 * float(acq.calibration["energy_keV_per_bin"])
    return MeasureResult(r["fwhm"], "eV", uncertainty=max(r["fwhm_err"], bin_eV / math.sqrt(12)),
                         extras={**r, "bin_eV": bin_eV})


# ---------------------------------------------------------------------------------------------------------
# Ronchigram
# ---------------------------------------------------------------------------------------------------------
@measure("ronch_flat_radius_mrad", "mrad",
         "flat-phase radius (mrad) from the Ronchigram texture profile, calibrated by the aperture disc radius",
         modes=("ronch",), required_args=("aperture_mrad",),
         inline=("radial_average", "aperture_radius_px", "ronchigram_texture_profile", "ronchigram_flat_radius_px"),
         repro="r = ronchigram_flat_radius_px(acq.arrays['pattern'])\n"
               "value = r['flat_radius_px'] / r['aperture_radius_px'] * {aperture_mrad}")
def _ronch_flat(acq, ref, a):
    r = ob.ronchigram_flat_radius_px(acq.arrays["pattern"], a.get("rise", 0.5))
    mrad_px = a["aperture_mrad"] / r["aperture_radius_px"]
    return MeasureResult(r["flat_radius_px"] * mrad_px, "mrad", uncertainty=mrad_px, extras={**r, "mrad_per_px": mrad_px})


# ---------------------------------------------------------------------------------------------------------
# Knob / report / calibration consistency
# ---------------------------------------------------------------------------------------------------------
@measure("reported_optics", "as reported", "a value from the acquisition's reported optics (e.g. focal_spread_A)",
         required_args=("key",), repro="value = acq.meta['optics']['{key}']")
def _reported(acq, ref, a):
    return MeasureResult(float(acq.reported_optics[a["key"]]), a.get("unit", "as reported"))


@measure("calibration_value", "as reported", "a value from the acquisition's calibration block",
         required_args=("key",), repro="value = cal['{key}']")
def _calib(acq, ref, a):
    return MeasureResult(float(acq.calibration[a["key"]]), a.get("unit", "as reported"))


@measure("state_value", "as reported", "a value from tem.state() after configuration (knob readback)",
         required_args=("key",), repro="value = tem.state()['{key}']")
def _state(acq, ref, a):
    return MeasureResult(float(acq.state[a["key"]]), a.get("unit", "as reported"))


def compute(name: str, acq: Acquisition, ref: Acquisition | None, args: dict) -> MeasureResult:
    m = MEASURES[name]
    missing = [r for r in m.required_args if r not in args]
    if missing:
        raise ValueError(f"measure {name} missing args {missing}")
    if (m.needs_reference or m.needs_second_exposure) and ref is None:
        raise ValueError(f"measure {name} needs a reference acquisition")
    res = m.fn(acq, ref, args)
    if m.unit != "as reported" and res.unit != m.unit:
        raise AssertionError(f"measure {name} returned unit {res.unit}, declared {m.unit}")
    return res


def catalogue() -> list[dict]:
    return [{"name": m.name, "unit": m.unit, "description": m.description, "modes": list(m.modes),
             "needs_reference": m.needs_reference, "needs_second_exposure": m.needs_second_exposure,
             "required_args": list(m.required_args)} for m in MEASURES.values()]


def _load_plugins() -> None:
    """Import mic3.audit.measures_<domain> modules so domain teams can add measures without editing this file."""
    import importlib
    import pkgutil

    import mic3.audit as pkg

    for mod in pkgutil.iter_modules(pkg.__path__):
        if mod.name.startswith("measures_"):
            importlib.import_module(f"mic3.audit.{mod.name}")


_load_plugins()
