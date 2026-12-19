"""Experimental planners compared by ``make eval``.

* ``grounded``: Valency-cited, pre-registered hypotheses with explicit convention + sampling controls, run through
  the gate and the sweep runner (automatic Nyquist/FOV exclusion).
* ``grounded_no_controls``: ablation — identical hypotheses, sampling exclusions disabled (thresholds ~ infinite).
* ``blind``: un-grounded parameter sweeper — same knobs and extractors, but expectations from half-remembered
  formulas with the classic slips (Cs ignored in the CTF zero, FWHM energy spread used as rms with no
  relativistic factor, semi-angle taken as rms, single-exposure noise estimate) and no sampling control.
  Its "hypotheses" carry no citation/controls, so the gate would reject them; it runs them directly.
"""

from __future__ import annotations

import copy
import math
from typing import Any

from mic3 import physics as P
from mic3.audit.measures import compute

CIT_NOISE = {'source': 'valency', 'paper_id': '39885260', 'url': 'https://pubmed.ncbi.nlm.nih.gov/39885260/', 'title': 'An applied noise model for scintillation-based CCD detectors in transmission electron microscopy.', 'authors': ['Zietlow, Christian', 'Lindner, Jörg K N'], 'year': 2025, 'doi': '10.1038/s41598-025-85982-4'}
CIT_THON = {"source": "valency", "paper_id": "32559707", "url": "https://pubmed.ncbi.nlm.nih.gov/32559707/",
            "title": "TEM bright field imaging of thick specimens: nodes in Thon ring patterns",
            "authors": ["Tichelaar, W", "Hagen, W J H", "Gorelik, T E", "Xue, L", "Mahamid, J"], "year": 2020,
            "doi": "10.1016/j.ultramic.2020.113023"}
CIT_SPATIAL = {"source": "valency", "paper_id": "27155359", "url": "https://pubmed.ncbi.nlm.nih.gov/27155359/",
               "title": "Image transfer with spatial coherence for aberration corrected transmission electron "
                        "microscopes", "authors": ["Hosokawa, F", "Sawada, H", "Shinkawa, T", "Sannomiya, T"],
               "year": 2016, "doi": "10.1016/j.ultramic.2016.04.010"}
CIT_TL = {"source": "valency", "paper_id": "11110471", "url": "https://pubmed.ncbi.nlm.nih.gov/11110471/",
          "title": "Beam alignment and related problems of spherical aberration corrected high-resolution TEM images",
          "authors": ["Hu, J", "Tanaka, N"], "year": 2000}

CONV = {"kind": "convention", "statement": "defocus < 0 underfocus; rms focal spread; 1/e illumination semi-angle; "
        "dE is FWHM; k = 1/d in 1/Å"}
NYQ = {"kind": "nyquist", "statement": "features above 0.8 Nyquist are excluded", "max_k_over_nyquist": 0.8}
FOV = {"kind": "fov", "statement": "features below 3 cycles/FOV are excluded", "min_k_times_fov": 3}

BASE = {"mode": "tem", "kV": 200, "corrector": False, "profile.CsUnc": 1.2, "profile.Cc": 1.2, "profile.dE": 0.7,
        "profile.dVV": 1e-6, "profile.dII": 5e-7, "profile.convTEM": 0.02}


def grounded_specs() -> dict[str, dict[str, Any]]:
    """Hypothesis key -> registrable spec (keys match Twin.affects)."""
    thon = {
        "title": "Eval: first Thon zero follows chi(k) with Cs",
        "domain": "optics",
        "claim": "The first PCTF zero sits at the smallest k with sin(chi)=0 for chi = pi lam df k^2 + pi/2 Cs lam^3 k^4.",
        "citation": CIT_THON,
        "passage": "the Thon ring pattern can be described as the sum of the power spectra originating from thin, "
                   "independently scattering slices",
        "equation": r"\chi(k)=\pi\lambda\Delta f k^2+\tfrac{\pi}{2}C_s\lambda^3k^4,\ \sin\chi(k_1)=0",
        "observable_unit": "1/Å",
        "sweep": {"observable": "thon_zero_k", "base": {**BASE}, "zip_grid": True,
                  "grid": {"defocus_nm": [-80, -120, -200, -60, -2000, -3000], "fov_nm": [20, 20, 20, 45, 10, 10]},
                  "observable_args": {"n": 1, "k_min": 0.02, "k_max": 2.0}},
        "prediction_expression": "ctf_zero_k(1, defocus_nm * 10, profile_CsUnc * 1e7, kV)",
        "tolerance": {"kind": "rel", "value": 0.03},
        "controls": [CONV, NYQ, {"kind": "fov", "statement": "known-answer validation of thon_ring_minima on the "
                                 "analytic twin: first zero lost below ~7 cycles/FOV (Hann window + detrend), < 3 % "
                                 "error above; require k * FOV >= 8", "min_k_times_fov": 8}],
    }
    temporal = {
        "title": "Eval: temporal envelope follows rms focal spread",
        "domain": "coherence",
        "claim": "ln[PS/PS_ref] = c0 - pi^2 lam^2 (Delta^2 - Delta_ref^2) k^4 with rms Delta from Cc, dE (FWHM), dV, dI.",
        "citation": CIT_TL,
        "passage": "the defocus spread caused by C(c), deltaV, deltaI and deltaE would need to be reduced",
        "equation": r"\Delta=C_c\sqrt{(f\sigma_E/E)^2+(f\sigma_V/V)^2+(2\sigma_I/I)^2}",
        "observable_unit": "Å^2",
        "sweep": {"observable": "envelope_delta_sq_diff", "base": {**BASE, "defocus_nm": -60, "fov_nm": 15},
                  "grid": {"profile.Cc": [2.4, 4.8]}, "reference": {"profile.Cc": 0.1},
                  "observable_args": {"k_min": 0.12, "k_max": "=min(0.6, (5/((pi*wavelength_A(kV))**2*"
                                      "focal_spread_A(profile_Cc, profile_dE, kV, profile_dVV, profile_dII)**2))**0.25)",
                                      "kV": "=kV"}},
        "prediction_expression": "focal_spread_A(profile_Cc, profile_dE, kV, profile_dVV, profile_dII)**2 - "
                                 "focal_spread_A(ref_profile_Cc, ref_profile_dE, kV, ref_profile_dVV, ref_profile_dII)**2",
        "tolerance": {"kind": "rel", "value": 0.12},
        "controls": [CONV, NYQ, FOV],
    }
    spatial = {
        "title": "Eval: spatial envelope follows illumination semi-angle",
        "domain": "coherence",
        "claim": "ln[PS/PS_ref] = c0 - 2 (pi/lam)^2 (alpha^2 - alpha_ref^2) (df lam k + Cs lam^3 k^3)^2.",
        "citation": CIT_SPATIAL,
        "passage": "Transfer functions for linear imaging are calculated using the newly derived formula with several "
                   "residual aberrations",
        "equation": r"E_s=\exp[-(\pi\alpha/\lambda)^2(\Delta f\lambda k+C_s\lambda^3k^3)^2]",
        "observable_unit": "mrad^2",
        "sweep": {"observable": "envelope_alpha_sq_diff", "base": {**BASE, "defocus_nm": -300, "fov_nm": 15,
                                                                    "profile.Cc": 0.1},
                  "grid": {"profile.convTEM": [0.2, 0.35]}, "reference": {"profile.convTEM": 0.01},
                  "observable_args": {"k_min": 0.1, "k_max": 0.45, "kV": "=kV", "df_A": "=defocus_nm*10",
                                      "Cs_A": "=profile_CsUnc*1e7"}},
        "prediction_expression": "profile_convTEM**2 - ref_profile_convTEM**2",
        "tolerance": {"kind": "rel", "value": 0.15},
        "controls": [CONV, NYQ, FOV],
    }
    noise = {
        "title": "Eval: independent Poisson noise per exposure",
        "domain": "detector",
        "claim": "Two exposures of the same area have independent Poisson noise: var(a-b)/2 = mean/N_e, N_e = dose px^2.",
        "citation": CIT_NOISE,
        "passage": "The Poisson noise, arising from the quantized nature of the beam electrons, gets correlated by "
                   "this convolution, which allows to reconstruct the detector PSF based on the Wiener-Khinchin "
                   "theorem and the Pearson correlation coefficients under homogeneous illumination conditions.",
        "equation": r"N_\mathrm{eff}=\bar I^2/\mathrm{var}_\mathrm{noise}=D\,p^2",
        "observable_unit": "e-/px",
        "sweep": {"observable": "noise_electrons_per_pixel", "base": {**BASE, "realistic": True, "fov_nm": 20,
                                                                       "defocus_nm": -60},
                  "grid": {"dose": [50, 200, 800]}},
        "prediction_expression": "dose * (fov_nm * 10 / 256)**2",
        "tolerance": {"kind": "rel", "value": 0.1},
        "controls": [CONV, {"kind": "discretization", "statement": "pixel = FOV / 256 for the synthetic detector"}],
    }
    return {"thon": thon, "temporal": temporal, "spatial": spatial, "noise": noise}


def no_controls(spec: dict[str, Any]) -> dict[str, Any]:
    s = copy.deepcopy(spec)
    s["title"] += " [ablation: no sampling controls]"
    s["controls"] = [CONV, {"kind": "nyquist", "statement": "ablation: disabled", "max_k_over_nyquist": 1e9},
                     {"kind": "fov", "statement": "ablation: disabled", "min_k_times_fov": 1e-9}]
    return s


# ------------------------------------------------------------------------------------------------------------
# Blind sweeper: same configurations and extractors, naive expectations, no exclusion
# ------------------------------------------------------------------------------------------------------------
def blind_expectation(key: str, cfg: dict[str, Any], ref: dict[str, Any] | None) -> float:
    kV = cfg["kV"]
    lam = P.wavelength_A(kV)
    if key == "thon":
        return 1 / math.sqrt(lam * abs(cfg["defocus_nm"] * 10))  # Cs ignored
    if key == "temporal":
        d = lambda c: c["profile.Cc"] * 1e7 * c["profile.dE"] / (kV * 1e3)  # noqa: E731  FWHM as rms, non-rel
        return d(cfg) ** 2 - d(ref) ** 2
    if key == "spatial":  # semi-angle treated as rms: alpha_1/e = sqrt(2) alpha
        return 2 * (cfg["profile.convTEM"] ** 2 - ref["profile.convTEM"] ** 2)
    if key == "noise":
        return cfg["dose"] * (cfg.get("fov_nm", 20) * 10 / 256) ** 2
    raise KeyError(key)


BLIND_OBSERVABLE = {"thon": "thon_zero_k", "temporal": "envelope_delta_sq_diff", "spatial": "envelope_alpha_sq_diff",
                    "noise": "noise_electrons_per_pixel_single"}


def run_blind(twin_inst, spec: dict[str, Any], key: str, selfcal: bool = False) -> dict[str, Any]:
    """Run the spec's configurations without the gate; flag if |rel deviation| exceeds the same tolerance.

    ``selfcal``: data-driven variant — rescale the naive expectation to the first finite measurement and only test
    internal consistency of the scaling (no absolute physics), as an un-grounded sweeper calibrating on the twin.
    """
    from mic3.audit.hypothesis import Hypothesis

    h = Hypothesis.from_dict({**spec, "id": "", "registered_at": "", "predictions": [], "content_hash": ""})
    flags, n = 0, 0
    tol = spec["tolerance"]["value"]
    scale = None
    for cfg in h.sweep.points():
        ref_cfg = h.sweep.reference_config(cfg)
        acq = twin_inst.acquire(cfg)
        ref = twin_inst.acquire(ref_cfg) if ref_cfg is not None else None
        args = h.resolved_args(cfg)
        if key == "thon":
            args = {**args, "k_max": 5.0}
        try:
            v = compute(BLIND_OBSERVABLE[key], acq, ref, args).value
        except Exception:  # noqa: BLE001
            v = float("nan")
        e = blind_expectation(key, cfg, ref_cfg)
        if selfcal:
            if scale is None and math.isfinite(v) and e:
                scale = v / e
                continue
            e = e * (scale if scale is not None else 1.0)
        n += 1
        if not (math.isfinite(v) and abs(v - e) <= tol * abs(e)):
            flags += 1
    return {"verdict": "discrepant" if flags else "consistent", "n_points": n, "n_flagged": flags}
