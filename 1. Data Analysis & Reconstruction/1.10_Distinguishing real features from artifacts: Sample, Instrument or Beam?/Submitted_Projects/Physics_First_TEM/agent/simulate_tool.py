"""P4b: a tool that lets the agent test a hypothesis on the digital twin.

simulate_hypothesis(case, hypothesis, onset, magnitude) simulates the series under the hypothesis with TEM-view,
using the case's own metadata (specimen, kV, pixel size, dose rate, counts per pixel) and its logged stage moves,
runs the *same* feature extraction on the simulated series, and returns real-vs-simulated per-step statistics
with a mismatch score. It never searches seeds or tries to reproduce a series bit-exactly: each call uses fresh
random seeds (Poisson noise, start position) and reports the spread over n_sims realisations.

Imaging conditions are matched to the series only through the frame contrast: thickness (crystals, bio, mof) is
chosen on a 4-point grid so that the simulated frame-0 contrast is closest to the real one (shot noise removed).
Detector defects are not part of TEM-view (the organizers added them after simulation), so that hypothesis is
refused with an explanation.
"""
from __future__ import annotations

import os
import sys
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "sim"))
from sib.features import extract  # noqa: E402
from sib.io import load_cases  # noqa: E402

HYPOTHESES = ("sample", "focus_step", "astig_step", "unlogged_drift", "beam_damage", "detector_defect")
_local = threading.local()
_THICK_GRID = {"bio": (30, 60, 110, 200), "au": (15, 35, 70, 150), "si": (15, 35, 70, 150),
               "sto": (20, 45, 90, 200), "mof": (20, 45, 90, 200)}


def _tem():
    if getattr(_local, "tem", None) is None:
        sys.path.insert(0, str(ROOT / "external" / "TEM-view-hackathon-2026" / "kit"))
        os.environ["TEMVIEW_ROOT"] = str(ROOT / "external" / "TEM-view")
        import temview_kit as tk
        _local.tem = tk.connect()
    return _local.tem


@lru_cache(maxsize=None)
def _case(case: str):
    c = {c.case: c for c in load_cases()}[case]
    f, s = c.load()
    return c, f, s


@lru_cache(maxsize=None)
def _real(case: str) -> dict:
    c, f, s = _case(case)
    _, aux = extract(f, s, c.meta, return_aux=True)
    return aux


def _contrast(img: np.ndarray, poisson: bool) -> float:
    m = img.mean()
    v = img.var() - (m if poisson else 0.0)
    return float(np.sqrt(max(v, 0.0)) / m)


@lru_cache(maxsize=None)
def _thickness(case: str) -> float | None:
    import generate as G
    c, f, _ = _case(case)
    if c.specimen not in _THICK_GRID:
        return None
    target = _contrast(f[0], True)
    tem = _tem()
    best = None
    for th in _THICK_GRID[c.specimen]:
        tem.set(mode="tem", specimen=c.specimen, kV=int(c.kV), fov_nm=112 * c.pixel_A / 10,
                defocus_nm=G.SPECIMENS[c.specimen][2], dose=0.0, beam=True)
        tem.set(thickness_nm=th)
        tem.aberrations(A1=(0, 0))
        tem.fresh_specimen()
        img = G.bin2(tem.acquire(1).image.astype(np.float64))
        d = abs(np.log(_contrast(img, False) / max(target, 1e-6)))
        if best is None or d < best[0]:
            best = (d, th)
    return float(best[1])


def _params(case: str, hypothesis: str, onset: int, magnitude: float | None, rng) -> dict:
    import generate as G
    c, _, s = _case(case)
    sp = c.specimen
    p = dict(specimen=sp, kV=int(c.kV), pixel_A=c.pixel_A, label="sample", frame_interval_s=2.0,
             dose_rate=c.dose_rate, counts_per_px=c.counts_per_px, defocus_nm=G.SPECIMENS[sp][2],
             start_nm=[float(rng.uniform(-2, 2)), float(rng.uniform(-2, 2))],
             true_nm=np.asarray(s, float).tolist(), thickness_nm=_thickness(case), subtype=None, onset=onset)
    if hypothesis == "beam_damage":
        p["label"] = "beam"
        p["dose_rate"] = c.dose_rate * (magnitude or 1.0)
    elif hypothesis in ("focus_step", "astig_step", "unlogged_drift"):
        p["label"] = "instrument"
        if hypothesis == "focus_step":
            p["subtype"] = "focus"
            p["focus_step_nm"] = float(magnitude if magnitude is not None else (500.0 if sp == "bio" else 10.0))
        elif hypothesis == "astig_step":
            p["subtype"] = "astig"
            p["astig_nm"] = float(abs(magnitude) if magnitude is not None else (300.0 if sp == "bio" else 8.0))
            p["astig_deg"] = float(rng.uniform(0, 180))
        else:
            p["subtype"] = "drift"
            mag = float(abs(magnitude) if magnitude is not None else 3.0)
            ang = rng.uniform(0, 2 * np.pi)
            v = mag * np.array([np.cos(ang), np.sin(ang)]) * c.pixel_A / 10
            true = np.array(p["true_nm"])
            true[onset:] += v
            p["true_nm"] = true.tolist()
            p["drift_px"] = mag
    return p


def _summ(aux: dict) -> dict:
    r = lambda xs: [round(float(x), 3) for x in xs]  # noqa: E731
    return {"chi2_per_step": r(aux["chi_cons"]), "spectrum_change_per_step": r(aux["spec_chg"]),
            "anisotropy_change_per_step": r(aux["spec_aniso_chg"]), "residual_shift_vs_frame0_px": r(aux["res0_px"]),
            "onset_guess": aux.get("onset_guess")}


def _mismatch(real: dict, sim: dict) -> float:
    """Mean |log ratio| over the per-step chi2, spectrum change and anisotropy change, plus residual-shift gap."""
    terms = []
    for k in ("chi_cons", "spec_chg", "spec_aniso_chg"):
        a, b = np.asarray(real[k], float), np.asarray(sim[k], float)
        terms.append(np.mean(np.abs(np.log(np.maximum(a, 1e-3) / np.maximum(b, 1e-3)))))
    terms.append(np.mean(np.abs(np.asarray(real["res0_px"]) - np.asarray(sim["res0_px"]))) / 2.0)
    return float(np.mean(terms))


def simulate_hypothesis(case: str, hypothesis: str, onset: int = 2, magnitude: float | None = None,
                        n_sims: int = 2) -> dict:
    import generate as G
    if hypothesis not in HYPOTHESES:
        return {"error": f"hypothesis must be one of {HYPOTHESES}"}
    if hypothesis == "detector_defect":
        return {"refused": "TEM-view does not model detector defects (the organizers added them after simulation). "
                           "Use frame_of_reference_test instead."}
    onset = int(min(max(onset, 1), 4))
    n_sims = int(min(max(n_sims, 1), 3))
    c, _, _ = _case(case)
    real = _real(case)
    tem = _tem()
    sims, scores = [], []
    for i in range(n_sims):
        rng = np.random.default_rng()  # fresh entropy: no seed search, no bit-exact reproduction
        p = _params(case, hypothesis, onset, magnitude, rng)
        clean, _ = G.simulate(tem, p, rng)
        frames = G.to_counts(clean, p, rng).astype(np.float64)
        e = rng.normal(0, 0.02, (5, 2))
        logged = np.asarray(_case(case)[2], float) + e - e[0]
        _, aux = extract(frames, logged, c.meta, return_aux=True)
        sims.append(_summ(aux))
        scores.append(_mismatch(real, aux))
    return {"hypothesis": hypothesis, "onset": onset, "magnitude": magnitude,
            "thickness_nm_matched_to_contrast": _thickness(case),
            "real": _summ(real), "simulated": sims,
            "mismatch_per_sim (mean |log ratio| of per-step stats; lower = better match)": [round(s, 3) for s in scores],
            "note": "Compare shapes (which step changes, how much), not exact values; crystals keep an aliasing floor."}


SIM_SPEC = {
    "name": "simulate_hypothesis",
    "description": ("Digital-twin experiment: simulate this series in TEM-view under a hypothesis, with the case's metadata "
                    "and logged stage moves, run the same measurements on the simulation, and compare per-step statistics "
                    "with the real series (mismatch score, lower is better). Hypotheses: sample, focus_step (magnitude = "
                    "defocus change in nm, sign matters), astig_step (magnitude = two-fold astigmatism in nm), "
                    "unlogged_drift (magnitude = jump in px), beam_damage (magnitude = dose multiplier, default 1 = the "
                    "case's dose), detector_defect (not simulable). onset = first frame (1-4) showing the change. "
                    "Each call costs ~5-15 s; budget: at most 4 calls per case."),
    "input_schema": {"type": "object", "properties": {
        "case": {"type": "string"},
        "hypothesis": {"type": "string", "enum": list(HYPOTHESES)},
        "onset": {"type": "integer"},
        "magnitude": {"type": "number"},
        "n_sims": {"type": "integer"}},
        "required": ["case", "hypothesis"]},
}

if __name__ == "__main__":
    import json
    import time
    t = time.time()
    print(json.dumps(simulate_hypothesis("case-003", "sample"), indent=1))
    print(json.dumps(simulate_hypothesis("case-003", "focus_step", onset=3, magnitude=10)["mismatch_per_sim (mean |log ratio| of per-step stats; lower = better match)"]))
    print(round(time.time() - t, 1), "s")
