# -*- coding: utf-8 -*-
"""Tau-normalized exceedance fusion for Challenge 3.10 v7.

Each detector module k emits a per-line score p_k(y) in [0, 1].  Module k is
calibrated on the pooled 40 clean scans (30 train + 10 val) with the official
rule, giving a clean-tail threshold tau_k.  The module is put on a common
"multiple of its own clean threshold" scale

        E(y) = max_k  p_k(y) / tau_k

and the equivalent reference-scale evidence (tau_ref = tau_v6, weights
w_k = tau_ref / tau_k, with w_v6 = 1.0 exactly so the v6 branch keeps its own
probability scale):

        E_ref(y) = tau_ref * E(y) = max_k  w_k * p_k(y)

Measured default weights: w_fast = tau_v6 / tau_fast = 2.1409954637683777.

Monotone maps from E_ref to the reported probability p in [0, 1]:
  * "linear" (default; matches the measured default fusion):
          p = clip(E_ref, 0, 1),          tau = tau_fused
  * "exp":  p = 1 - exp(-E_ref / tau_ref), tau = 1 - exp(-tau_E)
For either map the trigger set {y : p(y) >= tau} is identical to
{y : E(y) >= tau_E} (verified 0 mismatches over 200 train/val scans for the
default modules; see lab/eval_fusion.py).  tau_fused values are calibrated on
the *actual* clean peaks of the chosen representation, because the official
nextafter rule sits 1 ULP above the 3rd-highest clean peak.

Extending with a new module (e.g. synthseq): append its tau to
``fusion_calib.json["modules"]``, then call fit_calibration_from_peaks() with
the pooled clean peaks of all modules (including the new one) and save the
resulting calibration.  No code change is needed.

All arrays are handled in float64.  Deterministic; no data dependencies beyond
the module outputs passed in.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CALIB_PATH = Path(__file__).with_name("fusion_calib.json")
TARGET_FAR = 0.05
MAPS = ("linear", "exp")

# Measured defaults (pooled-40 clean calibration, 2026-12-18; see fusion_calib.json)
DEFAULT_CALIB = {
    "modules": {
        "v6": {"tau": 0.9752239584922792},
        "faststep": {"tau": 0.45550024509429937},
    },
    "tau_ref_name": "v6",
    "tau_ref": 0.9752239584922792,
    "tau_E": 1.0154256233657182,
    "tau_fused": 0.9902673959732057,
    "map": "linear",
    "target_far": TARGET_FAR,
}


def calibrate_threshold(peaks, target_far=TARGET_FAR):
    """Official rule (evaluation/metrics.py:calibrate_threshold)."""
    peaks = np.sort(np.asarray(peaks, dtype=np.float64))[::-1]
    if peaks.size == 0:
        raise ValueError("calibration needs at least one clean scan")
    allowed = int(np.floor(target_far * peaks.size + 1e-12))
    return float(np.nextafter(peaks[allowed], np.inf))


def load_calib(path=None):
    p = Path(path) if path is not None else CALIB_PATH
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return json.loads(json.dumps(DEFAULT_CALIB))


def save_calib(calib, path=None):
    p = Path(path) if path is not None else CALIB_PATH
    p.write_text(json.dumps(calib, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def module_weights(calib, names):
    """w_k = tau_ref / tau_k, with w_{tau_ref_name} = 1.0 exactly."""
    tau_ref = float(calib["tau_ref"])
    ref_name = calib.get("tau_ref_name", "v6")
    w = {}
    for name in names:
        if name in calib.get("modules", {}):
            tk = float(calib["modules"][name]["tau"])
        else:
            raise KeyError(f"module {name!r} has no calibrated tau in fusion_calib")
        if tk <= 0:
            raise ValueError(f"module {name!r}: tau must be > 0")
        w[name] = 1.0 if name == ref_name else tau_ref / tk
    return w


def _split_modules(modules, calib):
    """Accept name -> p or name -> (p, tau); returns (dict name->p, dict name->w)."""
    w = module_weights(calib, list(modules))
    tau_ref = float(calib["tau_ref"])
    ps = {}
    for name, item in modules.items():
        if isinstance(item, tuple) and len(item) == 2:
            p, tau = item
            tau = float(tau)
            if tau <= 0:
                raise ValueError(f"module {name!r}: tau must be > 0")
            w[name] = 1.0 if name == calib.get("tau_ref_name", "v6") and tau == float(
                calib["modules"].get(name, {}).get("tau", tau)) else tau_ref / tau
            ps[name] = np.asarray(p, dtype=np.float64)
        else:
            ps[name] = np.asarray(item, dtype=np.float64)
    return ps, w


def exceedance(modules, calib=None):
    """E(y) = max_k p_k(y) / tau_k (multiples of each module's clean threshold)."""
    if calib is None:
        calib = DEFAULT_CALIB
    ps, w = _split_modules(modules, calib)
    if not ps:
        raise ValueError("no modules supplied")
    tau_ref = float(calib["tau_ref"])
    E = None
    for name, p in ps.items():
        e = p * (w[name] / tau_ref)  # == p / tau_k
        E = e if E is None else np.maximum(E, e)
    return E


def evidence(modules, calib=None):
    """Reference-scale evidence E_ref(y) = max_k w_k * p_k(y) (tau_ref * E)."""
    if calib is None:
        calib = DEFAULT_CALIB
    ps, w = _split_modules(modules, calib)
    if not ps:
        raise ValueError("no modules supplied")
    E = None
    for name, p in ps.items():
        e = p if w[name] == 1.0 else p * w[name]
        E = e if E is None else np.maximum(E, e)
    return E


def map_evidence(Ev, calib=None, mapping=None):
    """Monotone map reference-scale evidence -> p in [0, 1]; returns (p, tau)."""
    if calib is None:
        calib = DEFAULT_CALIB
    Ev = np.asarray(Ev, dtype=np.float64)
    mapping = mapping or calib.get("map", "linear")
    if mapping == "linear":
        p = np.clip(Ev, 0.0, 1.0)
        tau = float(calib["tau_fused"])
    elif mapping == "exp":
        tau_ref = float(calib["tau_ref"])
        p = 1.0 - np.exp(-Ev / tau_ref)
        tau = float(calib["tau_fused"])
    else:
        raise ValueError(f"unknown mapping {mapping!r}; choose from {MAPS}")
    return p, tau


def fuse(modules, calib=None, mapping=None, return_evidence=False):
    """Fuse module scores into p_fused (float64, same shape as inputs).

    modules : dict name -> p array, or name -> (p array, tau scalar).
    Returns p_fused, or (p_fused, E_ref) when return_evidence=True.
    """
    if calib is None:
        calib = DEFAULT_CALIB
    Ev = evidence(modules, calib)
    p, _ = map_evidence(Ev, calib, mapping)
    return (p, Ev) if return_evidence else p


def fit_calibration_from_peaks(clean_peaks, target_far=TARGET_FAR, mapping="linear",
                               tau_ref_name="v6"):
    """Build a calibration dict from {module: [clean peak p per clean scan]}.

    clean_peaks must cover the pooled clean scans in a consistent order
    (30 train + 10 val).  Every module gets tau_k = official_rule(peaks_k); then
    E peaks = max_k pk/tau_k -> tau_E, and reference-scale peaks
    E_ref = tau_ref * E -> tau_fused (calibrated directly on E_ref peaks so
    that the printed tau matches calibrate_threshold on the actual fused score).
    """
    names = list(clean_peaks)
    if not names:
        raise ValueError("no modules")
    n = len(clean_peaks[names[0]])
    P = {k: np.asarray(clean_peaks[k], dtype=np.float64) for k in names}
    if any(len(v) != n for v in P.values()):
        raise ValueError("all modules must have the same number of clean peaks")
    if tau_ref_name not in names:
        tau_ref_name = names[0]
    mods = {k: {"tau": calibrate_threshold(pk, target_far)} for k, pk in P.items()}
    tau_ref = mods[tau_ref_name]["tau"]
    w = {k: (1.0 if k == tau_ref_name else tau_ref / mods[k]["tau"]) for k in names}
    peaks_E = np.zeros(n, dtype=np.float64)
    peaks_ref = np.zeros(n, dtype=np.float64)
    for k in names:
        peaks_E = np.maximum(peaks_E, P[k] / mods[k]["tau"])
        peaks_ref = np.maximum(peaks_ref, P[k] if w[k] == 1.0 else P[k] * w[k])
    tau_E = calibrate_threshold(peaks_E, target_far)
    if mapping == "linear":
        tau_fused = calibrate_threshold(peaks_ref, target_far)
    elif mapping == "exp":
        mapped = 1.0 - np.exp(-peaks_ref / tau_ref)
        tau_fused = calibrate_threshold(mapped, target_far)
    else:
        raise ValueError(mapping)
    return {"modules": mods, "tau_ref_name": tau_ref_name, "tau_ref": tau_ref,
            "weights": w, "tau_E": tau_E, "tau_fused": tau_fused,
            "map": mapping, "target_far": target_far}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import eval_utils as eu

    out = Path(__file__).resolve().parent / "out"
    P = {}
    for mod in ("v6", "faststep"):
        for sp in ("train", "val"):
            z = np.load(out / f"{mod}_{sp}.npz")
            ids = [str(s) for s in z["scan_ids"]]
            P[(mod, sp)] = eu.by_id(sp, ids, np.asarray(z["p"], dtype=np.float64), None)[0]
    clean_peaks = {mod: [] for mod in ("v6", "faststep")}
    for sp in ("train", "val"):
        for e in eu.manifest(sp):
            if int(e["degradation_class"]) == 0:
                for mod in clean_peaks:
                    clean_peaks[mod].append(float(P[(mod, sp)][e["scan_id"]].max()))
    cal = fit_calibration_from_peaks(clean_peaks)
    print(json.dumps(cal, indent=1))
    cal2 = load_calib()
    for sp in ("train", "val"):
        pf = {sid: fuse({"v6": P[("v6", sp)][sid], "faststep": P[("faststep", sp)][sid]},
                        cal2) for sid in P[("v6", sp)]}
        res = eu.score_split(sp, pf, tau=cal2["tau_fused"])
        print(sp, eu.summary_line("fused", res))
