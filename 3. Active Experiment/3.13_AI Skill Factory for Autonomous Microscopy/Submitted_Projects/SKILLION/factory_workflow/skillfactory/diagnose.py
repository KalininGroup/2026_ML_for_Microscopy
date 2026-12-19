"""Block `diagnose`: factory-only, automatic search for the CAUSE of a seed-to-seed error, from the twin ground truth.

What unlocked tem_autofocus by hand (16 Dec): correlate the per-seed signed error with (a) every hidden twin variable
at the start of the seed (twin.metrics: coma, astigmatism, ...) and (b) every number the skill returned, and with
their squares (quadratic physical laws, e.g. defocus = 2*Cs*t^2 for a beam tilt t off the coma-free axis).
For the autofocus the error tracked the hidden coma (r = -0.9) and then the distance between the final sweep centre and
the true focus (r = 0.85); each pointed at a fix the skill could make with its own measurements.

The skill never sees this (no ground truth in a delivered skill): the text tells Claude which physical quantity drives
the error, so it can measure or correct that quantity itself. Read only, never a reason to fail an evaluation.
"""
from __future__ import annotations

import math

import numpy as np

from . import bus

# signed error per task (the sign matters: a bias is a fix, a spread is noise)
SIGNED = {
    "tem_autofocus": lambda r: r["check"]["defocus_nm"],
    "eucentric_height": lambda r: r["check"]["end_um"],
    "center_c2_aperture": lambda r: r["check"]["end"],
    "find_particles": lambda r: 1.0 - r["check"]["f1"],
    "raster_count": lambda r: r["check"]["relative_error"],
}
SKIP_TRUTH = {"defocus_nm", "eucentricZ_um"}          # the error itself or the task's target: trivially correlated


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _flatten(d, prefix="", depth=0, out=None):
    out = {} if out is None else out
    if depth > 3:
        return out
    if isinstance(d, dict):
        for k, v in d.items():
            if k in ("frames", "log", "journal", "trace"):
                continue
            _flatten(v, "%s%s." % (prefix, k), depth + 1, out)
    elif isinstance(d, (list, tuple)) and 0 < len(d) <= 3:
        for i, v in enumerate(d):
            _flatten(v, "%s%d." % (prefix, i), depth + 1, out)
    elif _num(d):
        out[prefix.rstrip(".")] = float(d)
    return out


def _derived(task, r, res):
    """Task hooks: quantities relative to the truth that a raw value cannot show."""
    out = {}
    if task == "tem_autofocus" and _num(res.get("defocus_m")):
        focus = float(res["defocus_m"]) - float(r["check"]["defocus_nm"]) * 1e-9   # true-focus lens value
        for k, v in _flatten(res).items():
            if any(seg.endswith("_m") for seg in k.split(".")) and k != "defocus_m" and abs(v) < 1e-4:  # lens (m)
                out["(%s - true focus)_nm" % k] = (v - focus) * 1e9
    return out


def features(ev: dict, task: str):
    """(errors, {feature: values}) over the seeds that have a signed error."""
    rows = []
    for r in ev.get("runs", []):
        try:
            e = float(SIGNED[task](r))
        except (KeyError, TypeError, ValueError):
            continue
        res = r.get("result") if isinstance(r.get("result"), dict) else {}
        f = {"truth:" + k: float(v) for k, v in (r.get("truth_before") or {}).items() if _num(v) and k not in SKIP_TRUTH}
        f.update({"skill:" + k: v for k, v in _flatten(res).items()})
        f.update({"derived:" + k: v for k, v in _derived(task, r, res).items()})
        rows.append((e, f))
    keys = set.intersection(*(set(f) for _, f in rows)) if rows else set()
    errs = np.array([e for e, _ in rows])
    return errs, {k: np.array([f[k] for _, f in rows]) for k in sorted(keys)}


def correlate(ev: dict, task: str, top: int = 6) -> dict:
    errs, feats = features(ev, task)
    n = len(errs)
    out = {"n": n, "mean_error": None, "std_error": None, "links": []}
    if n < 5:
        return out
    out["mean_error"], out["std_error"] = float(errs.mean()), float(errs.std())
    rmin = 0.6 if n >= 8 else 0.75
    groups = {}                                             # identical columns (aliases): one feature, all names
    for k, x in feats.items():
        groups.setdefault(tuple(np.round(x, 9)), []).append(k)
    feats = {" = ".join(ks): feats[ks[0]] for ks in groups.values()}
    out["n_features"] = 2 * len(feats)
    links = []
    for k, x in feats.items():
        if np.std(errs - x) < 0.05 * np.std(errs) or np.std(errs + x) < 0.05 * np.std(errs):
            continue                                        # the output itself (error = x + const): tautology
        for form, xv in (("x", x), ("x^2", x * x)):
            if np.std(xv) < 1e-12 * (1 + abs(np.mean(xv))) or np.std(errs) == 0:
                continue
            rv = float(np.corrcoef(xv, errs)[0, 1])
            if math.isfinite(rv) and abs(rv) >= rmin:
                b, a = np.polyfit(xv, errs, 1)
                resid = float(np.std(errs - (a + b * xv)))
                links.append({"feature": k, "form": form, "r": round(rv, 3), "slope": float(b), "intercept": float(a),
                              "std_after_nm": round(resid, 3)})
    links.sort(key=lambda d: -abs(d["r"]))
    seen, kept = set(), []
    for d in links:                                         # one line per feature (best form)
        if d["feature"] not in seen:
            seen.add(d["feature"])
            kept.append(d)
    out["links"] = kept[:top]
    return out


def text(ev: dict, task: str) -> str:
    try:
        d = correlate(ev, task)
    except Exception as ex:                                 # a hint, never a reason to fail
        return "factory diagnosis unavailable (%r)" % ex
    if d["n"] < 5:
        return ""
    bus.emit("diagnose", "orchestrator", "diagnosis", n=d["n"], links=[(x["feature"], x["form"], x["r"]) for x in d["links"]])
    lines = ["\nFACTORY DIAGNOSIS (twin ground truth; your skill cannot read it, but it can MEASURE or CORRECT the physical "
             "quantity named here). Signed error over %d seeds: mean %.3g, spread %.3g. %d candidate links tested: "
             "with few seeds some are chance, trust |r| >= 0.85 or a slope that matches physics."
             % (d["n"], d["mean_error"], d["std_error"], d.get("n_features", 0))]
    if not d["links"]:
        lines.append("No hidden variable or returned value explains the error (|r| below threshold): look at noise, "
                     "the method, or start conditions.")
    for x in d["links"]:
        lines.append("- error ~ %.4g + %.4g * %s%s  (r = %.2f; spread left if corrected: %.3g)"
                     % (x["intercept"], x["slope"], x["feature"], "^2" if x["form"] == "x^2" else "", x["r"],
                        x["std_after_nm"]))
    lines.append("A strong link to a hidden variable means the method is biased by that physical quantity: find how to "
                 "measure it or null it on the microscope. A link to one of your own numbers means that step drives "
                 "the error. A large mean with a small spread is a bias, a large spread is noise.")
    return "\n".join(lines)
