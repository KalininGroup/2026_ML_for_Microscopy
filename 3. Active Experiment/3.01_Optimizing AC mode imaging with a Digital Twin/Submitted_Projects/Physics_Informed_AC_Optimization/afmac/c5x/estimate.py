"""Unknown-sample tip-radius estimation on the twin (inference only).

Reads: the probe name and nominal lever constants (k, from tuning), and the permitted
channels Height, Amplitude, Phase, MinForce, MaxForce. Never reads tip parameters, sample
parameters, Truth or NormMean, and never changes the sample or the tip. Its own held-run loop
does not request the parameter block (core.run_held returns it; that is avoided here).

Adaptive acquisition: scan settled lines at the probe's calibrated operating point; stop once
the line medians are stable (>= ``min_lines``) or continue up to ``max_lines`` when two
adhesion states, a single odd line or large scatter are seen. If the first estimate falls in
the large-tip ambiguity band and a second operating point is calibrated, measure there too.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np

from .. import core
from . import features

NM = 1e-9
CH = ["Height", "Amplitude", "Phase", "MinForce", "MaxForce"]
SCAN = {"points": 64, "scan_size": 1e-7, "scan_rate": 1.0, "aspect": "1:1", "scan_angle": 0.0}
MODEL = Path(__file__).resolve().parents[2] / "results" / "c5x" / "model"


def load_model(path=None):
    p = Path(path) if path else MODEL / "final.pkl"
    with open(p, "rb") as fh:
        m = pickle.load(fh)
    meta = json.loads(p.with_suffix(".json").read_text()) if p.with_suffix(".json").exists() else {}
    return m, meta


def _lines_json(d):
    return {ch: {k: (np.asarray(v, float) * (1 if ch == "Phase" else 1e9)).round(5).tolist()
                 for k, v in d["data"][ch].items()} for ch in CH if ch in d["data"]}


def measure(twin, inst, op, min_lines=9, max_lines=25, log=print):
    """One held image at ``op``; first line = engagement/settling; stops adaptively."""
    base = core.summary(twin)["settings"]["scan"]                 # scan settings only
    scan = {**base, **SCAN, "lines": max_lines, **inst.scan_for(op["A0"], op["r"]), "gain": op["gain"]}
    t0 = time.time()
    rid = twin.start_image(scan, hold=True)
    out, feats = [], []
    reason = "max lines"
    try:
        for d in twin.lines(rid, channels=CH):
            out.append({"number": d["number"], "data": _lines_json(d)})
            if d["number"] > 0:
                feats.append(features.line_features(out[-1]["data"]))
            if d["number"] >= max_lines - 1:
                break
            n = len(feats)
            if n >= min_lines:
                a = features.aggregate(feats)
                med = np.asarray(a["line_meds"])
                recent = np.median(med[-4:])
                stable = abs(recent - np.median(med)) < 0.01 * abs(np.median(med)) + 0.01
                odd = a["n_states"] == 2 or a["between_mad"] > 0.03 * abs(np.median(med))
                if stable and not odd:
                    reason = f"stable after {n} settled lines"
                    break
            twin.next(rid)
    finally:
        if twin.state(rid).get("status") in ("queued", "running"):
            try:
                twin.stop(rid)
            except Exception:  # noqa: BLE001
                pass
    return dict(run=rid, op=op, lines=out, n_settled=len(feats), stop=reason, seconds=time.time() - t0,
                agg=features.aggregate(feats))


def record_of(meas, probe):
    a = meas["agg"]
    return dict(source="live", probe=probe, A0_nm=meas["op"]["A0"] / NM, r=meas["op"]["r"], sample="unknown",
                family="unknown", lines=None, agg=a, raw_available=True, label={})


def estimate_tip(twin, model_path=None, geometry=True, log=print):
    from . import geometry as geo
    t0 = time.time()
    model, meta = load_model(model_path)
    inst = core.prepare_ac(twin, log=log)
    probe = inst.probe or "AC240"
    ops = meta.get("operating_points", {})
    if probe not in ops:
        return dict(challenge="tip_estimation", probe=probe, radius=None, conf="none",
                    flags=[f"no validated calibration for probe {probe}"], seconds=time.time() - t0)
    op = {"A0": ops[probe]["A0_nm"] * NM, "r": ops[probe]["r"], "gain": ops[probe]["gain"]}
    meas = measure(twin, inst, op, log=log)
    rec = record_of(meas, probe)
    p = model.predict(rec)
    out = dict(challenge="tip_estimation", probe=probe, k=inst.k, method=meta.get("method"), radius_nm=p["R"],
               interval_nm=[p["lo"], p["hi"]], interval_kind=meta.get("interval_kind", "empirical"),
               conf=p["conf"], flags=list(p["flags"]), minforce_nN=p.get("parts", {}).get("F"),
               measurement=dict(run=meas["run"], n_settled=meas["n_settled"], stop=meas["stop"],
                                seconds=meas["seconds"]), parts=p.get("parts"),
               features={k: v for k, v in rec["agg"].items() if not k.startswith("_")})   # measured features only
    second = ops.get(probe + "_2")
    if second and any("ambiguity band" in f for f in p["flags"]):
        op2 = {"A0": second["A0_nm"] * NM, "r": second["r"], "gain": second["gain"]}
        m2 = measure(twin, inst, op2, min_lines=6, max_lines=12, log=log)
        p2 = model.predict(record_of(m2, probe))
        out["second"] = dict(op=second, radius_nm=p2["R"], interval_nm=[p2["lo"], p2["hi"]], flags=p2["flags"],
                             minforce_nN=p2.get("parts", {}).get("F"), run=m2["run"])
        if np.isfinite(p2["R"]) and p2["R"] > second.get("adopt_above_nm", 45) and p2["conf"] != "low":
            out["flags"].append(f"second operating point indicates a large tip ({p2['R']:.0f} nm): adopted")
            out.update(radius_nm=p2["R"], interval_nm=[p2["lo"], p2["hi"]], conf=p2["conf"])
        else:
            out["flags"].append("second operating point consistent with the first estimate")
    small = ops.get(probe + "_small")
    if small and np.isfinite(out["radius_nm"] or np.nan) and out["radius_nm"] < small.get("below_nm", 12):
        # small tips: the adhesion curve at the main operating point is flat below ~8 nm; rescan at the smaller
        # free amplitude, whose curve is about twice as steep there, and adopt that estimate (not an average)
        op3 = {"A0": small["A0_nm"] * NM, "r": small["r"], "gain": small["gain"]}
        m3 = measure(twin, inst, op3, min_lines=6, max_lines=14, log=log)
        p3 = model.predict(record_of(m3, probe))
        out["small_tip"] = dict(op=small, radius_nm=p3["R"], interval_nm=[p3["lo"], p3["hi"]], flags=p3["flags"],
                                minforce_nN=p3.get("parts", {}).get("F"), run=m3["run"], conf=p3["conf"],
                                n_settled=m3["n_settled"], seconds=m3["seconds"])
        if np.isfinite(p3["R"]) and not any("out of range" in f for f in p3["flags"]):
            out["first"] = dict(radius_nm=out["radius_nm"], interval_nm=out["interval_nm"], conf=out["conf"])
            out["flags"].append(f"small tip: refined at A0 {small['A0_nm']:g} nm ({out['radius_nm']:.1f} -> {p3['R']:.1f} nm)")
            out.update(radius_nm=p3["R"], interval_nm=[p3["lo"], p3["hi"]], conf=p3["conf"])
            out["flags"] += [f"(small-tip scan) {f}" for f in p3["flags"]]
        else:
            out["flags"].append("small-tip rescan out of its calibrated range: first estimate kept")
    if geometry:
        img = np.array([L["data"]["Height"]["Trace"] for L in meas["lines"][1:]])
        rt = np.array([L["data"]["Height"]["Retrace"] for L in meas["lines"][1:]])
        noise = float(np.nanmedian([features.height_roughness(a, b)["noise"] for a, b in zip(img, rt)]))
        g = geo.bound_from_image(img, SCAN["scan_size"] / NM / SCAN["points"], noise=noise)
        g.pop("P", None)
        out["geometry"] = dict(g, note="blind reconstruction (1-D per line): a consistency check; at this pixel "
                                       "size and noise it is not a guaranteed bound (see report)")
        if g.get("informative") and np.isfinite(out["radius_nm"] or np.nan) and g["R"] < 0.5 * out["radius_nm"]:
            out["flags"].append("geometry suggests a sharper tip than the force estimate (inconsistency)")
    out["seconds"] = time.time() - t0
    log(f"C5x: tip radius {out['radius_nm']:.1f} nm (interval {out['interval_nm'][0]:.1f}-{out['interval_nm'][1]:.1f}, "
        f"confidence {out['conf']}); {'; '.join(out['flags']) or 'no flags'}")
    return out
