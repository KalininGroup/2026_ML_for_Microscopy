"""Challenge 4, saved-data analysis and offline replay (no twin access).

1. Algorithm A's 8 saved runs (results/bench/*_c4.json vs *_default.json): operating point,
   gain ramp, the cause of the first rejected gain, final-frame gain changes, scores.
2. Replay of the online detectors on recorded final-frame lines (A's frames) and on the
   AC240 gain map (results/map_AC240_gain.json, every gain recorded twice at A0 15 and 40 nm):
   A's rule (engine.oscillating) vs the C4 states (OSC_WARN / OSC_SEVERE).
3. RLS forgetting factor: one-step-ahead (predict-before-update) error of log(amp_err) on the
   recorded ramps and frames for lambda in 0.90 ... 1.00.
Replay evaluates decisions on recorded lines; it cannot show the closed-loop response to a
different control trajectory, so nothing here is reported as a measured improvement.

    py -3.14 scripts/c4x_offline.py      -> results/c4x/offline/{A_runs.csv, replay.json, ...}
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afmac import engine  # noqa: E402
from afmac.c4x import features, rls, states  # noqa: E402

OUT = ROOT / "results" / "c4x" / "offline"
NM, NN = 1e-9, 1e-9


def load(p):
    return json.load(open(p, encoding="utf8"))


def frame_feats(d):
    inst = d["instrument"]
    out = []
    for L in d["lines"]:
        a = L["applied"]
        A0 = a["drive_amp"] * inst["m_per_drive_volt"]
        Asp = a["setpoint_ac"] * inst["amp_invols"]
        f = features.line_features(L, A0, Asp, a["gain"])
        f["gain_applied"] = a["gain"]
        out.append(f)
    return out


def classify_rejection(ramp, first_bad, f_lim):
    """Why A rejected ``first_bad``: from the ramp lines at that gain vs the accepted ones."""
    acc = [t for t in ramp if t["gain"] < first_bad - 1e-9]
    bad = [t for t in ramp if abs(t["gain"] - first_bad) < 1e-9]
    if not bad:
        return "none", {}
    a_ref = np.median([t["amp_err_abs"] * t["gain"] for t in acc]) if acc else None
    b = bad[-1]
    growth = (b["amp_err_abs"] * b["gain"] / a_ref) if a_ref else None
    if not acc:                                    # first gain: compare repeats at the same gain
        fm = [t["fmax"] for t in bad]
        if max(fm) > f_lim and min(fm) <= f_lim:
            return "force excursion at constant gain (topographic/sporadic)", dict(fmax_nN=[x / NN for x in fm])
        if b["lag1"] is not None and b["lag1"] < -0.15:
            return "negative lag1 only (noise-like error, no growth reference)", dict(lag1=b["lag1"])
        return "other", {}
    ev = dict(growth=growth, lag1=b["lag1"], fmax_nN=b["fmax"] / NN)
    if growth and growth >= 2:
        return "instability (error x>=2 above a/K, force jump)", ev
    if b["fmax"] > f_lim:
        return "force above A's tuning limit (no instability signature)" if (growth or 1) < 1.3 else \
            "force with error growth (marginal)", ev
    if b["lag1"] is not None and b["lag1"] < -0.15:
        return "negative lag1 only", ev
    return "error stopped falling as 1/K", ev


def analyse_a():
    rows = []
    for p in sorted((ROOT / "results" / "bench").glob("c0*_c4.json")):
        d = load(p)
        df = load(str(p).replace("_c4", "_default"))
        c, sc, sd = d["choice"], d["score"], df["score"]
        ramp = [t for t in d["tuning_lines"] if abs(t["A0"] - c["A0"]) < 1e-15 and abs(t["r"] - c["r"]) < 1e-9]
        why, ev = classify_rejection(ramp, c.get("gain_first_bad"), 0.7 * 5 * NN)
        ad = d["adaptive"]
        g = [x["gain"] for x in ad]
        cuts = sum("gain cut" in x["action"] for x in ad)
        ups = sum("gain up" in x["action"] for x in ad)
        rups = sum("r up" in x["action"] for x in ad)
        ff = frame_feats(d)
        a_osc = sum(engine.oscillating(None, {"lag1": f["lag1"]}) for f in ff)
        ref = states.reference(ff[:3])
        c4 = [states.diagnose(f, ref, states.StateConfig())["states"] for f in ff]
        rows.append(dict(
            cond=p.stem[:-3], A0_nm=c["A0"] / NM, r=c["r"], gain_tuned=c["gain"], gain_last_good=c["gain_last_good"],
            gain_first_bad=c["gain_first_bad"], rejection=why, rejection_evidence=json.dumps(
                {k: (round(v, 3) if isinstance(v, float) else v) for k, v in ev.items()}),
            tuning_lines=len(d["tuning_lines"]), tuning_fmax_nN=max(t["fmax"] for t in d["tuning_lines"]) / NN,
            ramp_a_cv=float(np.std([t["amp_err_abs"] * t["gain"] for t in ramp if t["gain"] < (c["gain_first_bad"] or 1e9)]) /
                            np.mean([t["amp_err_abs"] * t["gain"] for t in ramp if t["gain"] < (c["gain_first_bad"] or 1e9)])),
            final_gain_first=g[0], final_gain_last=g[-1], gain_min=min(g), gain_cuts=cuts, gain_ups=ups, r_ups=rups,
            replay_A_rule_alarms=a_osc, replay_c4_warn=sum("OSC_WARN" in s for s in c4),
            replay_c4_severe=sum("OSC_SEVERE" in s for s in c4), replay_c4_noise=sum("NOISE_HF" in s for s in c4),
            fb_err_nm=sc["feedback_err_nm"], topo_err_nm=sc["topo_err_nm"], tr_nm=sc["trace_retrace_nm"],
            fmax_nN=sc["fmax_nN"], f99_nN=sc["f99_nN"], over_5nN=sc["fmax_nN"] > 5,
            def_fb_err_nm=sd["feedback_err_nm"], def_topo_err_nm=sd["topo_err_nm"], def_fmax_nN=sd["fmax_nN"],
            fb_change=sc["feedback_err_nm"] / sd["feedback_err_nm"] - 1, topo_change=sc["topo_err_nm"] / sd["topo_err_nm"] - 1,
            amp_err_first_pm=ad[0]["amp_err"] * 1e12, amp_err_last_pm=ad[-1]["amp_err"] * 1e12))
    return rows


def replay_gain_map():
    d = load(ROOT / "results" / "map_AC240_gain.json")
    inst = d["instrument"]
    by = {}
    for L in d["lines"]:
        a = L["applied"]
        A0 = a["drive_amp"] * inst["m_per_drive_volt"]
        f = features.line_features(L, A0, a["setpoint_ac"] * inst["amp_invols"], a["gain"])
        f["gain"] = a["gain"]
        f["A0_nm"] = round(A0 / NM)
        by.setdefault(f["A0_nm"], []).append(f)
    out = []
    for A0, fs in by.items():
        ref = states.reference([f for f in fs if f["gain"] <= 10])
        for f in fs:
            st = states.diagnose(f, ref, states.StateConfig())
            # "truth" for this replay: the line is unstable if its tracking demand a = err*K is >= 2x the
            # low-gain reference AND its peak force is > 10 nN (both visible in the recorded data)
            unstable = (f["a_demand"] / ref["a_demand"] >= 2) and f["fmax"] > 10 * NN
            out.append(dict(A0_nm=A0, gain=f["gain"], growth=f["a_demand"] / ref["a_demand"], hf=f["hf_frac"],
                            lag1=f["lag1"], lag2=f["lag2"], fmax_nN=f["fmax"] / NN, unstable=unstable,
                            A_rule=engine.oscillating(None, {"lag1": f["lag1"]}), c4=st["states"]))
    return out


def lambda_selection():
    """One-step-ahead MAE of log(amp_err) for each forgetting factor (predict, then update),
    over A's 8 final frames (the realistic setting: a frame of 32 lines, mostly constant gain)."""
    res = {}
    seqs = []
    for p in sorted((ROOT / "results" / "bench").glob("c0*_c4.json")):
        ff = frame_feats(load(p))
        sref = np.median([f["slope_p95"] for f in ff[:3]])
        seqs.append([(np.array([1.0, math.log(f["gain_applied"]), math.log(f["slope_p95"] / sref)]),
                      math.log(f["amp_err"])) for f in ff])
    for lam in (0.90, 0.95, 0.98, 0.99, 1.00):
        errs = []
        for seq in seqs:
            m = rls.RLS(3, lam=lam, p0=1.0, theta0=[seq[0][1] + seq[0][0][1], -1.0, 0.5])
            for i, (phi, y) in enumerate(seq):
                if i >= 3:
                    errs.append(abs(y - m.predict(phi)[0]))
                m.update(phi, y)
        res[lam] = dict(mae=float(np.mean(errs)), p90=float(np.percentile(errs, 90)), n=len(errs))
    return res


def ramp_rls():
    """Predict-before-update on A's gain ramps: the residual at each step, in log units."""
    out = {}
    for p in sorted((ROOT / "results" / "bench").glob("c0*_c4.json")):
        d = load(p)
        c = d["choice"]
        ramp = [t for t in d["tuning_lines"] if abs(t["A0"] - c["A0"]) < 1e-15 and abs(t["r"] - c["r"]) < 1e-9]
        if len(ramp) < 3:
            continue
        m = rls.RLS(2, lam=1.0, p0=1.0, theta0=[math.log(ramp[0]["amp_err_abs"] * ramp[0]["gain"]), -1.0])
        rows = []
        for t in ramp:
            phi = np.array([1.0, math.log(t["gain"])])
            y = math.log(t["amp_err_abs"])
            yp, sp = m.predict(phi)
            rows.append(dict(gain=t["gain"], y=y, pred=yp, sd=sp, z=(y - yp) / sp, fmax_nN=t["fmax"] / NN))
            m.update(phi, y)
        out[p.stem[:-3]] = dict(rows=rows, theta=m.theta.tolist())
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = analyse_a()
    with open(OUT / "A_runs.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    gm = replay_gain_map()
    lam = lambda_selection()
    rr = ramp_rls()
    tp = sum(1 for x in gm if x["unstable"] and "OSC_SEVERE" in x["c4"])
    fn = sum(1 for x in gm if x["unstable"] and "OSC_SEVERE" not in x["c4"])
    fp = sum(1 for x in gm if not x["unstable"] and ("OSC_SEVERE" in x["c4"] or "OSC_WARN" in x["c4"]))
    a_tp = sum(1 for x in gm if x["unstable"] and x["A_rule"])
    a_fp = sum(1 for x in gm if not x["unstable"] and x["A_rule"])
    summary = dict(
        A=dict(median_fb_change=float(np.median([r["fb_change"] for r in rows])),
               median_topo_change=float(np.median([r["topo_change"] for r in rows])),
               over_5nN=sum(r["over_5nN"] for r in rows), max_fmax=max(r["fmax_nN"] for r in rows),
               median_tuning_lines=float(np.median([r["tuning_lines"] for r in rows])),
               rejections={r["cond"]: r["rejection"] for r in rows},
               flat_amp_err_pm=[rows[4]["amp_err_first_pm"], rows[4]["amp_err_last_pm"]]),
        frames=dict(A_rule_alarms=sum(r["replay_A_rule_alarms"] for r in rows),
                    c4_warn=sum(r["replay_c4_warn"] for r in rows), c4_severe=sum(r["replay_c4_severe"] for r in rows),
                    lines=32 * len(rows)),
        gain_map=dict(lines=len(gm), unstable=sum(x["unstable"] for x in gm), c4_severe_tp=tp, c4_severe_fn=fn,
                      c4_alarm_fp=fp, A_rule_tp=a_tp, A_rule_fp=a_fp),
        lambda_selection=lam,
        ramp_rls={k: dict(theta1=v["theta"][1], z_at_reject=[round(r["z"], 1) for r in v["rows"]][-2:]) for k, v in rr.items()})
    json.dump(dict(summary=summary, gain_map=gm, ramp_rls=rr), open(OUT / "replay.json", "w"), indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
