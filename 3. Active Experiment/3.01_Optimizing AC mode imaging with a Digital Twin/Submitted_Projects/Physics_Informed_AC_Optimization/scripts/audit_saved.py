"""Recalculate the AC hackathon audit from saved data only. Run from any directory."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afmac import core, tipest

OUT = ROOT / "audit"
DATA = ROOT / "results"
OUT.mkdir(exist_ok=True)


def save(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def measure(path):
    run = json.loads(path.read_text())
    name, method = path.stem.rsplit("_", 1)
    cond = run["condition"]
    p = cond["params"]
    row = dict(version=path.parent.name, sample=name, method=method,
               low_GPa=p.get("E_low",p.get("E_sample"))/1e9,
               high_GPa=p.get("E_high",p.get("E_sample"))/1e9,
               depth_setting_nm=p["depth"]*1e9, roughness_nm=p["roughness_rms"]*1e9,
               radius_nm=p["tip_radius"]*1e9, total_s=run.get("total_seconds",run.get("seconds")))
    if method == "c5":
        est, ref = run["radius"], run["true_radius"]
        lo, hi = run["radius_range"]
        table = tipest.load_table(run["probe"])
        assert abs(tipest.invert(table, run["minforce"])[0]-est) < 1e-15
        row.update(est_nm=est*1e9, error_pct=100*(est/ref-1), covered=lo<=ref<=hi,
                   low_nm=lo*1e9, high_nm=hi*1e9, minforce_nN=run["minforce"]*1e9)
        return row
    lines = run["lines"]
    for d in lines:
        for ch in d["data"].values():
            for k in ch:
                ch[k] = np.array(ch[k], dtype=float)
    score = core.image_score(run, cond["f_limit"] if method in ("default","c1") else None)
    for key in ("feedback_err_nm","topo_err_nm","phase_rep_frac","phase_att_frac","fmax_nN","scan_seconds"):
        assert np.isclose(score[key],run["score"][key]), (path,key)
    row.update(score)
    def channel(key):
        return np.array([[d["data"][key][k] for k in core.DIRS] for d in lines])
    ph, mf = channel("Phase"), channel("MaxForce")*1e9
    assert np.isfinite(ph).all() and np.isfinite(mf).all()
    idx = np.unravel_index(mf.argmax(), mf.shape)
    row.update(worst_line=idx[0],direction=core.DIRS[idx[1]],x_index=idx[2],
               readings=ph.size,nonrep=int((ph>=90).sum()), nonatt=int((ph<=90).sum()),
               lines_nonrep=int((ph>=90).any(axis=(1,2)).sum()),
               lines_nonatt=int((ph<=90).any(axis=(1,2)).sum()),
               above_5nN=int((mf>5).sum()), above_6nN=int((mf>6).sum()),
               above_2nN=int((mf>2).sum()),limit_nN=cond["f_limit"]*1e9,
               rate_effective=len(lines)/score["scan_seconds"])
    if method=="default":
        return row
    c, trials = run["choice"], run["tuning_lines"]
    actions = run.get("guard",run.get("adaptive",[]))
    row.update(A0_nm=c["A0"]*1e9,r_start=c["r"],r_end=actions[-1]["r"],gain=c["gain"],
               gain_end=actions[-1]["gain"],feasible=c.get("feasible"),
               rejected_gain=c.get("gain_first_bad"),n_tune=len(trials),
               tuning_peak_nN=max(s["fmax"] for s in trials)*1e9,
               tune_over_limit=sum(s["fmax"]>cond["f_limit"] for s in trials),
               tune_seconds=sum(t["seconds"] for t in run["tuning_runs"]),
               cuts=sum("cut" in s["action"] for s in actions),
               adjustments=sum(s["action"]!="hold" for s in actions))
    if method=="c1":
        row["over_limit_gain_le_33"]=sum(s["fmax"]>cond["f_limit"] and s["gain"]<=33 for s in trials)
    if method=="c2":
        row["nonrep_trace_first"]=int((ph[:,0,0]>=90).sum())
        row["candidates"]=len(c["candidates"])
        row["min_candidate_nN"]=min((s["fmax"]*1e9 for s in c["candidates"]),default=None)
    if method=="c3" and "candidates" in c:
        # Counterfactual candidate ranking only. No predictions for changed dynamics.
        retained=[s for s in c["candidates"] if s["A0"]>=9e-9]
        row["same_A0_from_9"]=bool(retained and max(retained,key=lambda s:s["reserve"])["A0"]==c["A0"])
        row["lines_below_9"]=sum(s["A0"]<9e-9 for s in trials)
    return row


def calibration():
    rows=[]
    for path in (ROOT/"afmac/tip_tables").glob("*.json"):
        tab=json.loads(path.read_text())
        for hold, values in tab["per_sample"].items():
            others=np.array([v for k,v in tab["per_sample"].items() if k!=hold])
            # Match the deployed JSON tables, which use a meniscus envelope.
            train=dict(tab,minforce=[np.median(f[f<=0.8*f.min()]) for f in others.T],
                       spread=np.ptp(others,axis=0))
            for radius,f in zip(tab["radius"],values):
                est=tipest.invert(train,f)[0]
                rows.append(dict(probe=tab["probe"],held_out=hold, radius_nm=radius*1e9,
                                 estimate_nm=est*1e9,error_pct=100*(est/radius-1)))
    save("calibration_holdout",rows)
    return rows


if __name__=="__main__":
    rows=[measure(p) for p in sorted((DATA/"bench").glob("c[0-9][0-9]_*.json"))]
    base={r["sample"]:r for r in rows if r["method"]=="default"}
    for r in rows:
        if r["method"]=="c5":
            continue
        for k in ("feedback_err_nm","topo_err_nm","total_s","fmax_nN"):
            r[k+"_reduction_pct"]=100*(1-r[k]/base[r["sample"]][k])
    save("benchmark",rows)
    prior=[measure(p) for p in sorted(DATA.glob("bench_*/c[0-9][0-9]_*.json"))]
    save("earlier_runs",prior)
    calibration()
    print(len(rows),"current and",len(prior),"archived runs checked")
