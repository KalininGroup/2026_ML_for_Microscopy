"""Step 17: audit Step 16 rescue and compare held-out spots against angular controls.
Metric only. No orientations are refitted; no absolute indexing/ambiguity claim."""
import argparse
import csv
import hashlib
import html
import importlib.util
import io
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, text):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def write_json(path, value):
    atomic(path, json.dumps(value, indent=2, allow_nan=False))


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    atomic(path, buf.getvalue())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_indexer():
    path = Path(__file__).with_name("03_geometric_indexing.py")
    spec = importlib.util.spec_from_file_location("step03_indexer", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scores(q, R, off, idx, excluded):
    """Vectorized strict Step 03 rounding/gates, excluding training HKLs.
    Each HKL can contribute at most one spot (smallest residual). q: batch x n x 2."""
    d = q - off
    z, zlim = idx.zg(d)
    xyz = np.concatenate([d, z[..., None]], axis=-1)
    h = np.rint((xyz @ R) @ idx.Bi.T).astype(np.int64)
    p = h @ idx.B.T @ R.T
    e = np.linalg.norm(p[..., :2] + off - q, axis=-1) / idx.cal
    valid = ((e < idx.a.tol_px) & (abs(p[..., 2] - z) < zlim)
             & np.any(h != 0, axis=-1))
    for key in excluded:
        valid &= ~np.all(h == key, axis=-1)
    order = np.argsort(e, axis=1, kind="stable")
    hsort = np.take_along_axis(h, order[..., None], axis=1)
    vsort = np.take_along_axis(valid, order, axis=1)
    esort = np.take_along_axis(e, order, axis=1)
    keep = vsort.copy()
    for j in range(1, q.shape[1]):
        same = np.all(hsort[:, :j] == hsort[:, j:j+1], axis=-1)
        keep[:, j] &= ~np.any(same & vsort[:, :j], axis=1)
    n = keep.sum(axis=1)
    sq = np.sum(np.where(keep, esort**2, 0.0), axis=1)
    # Count dominates; lower RMS breaks ties, with bounded fractional bonus.
    score = n + (n - sq / idx.a.tol_px**2) / (2 * q.shape[1])
    return n, sq, score


def controls(test, R, off, idx, excluded, observed, reps, seed, coherent=False):
    """Hold orientation, center and radii fixed. Randomize azimuth(s) only."""
    radius = np.linalg.norm(test-off, axis=1)
    theta = np.arctan2((test-off)[:, 1], (test-off)[:, 0])
    rng = np.random.default_rng(seed)
    exceed = count_sum = 0
    for start in range(0, reps, 256):
        batch = min(256, reps-start)
        phase = rng.uniform(-np.pi, np.pi, (batch, 1 if coherent else len(test)))
        angle = theta[None, :] + phase
        points = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=-1) + off
        count, _, score = scores(points, R, off, idx, excluded)
        exceed += int(np.sum(score >= observed-1e-10))
        count_sum += int(count.sum())
    return (1+exceed)/(1+reps), count_sum/reps


def audit_rescue(frame, rr, record, j, idx, reps, targets):
    name = frame["frame"]
    q = (np.array([[float(r["x_refined_px"]), float(r["y_refined_px"])] for r in rr])
         - [float(frame["center_x_px"]), float(frame["center_y_px"])]) * [idx.cal, -idx.cal]
    n = len(q)
    require(n == record["accepted"] and n >= 12, "Step 16 peak count mismatch: " + name)
    order = np.random.default_rng(2026+j).permutation(n)
    test = order[:max(4, n//3)]
    train = order[len(test):]
    R = np.asarray(record["orientation_A"], float)
    off = np.asarray(record["offset_A_px"], float) * idx.cal
    require(R.shape == (3,3) and np.allclose(R @ R.T,np.eye(3),atol=1e-6)
            and np.isclose(np.linalg.det(R),1,atol=1e-6) and off.shape == (2,)
            and np.all(np.isfinite(off)), "Invalid saved orientation: "+name)
    h, _, _, v = idx.assign(R, off, q[train])
    _, _, te, tv = idx.assign(R, off, q[test])
    ha, _, ea, va = idx.assign(R, off, q)
    require((int(v.sum()),int(tv.sum()),len(test),int(va.sum())) ==
            tuple(record[k] for k in ("train_matches","test_matches","test_n","matched")),
            "Step 16 matches do not reproduce: "+name)
    require(np.isclose(np.sqrt(np.mean(te[tv]**2)),record["test_rms_px"],atol=1e-7),
            "Step 16 RMS does not reproduce: "+name)
    saved = {str(s["spot_id"]): s for s in record["spots"]}
    require(len(saved)==int(va.sum())==len(record["spots"]), "Duplicate/missing Step 16 assignments: "+name)
    for k in np.flatnonzero(va):
        s = saved.get(str(rr[k]["spot_id"]))
        require(s is not None and np.array_equal(ha[k],s["hkl_A"])
                and bool(k in test)==s["heldout"]
                and np.isclose(ea[k],s["error_A_px"],atol=1e-7),
                "Step 16 spot assignment mismatch: "+name)
    excluded = h[v]
    count, sq, score = scores(q[test][None], R, off, idx, excluded)
    distinct = int(count[0])
    rms = float(np.sqrt(sq[0]/distinct)) if distinct else None
    # Fixed and documented thresholds; no orientation optimization on controls.
    p_ind, mean_ind = controls(q[test],R,off,idx,excluded,score[0],reps,172026+2*j)
    p_coh, mean_coh = controls(q[test],R,off,idx,excluded,score[0],reps,172027+2*j,True)
    adjusted = min(1.0, p_ind * targets)
    enough = distinct >= 3 and distinct / len(test) >= .60
    supported = enough and adjusted <= .05 and p_coh <= .05
    return dict(frame=name, step16_status=record["status"],
                benchmark_status="control_supported_candidate" if supported else "rescue_not_supported",
                train_matches=int(v.sum()), heldout_n=len(test), heldout_matches=int(tv.sum()),
                heldout_distinct_hkl=distinct, heldout_distinct_fraction=distinct/len(test),
                rms_distinct_px=rms, matched_A=int(va.sum()),
                B_passing_same_spots=sum(bool(s["B_pass"]) for s in saved.values()),
                random_independent_mean=mean_ind, random_coherent_mean=mean_coh,
                p_independent=p_ind, p_independent_adjusted=adjusted, p_coherent=p_coh)


def report_html(summary, rows):
    s=summary
    total=s["total_frames"]
    metrics=[("Total patterns", total),("Baseline · Step 07",s["baseline_candidates"]),
             ("Rescued · Step 16",s["rescued_candidates"]),
             ("Supported by controls",s["control_supported_rescues"]),
             ("Baseline + supported",s["baseline_plus_supported"])]
    cards="".join(f'<div class="card"><small>{html.escape(k)}</small><strong>{v}</strong></div>' for k,v in metrics)
    segments=[("Baseline",s["baseline_candidates"],"#65b9e9"),
              ("Supported rescues",s["control_supported_rescues"],"#72d7a5"),
              ("Other rescues",s["rescued_candidates"]-s["control_supported_rescues"],"#e4b565"),
              ("Not rescued",total-s["baseline_candidates"]-s["rescued_candidates"],"#526477")]
    bar="".join(f'<i style="width:{100*v/max(total,1):.6f}%;background:{color}" title="{k}: {v}"></i>' for k,v,color in segments if v)
    legend="".join(f'<span><b style="background:{color}"></b>{k}: {v}</span>' for k,v,color in segments)
    def fmt(v):
        return "—" if v is None or v=="" else f"{v:.4g}" if isinstance(v,float) else str(v)
    table=[]
    for r in rows:
        if r.get("step16_status")!="rescued_candidate": continue
        keys=["frame","benchmark_status","heldout_n","heldout_distinct_hkl","rms_distinct_px",
              "random_independent_mean","p_independent_adjusted","p_coherent","matched_A"]
        table.append("<tr>" + "".join("<td>"+html.escape(fmt(r.get(k)))+"</td>" for k in keys)+"</tr>")
    if not table:
        table=['<tr><td colspan="9">No rescued candidates to benchmark. Baseline retained.</td></tr>']
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ED-Refine · Indexing benchmark</title>
<style>body{{background:#111821;color:#e1eaf4;font:15px system-ui;margin:0;padding:26px}}main{{max-width:1250px;margin:auto}}a{{color:#8bd2ff}}h1{{font-size:28px;margin-bottom:6px}}h2{{font-size:18px;margin-top:26px}}p,small{{color:#a9bed0;line-height:1.55}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:12px;margin:20px 0}}.card{{border:1px solid #334557;background:#192632;padding:15px;border-radius:10px;display:grid;gap:6px}}strong{{font-size:30px}}.bar{{display:flex;height:20px;border-radius:9px;overflow:hidden}}.legend{{display:flex;gap:18px;flex-wrap:wrap;margin:12px 0}}.legend b{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:7px}}.scroll{{overflow:auto;border:1px solid #334557;border-radius:10px}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{padding:11px;border-bottom:1px solid #334557;text-align:left;white-space:nowrap}}th{{color:#a9bed0;background:#192632}}.note{{border-left:3px solid #e4b565;padding-left:12px}}nav{{display:flex;gap:16px}}</style></head>
<body><main><nav><a href="/">Patterns</a><a href="/rescue">Step 16 · Rescue</a><a href="/scaling">Step 15 · Scaling</a></nav>
<h1>Step 17 · Indexing benchmark</h1><p>Fixed orientations, held-out diffraction spots and radial negative controls.</p>
<div class="cards">{cards}</div><div class="bar">{bar}</div><div class="legend">{legend}</div>
<p>Baseline coverage: {s["baseline_coverage_pct"]:.2f}% · Step 16 candidate coverage: {s["candidate_coverage_pct"]:.2f}% · Baseline plus control-supported rescues: {s["supported_coverage_pct"]:.2f}% ({s["gain_percentage_points"]:+.2f} percentage points).</p>
<h2>Rescued patterns · per-pattern evidence</h2><div class="scroll"><table><thead><tr><th>Pattern</th><th>Decision</th><th>Held out</th><th>Distinct HKL</th><th>RMS (px)</th><th>Random mean</th><th>Adjusted p*</th><th>Coherent p*</th><th>Matched A</th></tr></thead><tbody>{"".join(table)}</tbody></table></div>
<h2>How to read the benchmark</h2><p>Held-out distinct HKL excludes reflections already used to fit the orientation. RMS is the root-mean-square positional residual for these distinct matches. Independent angular controls preserve each radial distance; coherent controls rotate all test spots together. Both use the same orientation, center and matching gates.</p>
<p>*A candidate is supported by these predefined controls if distinct matches ≥ 3 and ≥ 60% of reserved spots, adjusted independent-angle p ≤ 0.05 and coherent-rotation p ≤ 0.05. The adjustment uses all {s["rescue_targets"]} Step 16 targets. These scores are conditional on the chosen angular null models, not proof of the correct absolute HKL.</p><p class="note">{html.escape(s["warning"])}</p>
<p><a href="/api/benchmark_download?file=frame_benchmark.csv">Full frame audit (CSV)</a> · <a href="/api/benchmark_download?file=benchmark_summary.json">Summary (JSON)</a></p></main></body></html>'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",default="results")
    parser.add_argument("--controls",type=int,default=19999)
    parser.add_argument("--no-sound",action="store_true")
    a=parser.parse_args()
    b=Path(a.results)
    man=load(b/"step16/manifest.json")
    require(man.get("version")==1,"Unsupported Step 16 manifest version.")
    for path, expected in man["inputs"].items():
        require(digest(b/path.replace("\\","/"))==expected,"Step 16 input changed: "+path)
    frames=read(b/"frames.csv")
    baseline=read(b/"step07/frame_orientation.csv")
    old={r["frame"]:r for r in baseline}
    names=[f["frame"] for f in frames]
    require(len(names)==len(set(names))==len(baseline)==len(old) and set(names)==set(old),
            "Step 07 must cover every unique input frame.")
    targets=[f for f in frames if old[f["frame"]]["status"]!="candidate_indexed"]
    dashboard=load(b/"step16/rescue_dashboard.json")
    rescue={r["frame"]:r for r in dashboard["frames"]}
    require(dashboard["total_frames"]==len(frames)
            and dashboard["targets"]==len(targets)
            and dashboard["baseline_candidates"]==len(frames)-len(targets),
            "Step 16 totals disagree with Step 07.")
    require(dashboard["processed"]==len(targets)==len(dashboard["frames"])==len(rescue)
            and set(rescue)=={f["frame"] for f in targets},
            "Step 16 is not complete. Wait until all target patterns finish, then rerun.")
    require(a.controls>=max(999,int(np.ceil(len(targets)/.05))-1),
            "Too few controls to reach the adjusted p threshold; use default or more.")
    groups=defaultdict(list)
    for r in read(b/"step04/refined_spots.csv"):
        if r["accepted"]=="1":groups[r["frame"]].append(r)
    mod=load_indexer()
    meta=load(b/"step02/reciprocal_summary.json")
    settings=load(b/"step05/manifest.json")["settings"]
    idx=mod.Indexer(np.array(meta["reciprocal_basis_columns_A^-1"]),np.empty((0,3)),
                    meta["calibration_A^-1_per_px"],SimpleNamespace(**settings))
    output=b/"step17"
    output.mkdir(exist_ok=True)
    rows = {}
    for f in frames:
        name=f["frame"]
        rows[name]=dict(frame=name,step07_status=old[name]["status"],
                        step16_status="not_targeted", benchmark_status="baseline_candidate",
                        baseline_matched=int(old[name]["matched"]))
    rescued_count=sum(r["status"]=="rescued_candidate" for r in rescue.values())
    require(dashboard["rescued_candidates"]==rescued_count,"Step 16 rescue count mismatch.")
    print(f"Benchmark: {len(frames)} total patterns, {len(targets)} Step 16 targets, {rescued_count} rescued candidates.",flush=True)
    for j,f in enumerate(targets):
        name=f["frame"]
        r=rescue[name]
        rows[name].update(step16_status=r["status"],benchmark_status="not_rescued")
        if r["status"]=="rescued_candidate":
            rows[name].update(audit_rescue(f,groups[name],r,j,idx,a.controls,len(targets)))
            print(f'{j+1}/{len(targets)} | {name} | {rows[name]["benchmark_status"]}',flush=True)
        elif (j+1)%25==0 or j+1==len(targets):
            print(f"{j+1}/{len(targets)} target patterns checked.",flush=True)
    data=list(rows.values())
    counts=Counter(r["benchmark_status"] for r in data)
    n=len(frames)
    require(n>0,"Empty dataset.")
    base=counts["baseline_candidate"]; good=counts["control_supported_candidate"]
    pct=lambda k:100*k/n
    s=dict(total_frames=n,baseline_candidates=base,rescue_targets=len(targets),
           rescued_candidates=rescued_count,control_supported_rescues=good,
           baseline_plus_supported=base+good,baseline_plus_all_rescues=base+rescued_count,
           baseline_coverage_pct=pct(base),candidate_coverage_pct=pct(base+rescued_count),
           supported_coverage_pct=pct(base+good),gain_percentage_points=pct(good),
           controls_per_model=a.controls,status_counts=dict(counts),
           warning="Baseline retained as geometric candidates, not ground truth. Held-out spots were already used in the Step 16 acceptance gate, and angular null models are simplifications (not calibrated physical false-positive rates). No global A/B resolution, independent experimental validation, phase identification, or integration of rescued intensities. Earlier results are unchanged.")
    write_csv(output/"frame_benchmark.csv",data)
    write_json(output/"benchmark_summary.json",s)
    write_json(output/"manifest.json",dict(version="1.0",controls=a.controls,
              selection="distinct >=3 and fraction >=0.60; independent-angle adjusted p <=0.05; coherent p <=0.05",
              inputs={**man["inputs"],"step16/manifest.json":digest(b/"step16/manifest.json"),
              "step16/rescue_dashboard.json":digest(b/"step16/rescue_dashboard.json")},
              indexer_sha256=digest(Path(__file__).with_name("03_geometric_indexing.py"))))
    atomic(output/"benchmark_report.html",report_html(s,data))
    print(json.dumps(s,indent=2),flush=True)
    if not a.no_sound:mod.sound("ok" if good else "warning")


if __name__=="__main__":
    main()
