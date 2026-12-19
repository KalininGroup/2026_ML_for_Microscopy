"""Step 18: integrate/export Step 17 control-supported rescue patterns.
Keep the Step 13/14 baseline immutable and keep local A/B hypotheses paired.
This is a conditional, unscaled, unmerged metric-only export, not a solved structure.
"""
import argparse
import csv
import hashlib
import html
import importlib.util
import io
import json
import math
import os
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
WARN = ("The Step 17 acceptance is a conditional angular-control test, not independent "
        "experimental validation. A/B are local hypotheses, not globally resolved HKLs. "
        "No combination of A and B, merging, absolute intensity scaling, partiality or "
        "dynamical correction; sigma_bg estimates background noise only. Step 15 scales "
        "are not applied to new frames. Actual saturation is unknown unless specified "
        "in Step 13. Prior results remain unchanged.")

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE/filename)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def atomic(path, text):
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)

def dump(path, obj):
    atomic(path,json.dumps(obj, indent=2, allow_nan=False))

def table(path, rows, fields):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf,fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    atomic(path,buf.getvalue())

def group(rows):
    g=defaultdict(list)
    for r in rows:
        g[r["frame"]].append(r)
    return g

def distinct_index(rows, key, label):
    d={key(r):r for r in rows}
    require(len(d)==len(rows),"Duplicate "+label)
    return d

def good_intensity(r):
    if int(r["usable"])!=1:return False
    I,sig=float(r["intensity_counts"]),float(r["sigma_bg_counts"])
    require(math.isfinite(I) and I>0 and math.isfinite(sig) and sig>0,
            "Invalid intensity marked usable")
    return True

def hkl(row, branch):
    return tuple(int(row[k+"_"+branch]) for k in "hkl")

def check_pair(row):
    a,b=hkl(row,"A"),hkl(row,"B")
    require(a!=(0,0,0) and b==(a[2],-a[1],a[0]),"Invalid A/B HKL pair.")

def stats(rows, branch):
    return dict(observations=len(rows),
                frames=len({int(r["frame"]) for r in rows}),
                unique_local_hkl=len({hkl(r,branch) for r in rows}))

def ensure_rotation(R,label):
    require(R.shape==(3,3) and np.allclose(R@R.T,np.eye(3),atol=1e-6)
            and np.isclose(np.linalg.det(R),1,atol=1e-6),"Invalid orientation "+label)

def recalc_pairs(frame, refined, rec, idx):
    accepted=[r for r in refined if r["accepted"]=="1"]
    require(len(accepted)==int(rec["accepted"]),"Rescue peak count changed.")
    R=np.array(rec["orientation_A"],float);R2=np.array(rec["orientation_B"],float)
    ensure_rotation(R,"A");ensure_rotation(R2,"B")
    off=np.array(rec["offset_A_px"],float)*idx.cal
    off2=np.array(rec["offset_B_px"],float)*idx.cal
    require(off.shape==(2,) and off2.shape==(2,) and np.isfinite(off).all()
            and np.isfinite(off2).all(),"Invalid orientation offsets.")
    center=np.array([float(frame["center_x_px"]),float(frame["center_y_px"])])
    xy=np.array([[float(r["x_refined_px"]),float(r["y_refined_px"])] for r in accepted])
    q=(xy-center)*[idx.cal,-idx.cal]
    ha,_,ea,va=idx.assign(R,off,q)
    hb=ha@np.array([[0,0,1],[0,-1,0],[1,0,0]]).T
    pb=hb@idx.B.T@R2.T
    eb=np.linalg.norm(pb[:,:2]+off2-q,axis=1)/idx.cal
    z,zlim=idx.zg(q-off2)
    vb=(eb<idx.a.tol_px)&(abs(pb[:,2]-z)<zlim)
    saved=distinct_index(rec["spots"],lambda r:str(r["spot_id"]),"rescued spot ID")
    require(len(saved)==int(va.sum())==int(rec["matched"]),"Rescue matched count changed.")
    pairs=[]
    for k in np.flatnonzero(va):
        peak=accepted[k];s=saved.get(str(peak["spot_id"]))
        require(s is not None and np.array_equal(ha[k],s["hkl_A"])
                and np.array_equal(hb[k],s["hkl_B"])
                and np.isclose(ea[k],s["error_A_px"],atol=1e-7)
                and np.isclose(eb[k],s["error_B_px"],atol=1e-7)
                and bool(vb[k])==bool(s["B_pass"]),"Rescue geometry mismatch: "+frame["frame"])
        pairs.append((peak,s))
    return pairs

def report(summary, frame_rows):
    s=summary
    pre=s["baseline_quality_observations"];new=s["new_quality_observations"];total=pre+new
    metrics=[("Total input patterns",s["total_frames"]),
             ("Step 17 supported rescues",s["supported_rescue_frames"]),
             ("New frames with usable I",s["new_frames_with_usable_intensities"]),
             ("Baseline reflections",pre),("New usable reflections",new),("Expanded reflections",total)]
    cards="".join(f'<div class="card"><small>{k}</small><strong>{v:,}</strong></div>' for k,v in metrics)
    bars=[]
    for label,base,added in [("Before · Step 14",pre,0),("After · Step 18",pre,new)]:
        bars.append(f'<div class="bar-row"><span>{label}</span><div class="track"><i style="width:{100*base/max(total,1):.6f}%;background:#65b9e9"></i><i style="width:{100*added/max(total,1):.6f}%;background:#72d7a5"></i></div><b>{base+added:,}</b></div>')
    selected=[r for r in frame_rows if r["benchmark_status"]=="control_supported_candidate"]
    rows="".join("<tr>"+"".join(f"<td>{html.escape(str(r[k]))}</td>" for k in
           ("frame","filename","rescued_matched","paired_geometry","new_measured","new_usable"))+"</tr>" for r in selected)
    rows=rows or '<tr><td colspan="6">No Step 17 control-supported rescues. Baseline is preserved.</td></tr>'
    downloads="".join(f'<li><a href="/api/expanded_download?file={name}">{label}</a></li>' for name,label in [
        ("expanded_local_A_unmerged.hkl","Expanded local A · HKL"),
        ("expanded_local_B_unmerged.hkl","Expanded local B · HKL"),
        ("expanded_local_A_unmerged.csv","Expanded A · CSV with provenance"),
        ("expanded_local_B_unmerged.csv","Expanded B · CSV with provenance"),
        ("rescued_local_A_unmerged.hkl","New observations only · A"),
        ("rescued_local_B_unmerged.hkl","New observations only · B"),
        ("expanded_observation_audit.csv","Paired A/B audit (including rejected spots)"),
        ("frame_export_audit.csv","All input patterns · CSV"),
        ("expanded_summary.json","Summary · JSON"),("README.txt","Export format and limitations")])
    gain="not defined (no baseline)" if s["observation_gain_pct"] is None else f'{s["observation_gain_pct"]:+.2f}%'
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>ED-Refine · Expanded HKL export</title><style>
body{{background:#111821;color:#e2eaf2;font:15px system-ui;margin:0;padding:25px}}main{{max-width:1250px;margin:auto}}a{{color:#8bd2ff}}nav{{display:flex;gap:18px;flex-wrap:wrap}}small,p{{color:#a9bed0;line-height:1.5}}h1{{font-size:28px;margin-bottom:4px}}h2{{font-size:19px;margin-top:27px}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:20px 0}}.card{{background:#192632;border:1px solid #334557;border-radius:10px;padding:14px;display:grid;gap:8px}}strong{{font-size:29px}}.bar-row{{display:grid;grid-template-columns:155px 1fr 70px;gap:10px;align-items:center;margin:12px 0}}.track{{height:19px;border-radius:6px;background:#273340;display:flex;overflow:hidden}}.scroll{{overflow:auto;border:1px solid #334557;border-radius:10px}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{padding:11px;text-align:left;border-bottom:1px solid #334557;white-space:nowrap}}th{{background:#192632;color:#a9bed0}}.note{{border-left:3px solid #e4b565;padding-left:13px}}ul{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:10px;line-height:1.5}}@media(max-width:620px){{body{{padding:14px}}.bar-row{{grid-template-columns:110px 1fr 55px;font-size:12px}}}}</style></head><body><main>
<nav><a href="/">Patterns</a><a href="/benchmark">Step 17 · Benchmark</a><a href="/export">Step 14 · Original export</a></nav>
<h1>Step 18 · Expanded HKL export</h1><p>Compare the unchanged baseline with extra measured reflections from supported rescues.</p><div class="cards">{cards}</div>
<h2>Usable, unmerged observations</h2>{"".join(bars)}<p>Increase: {gain}. Local A distinct HKL labels: {s["baseline_unique_local_A"]:,} → {s["expanded_unique_local_A"]:,}. These counts are geometry diagnostics, not globally resolved crystallographic completeness.</p>
<h2>Supported rescue patterns</h2><div class="scroll"><table><thead><tr><th>Frame</th><th>File</th><th>Matched A</th><th>Pass both gates</th><th>Measured I</th><th>Usable I</th></tr></thead><tbody>{rows}</tbody></table></div>
<h2>Download conditional observations</h2><p>Choose A or B for each pattern only after resolving ambiguity. The A and B exports describe the same measured intensities; never combine them as independent reflections.</p><ul>{downloads}</ul><p class="note">{html.escape(WARN)}</p></main></body></html>'''

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",default="results")
    p.add_argument("--raw",default="raw.zip")
    p.add_argument("--no-sound",action="store_true")
    a=p.parse_args()
    b=Path(a.results);raw=Path(a.raw)
    m17=load(b/"step17/manifest.json")
    require(m17["version"]=="1.0","Unsupported Step 17 manifest.")
    for path,x in m17["inputs"].items():
        require(sha(b/path.replace("\\","/"))==x,"Step 17 input changed: "+path)
    require(sha(HERE/"03_geometric_indexing.py")==m17["indexer_sha256"],"Indexer changed since Step 17.")
    m13=load(b/"step13/manifest.json");m14=load(b/"step14/manifest.json")
    require(not m13["settings"].get("allow_partial") and not m14["settings"].get("allow_partial"),
            "Complete Steps 13 and 14 without --allow-partial first.")
    paths14=dict(intensity="step13/integrated_reflections.csv",summary="step13/intensity_summary.json",
                 manifest="step13/manifest.json",globalcsv="step12/frame_global_ambiguity.csv",
                 globalmanifest="step12/manifest.json",meta="step02/reciprocal_summary.json")
    for key,path in paths14.items():
        require(sha(b/path)==m14["inputs"][key],"Step 14 input changed: "+path)
    raw_hash=sha(raw)
    require(raw_hash==m13["inputs"]["raw"],"Raw ZIP changed since Step 13.")
    for key,path in dict(frames="frames.csv",spots="spots.csv",ref="step04/refined_spots.csv",
                         meta="step02/reciprocal_summary.json").items():
        require(sha(b/path)==m13["inputs"][key],"Step 13 input changed: "+path)
    frames=read(b/"frames.csv")
    names=distinct_index(frames,lambda r:r["frame"],"frame filename")
    bench=distinct_index(read(b/"step17/frame_benchmark.csv"),lambda r:r["frame"],"Step 17 frame")
    s17=load(b/"step17/benchmark_summary.json")
    rs=load(b/"step16/rescue_dashboard.json")
    rescue=distinct_index(rs["frames"],lambda r:r["frame"],"Step 16 frame")
    selected=[f["frame"] for f in frames if bench.get(f["frame"],{}).get("benchmark_status")=="control_supported_candidate"]
    require(set(bench)==set(names) and len(frames)==int(s17["total_frames"]),"Step 17 incomplete.")
    old=distinct_index(read(b/"step07/frame_orientation.csv"),lambda r:r["frame"],"Step 07 frame")
    require(set(old)==set(names),"Step 07 incomplete.")
    base_count=sum(r["status"]=="candidate_indexed" for r in old.values())
    require(base_count==s17["baseline_candidates"] and len(selected)==s17["control_supported_rescues"],
            "Step 17 count mismatch.")
    targets=len(frames)-base_count
    require(targets==s17["rescue_targets"]==rs["targets"]==rs["processed"]
            and set(rescue)=={f for f in names if old[f]["status"]!="candidate_indexed"},"Step 16 incomplete.")
    for name in names:
        r=bench[name]
        if old[name]["status"]=="candidate_indexed":
            require(r["benchmark_status"]=="baseline_candidate","Step 17 baseline changed: "+name)
        else:
            require(r["step16_status"]==rescue[name]["status"],"Step 16/17 mismatch: "+name)
        if name in selected:
            require(old[name]["status"]!="candidate_indexed" and rescue[name]["status"]=="rescued_candidate"
                    and int(r["heldout_distinct_hkl"])>=3
                    and float(r["heldout_distinct_fraction"])>=.60
                    and float(r["p_independent_adjusted"])<=.05
                    and float(r["p_coherent"])<=.05
                    and int(r["matched_A"])==int(rescue[name]["matched"]),
                    "Step 17 supported rescue gate mismatch: "+name)

    print(f"Step 18: {len(frames)} patterns; {len(selected)} supported rescues.",flush=True)
    integ=module("step13_integration","13_intensity_integration.py")
    exp=module("step14_export","14_hkl_export.py")
    indexer=module("step03_indexer","03_geometric_indexing.py")
    test=integ.selftest();exp.selftest()
    baseline=read(b/"step13/integrated_reflections.csv")
    s13=load(b/"step13/intensity_summary.json");s14=load(b/"step14/hkl_export_summary.json")
    require(len(baseline)==s13["observations"]==s14["input_observations"],"Baseline observation count mismatch.")
    base_seen=set()
    for r in baseline:
        i=int(r["frame"]);require(1<=i<=len(frames) and frames[i-1]["frame"]==r["filename"],
                                 "Baseline frame identity mismatch.")
        require(bench[r["filename"]]["benchmark_status"]=="baseline_candidate","Unexpected baseline frame.")
        check_pair(r);key=(i,hkl(r,"A"))
        require(key not in base_seen,"Duplicate baseline HKL in frame.");base_seen.add(key)
        r.update(origin="baseline_step13",heldout="",error_A_px="",error_B_px="",geometry_B_pass=1)
    base_good=[r for r in baseline if good_intensity(r)]
    require(len(base_good)==s13["quality_pass"]==s14["quality_pass"],"Baseline quality count mismatch.")
    # Reproduce the exact Step 14 local A/B unmerged export before adding anything.
    for branch in "AB":
        actual=read(b/f"step14/local_{branch}_unmerged.csv")
        expected=[exp.obs(r,branch) for r in base_good]
        require(len(actual)==len(expected),"Step 14 baseline export length mismatch.")
        for ac,ex in zip(actual,expected):
            for k,v in ex.items():
                if k in ("x_px","y_px","I","sigma_bg"):
                    require(float(ac[k])==v,"Step 14 baseline value mismatch: "+k)
                else:
                    require(str(ac[k])==str(v),"Step 14 baseline observation mismatch: "+k)

    ref=group(read(b/"step04/refined_spots.csv"));spots=group(read(b/"spots.csv"))
    meta=load(b/"step02/reciprocal_summary.json");settings=load(b/"step05/manifest.json")["settings"]
    idx=indexer.Indexer(np.array(meta["reciprocal_basis_columns_A^-1"]),np.empty((0,3)),
                       meta["calibration_A^-1_per_px"],SimpleNamespace(**settings))
    settings13=m13["settings"];new_rows=[];new_by_frame=defaultdict(list);paired_counts={}
    with zipfile.ZipFile(raw) as z:
        for j,name in enumerate(selected,1):
            i=frames.index(names[name])+1;f=names[name]
            matches=recalc_pairs(f,ref[name],rescue[name],idx)
            accepted={str(r["spot_id"]):r for r in ref[name] if r["accepted"]=="1"}
            detections=distinct_index(spots[name],lambda r:str(r["spot_id"]),"detected spot ID")
            require(set(accepted)<=set(detections),"Refined spot missing from original detection.")
            neighbors=np.asarray([integ.xy(accepted[sid]) if sid in accepted else integ.xy(r,False)
                                   for sid,r in detections.items()],float).reshape(-1,2)
            widths=[np.sqrt(float(r["fwhm_x_px"])*float(r["fwhm_y_px"])) for r in accepted.values()]
            radius=float(settings13["radius"] or np.clip(1.25*np.median(widths) if widths else 4.,3.,6.))
            beam=np.array([float(f["center_x_px"]),float(f["center_y_px"])])
            im=tifffile.imread(io.BytesIO(z.read(name)))
            require(im.ndim==2 and im.shape==(int(f["height"]),int(f["width"])),"TIFF shape mismatch: "+name)
            sat=settings13.get("saturation")
            if sat is None and np.issubdtype(im.dtype,np.integer):sat=float(np.iinfo(im.dtype).max)
            paired_counts[name]=sum(bool(s["B_pass"]) for _,s in matches)
            for peak,s in matches:
                xy=integ.xy(peak)
                r=dict(frame=i,filename=name,source="pattern_rescued",spot_id=peak["spot_id"],
                       x_px=float(xy[0]),y_px=float(xy[1]),
                       **dict(zip(("h_A","k_A","l_A"),map(int,s["hkl_A"]))),
                       **dict(zip(("h_B","k_B","l_B"),map(int,s["hkl_B"]))),
                       ambiguity_status="unresolved_rescue",radius_px=radius,
                       prior_model_counts=float(peak["intensity_model_counts"]),
                       origin="step16_rescue",heldout=int(s["heldout"]),
                       error_A_px=float(s["error_A_px"]),error_B_px=float(s["error_B_px"]),
                       geometry_B_pass=int(s["B_pass"]))
                check_pair(r)
                if s["B_pass"]:
                    other=neighbors[np.linalg.norm(neighbors-xy,axis=1)>.75]
                    r.update(integ.integrate(im,xy,other,beam,radius,sat))
                else:
                    r.update(intensity_counts=None,sigma_bg_counts=None,snr_bg=None,
                             flags="B_gate_failed",usable=0)
                new_rows.append(r);new_by_frame[name].append(r)
            print(f"{j}/{len(selected)} supported patterns | frame {i} | "
                  f"{sum(good_intensity(r) for r in new_by_frame[name])}/{len(matches)} usable reflections",flush=True)
    new_good=[r for r in new_rows if good_intensity(r)]
    expanded=base_good+new_good
    seen=set()
    for r in expanded:
        key=(int(r["frame"]),hkl(r,"A"))
        require(key not in seen,"Duplicated observation in expanded dataset.")
        seen.add(key)
    base_by_frame=Counter(r["filename"] for r in base_good)
    frame_rows=[]
    for i,f in enumerate(frames,1):
        name=f["frame"];rr=new_by_frame[name]
        n=sum(good_intensity(r) for r in rr)
        frame_rows.append(dict(frame=i,filename=name,benchmark_status=bench[name]["benchmark_status"],
                               baseline_usable=base_by_frame[name],rescued_matched=len(rr),
                               paired_geometry=paired_counts.get(name,0),
                               new_measured=sum(r["intensity_counts"] is not None for r in rr),
                               new_usable=n,total_usable=base_by_frame[name]+n))
    st0=stats(base_good,"A");st1=stats(expanded,"A")
    summary=dict(total_frames=len(frames),baseline_geometric_candidates=base_count,
                 supported_rescue_frames=len(selected),baseline_frames_with_usable_intensities=st0["frames"],
                 new_frames_with_usable_intensities=len({r["filename"] for r in new_good}),
                 expanded_frames_with_usable_intensities=st1["frames"],
                 baseline_quality_observations=len(base_good),new_candidate_observations=len(new_rows),
                 new_paired_geometry_observations=sum(paired_counts.values()),
                 new_measured_observations=sum(r["intensity_counts"] is not None for r in new_rows),
                 new_quality_observations=len(new_good),expanded_quality_observations=len(expanded),
                 observation_gain_pct=100*len(new_good)/len(base_good) if base_good else None,
                 baseline_unique_local_A=st0["unique_local_hkl"],
                 expanded_unique_local_A=st1["unique_local_hkl"],
                 baseline_unique_local_B=stats(base_good,"B")["unique_local_hkl"],
                 expanded_unique_local_B=stats(expanded,"B")["unique_local_hkl"],
                 extra_local_A_labels=st1["unique_local_hkl"]-st0["unique_local_hkl"],
                 rescue_flags=dict(Counter(flag for r in new_rows for flag in r["flags"].split(";"))),
                 synthetic_aperture_test=test,warning=WARN)
    out=b/"step18";out.mkdir(exist_ok=True)
    fields=exp.OF+["origin","heldout","error_A_px","error_B_px"]
    for prefix,data in [("expanded",expanded),("rescued",new_good)]:
        for branch in "AB":
            rr=[dict(exp.obs(r,branch),**{k:r[k] for k in fields[len(exp.OF):]}) for r in data]
            name=f"{prefix}_local_{branch}_unmerged"
            table(out/(name+".csv"),rr,fields);exp.ascii_hkl(out/(name+".hkl"),rr)
    audit=baseline+new_rows
    audit_fields=list(dict.fromkeys(k for r in audit for k in r))
    if not audit_fields:audit_fields=["frame","filename","source","spot_id","usable","flags"]
    table(out/"expanded_observation_audit.csv",audit,audit_fields)
    table(out/"frame_export_audit.csv",frame_rows,list(frame_rows[0]))
    dump(out/"expanded_summary.json",summary)
    dump(out/"manifest.json",dict(version="1.0",raw_sha256=raw_hash,
        inputs={**m17["inputs"],**{v:sha(b/v) for v in paths14.values()},
            **{v:sha(b/v) for v in ["step17/manifest.json","step17/frame_benchmark.csv",
                  "step17/benchmark_summary.json","step14/manifest.json","step14/hkl_export_summary.json",
                  "step14/local_A_unmerged.csv","step14/local_B_unmerged.csv","spots.csv"]}},
        code_sha256={x:sha(HERE/x) for x in ["13_intensity_integration.py","14_hkl_export.py","03_geometric_indexing.py"]},
        step13_radius=settings13["radius"],step13_saturation=settings13.get("saturation")))
    atomic(out/"README.txt","""ED-Refine Step 18 — CONDITIONAL EXPANDED HKL EXPORT

Free-format whitespace HKL columns: h k l I sigma_bg. No header/terminator. Not SHELX fixed-width.
Expanded: unchanged Step 14 quality-passing observations plus quality-passing new Step 17 rescues.
Rescued: new observations only. Empty files mean no eligible new reflections.
Each local A/B file describes the same measured observations, with alternative labels.
Use paired audit for frame-level provenance. Do not combine A/B as distinct observations.
Geometry gate: only matched A observations also passing the stored B gate are integrated.
Same raw TIFF aperture method/settings and quality flags as Step 13.
Distinct HKL label counts are diagnostic, not crystallographic completeness.
"""+WARN+"\n")
    atomic(out/"expanded_report.html",report(summary,frame_rows))
    print(json.dumps(summary,indent=2),flush=True)
    if not a.no_sound:integ.sound("success" if new_good else "warning")

if __name__=="__main__":
    main()
