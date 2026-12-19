"""Read-only consistency checks of a trusted, completed Study 15 folder.

No forward model or experiment inputs are loaded. This audit checks the
manifest, clocks, modal arithmetic, decision logic and retained maps. It is
not an independent instrument test or a complete replay of the forward model.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def close(a,b,name,tol=2.e-8):
    a,b=np.asarray(a),np.asarray(b)
    require(a.shape==b.shape and np.allclose(a,b,rtol=1.e-10,atol=tol),name)


def checked(root):
    records={}
    for line in (root/"repeat.sha256").read_text(encoding="ascii").splitlines():
        h,n=line.split("  ",1)
        p=root/n
        require(n not in records and not p.is_symlink() and p.is_file()
                and p.resolve().is_relative_to(root), "Invalid saved file "+n)
        require(hashlib.sha256(p.read_bytes()).hexdigest()==h,"Changed saved file "+n)
        records[n]=h
    expected={"summary.json"}|{c+"/"+n for c in ("A","B") for n in ("waits.csv","modes.csv","selected.npz")}
    require(expected<=set(records),"Missing mandatory result files")
    summary=json.loads((root/"summary.json").read_text())
    orig=summary["original_figures"]
    if orig["available"]:
        require(len(orig["sha256"])==16,"Incomplete original drawings")
        for name,h in orig["sha256"].items():
            require(records.get("original/"+name)==h,"Changed figure manifest")
    return summary


def columns(path):
    with path.open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    return {k:np.asarray([float(row[k]) for row in rows]) for k in rows[0]
            if k!="weighted_direction_cosine"}


def check_case(root,case):
    q=case["programme"]
    folder=root/q
    data=columns(folder/"waits.csv")
    modes=columns(folder/"modes.csv")
    w=np.arange(3601)
    close(data["wait_s"],w,"wait clock")
    close(data["pair_wall_s"],w+512,"wall charge")
    close(data["total_ambient_before_restart_s"],w+(72 if q=="A" else 24),"built-in zero tail")
    close(data["first_repeat_exposure_s"],256+w+96+1.05/(2*128),"absolute exposure")
    peak=data["peak_3d_nm"]
    close(peak**2,sum(data["delta_"+k+"_at_peak_nm"]**2 for k in "xyz"),"XYZ peak norm")
    close(data["rms_3d_nm"]**2,sum(data["rms_"+k+"_nm"]**2 for k in "xyz"),"XYZ RMS norm")
    require(np.all(peak>=data["rms_3d_nm"]-1e-10),"Peak smaller than RMS")
    require(np.all(data["max_abs_image_change_nm"]>=data["rms_image_change_nm"]-1e-10),
            "Image bound")
    temp=np.max(np.abs([data[k+"_relative_K"] for k in ("SW","SE","NW","NE")]),axis=0)
    close(temp*case["uniform_gain_nm_per_K"],data["uniform_proxy_nm"],"static corners")
    close(temp*case["uniform_exposure_gain_nm_per_K"],data["uniform_forecast_nm"],"clock corners")
    lam=modes["rate_per_s"]
    require(lam.shape==(40,) and np.all(lam>0) and np.all(np.diff(lam)>=0),"Unordered modes")
    start=np.column_stack([modes[k+"_at_256_nm"] for k in "xyz"])
    close(start.sum(axis=0),case["end_state_xyz_nm"],"thermal endpoint")
    first=np.column_stack([modes[k+"_first_immediate_nm"] for k in "xyz"])
    close(np.exp(-lam[:,None]*case["first_exposure_s"])*start,first,"first pixel modal transfer")
    terms=np.exp(-np.arange(3602)[:,None,None]*lam[None,:,None])*first[None,:,:]
    abel=np.linalg.norm(terms.cumsum(axis=1),axis=2).max(axis=1)
    close(abel[:-1],data["abel_nm"],"prefix envelope")
    close(abel[-1],case["beyond_grid_abel_nm"],"post-grid envelope")
    close(np.linalg.norm(terms[:-1],axis=2).sum(axis=1),data["triangle_nm"],"norm sum")
    require(np.all(np.linalg.norm(terms[:-1].sum(axis=1),axis=1)<=peak+1.e-8),"First pixel exceeds peak")
    require(np.all(peak<=abel[:-1]+1.e-8),"Invalid upper bound")
    require([d["tolerance_nm"] for d in case["decisions"]]==[.2,1.,2.],"Tolerance list")
    for d in case["decisions"]:
        level=d["tolerance_nm"]
        bad=np.flatnonzero(peak>level)
        stable=int(bad[-1]+1) if bad.size else 0
        if stable>3600 or abel[-1]>level:
            stable=None
        require(d["stable_wait_s"]==stable and d["decisions"]["stable"]["wait_s"]==stable,
                "Stable integer wait")
        for key,col in (("first_acceptable","peak_3d_nm"),("four_corners","uniform_proxy_nm"),
                        ("four_corners_exposure_clock","uniform_forecast_nm"),
                        ("triangle","triangle_nm"),("abel","abel_nm")):
            report=d["decisions"][key]
            passed=data[col]<=level
            ix=np.flatnonzero(passed)
            target=int(ix[0]) if ix.size else None
            require(report["wait_s"]==target,"Wrong first crossing for "+key)
            if target is not None:
                close(report["actual_peak_nm"],peak[target],"Actual at crossing")
            if key!="first_acceptable":
                require(report["premature_grid_points"]==int(np.sum(passed & (peak>level))),
                        "False launches")
    with np.load(folder/"selected.npz",allow_pickle=False) as x:
        sel=x["waits_s"]
        close(sel,case["saved_waits_s"],"Retained waits")
        require(0 in sel and len(sel)<=7,"Missing immediate repeat or excessive retention")
        r,c=np.indices((128,128))
        clock=x["pixel_time_s"]
        close(clock,96.+r*1.25+1.05*(c+.5)/128.,"Pixel clock")
        xyz=x["delta_motion_nm"]
        im=x["delta_image_nm"]
        require(xyz.shape==(len(sel),128,128,3) and im.shape==xyz.shape[:-1],"Map shapes")
        close(np.linalg.norm(xyz,axis=3).max(axis=(1,2)),peak[sel],"Saved peak")
        close(np.sqrt(np.mean(im**2,axis=(1,2))),data["rms_image_change_nm"][sel],"Image RMS")
        close(np.max(abs(im),axis=(1,2)),data["max_abs_image_change_nm"][sel],"Image peak")
        close(x["repeat_temperature_1Hz_K"]@x["sensitivity_nm_per_K"],
              x["repeat_path_1Hz_nm"],"Signed state-to-motion projection")
        sensor=x["repeat_sensor_1Hz_K"][:,0,:]-x["cold_sensor_1Hz_K"][0]
        close(sensor,np.column_stack([data[k+"_relative_K"][sel] for k in ("SW","SE","NW","NE")]),
              "Preserved thermometer memory")
    return {"programme":q,"waits":len(peak),"retained":len(sel),
            "primary_stable_wait_s":case["decisions"][1]["stable_wait_s"]}


def verify(root):
    root=Path(root).resolve(strict=True)
    summary=checked(root)
    require(set(summary["cases"])=={"A","B"},"Both programmes required")
    return [check_case(root,summary["cases"][q]) for q in ("A","B")]


if __name__=="__main__":
    if len(sys.argv)!=2:raise SystemExit("Provide one completed repeat folder")
    print(json.dumps(verify(sys.argv[1]),indent=2))
