#!/usr/bin/env python3
"""Turn a supported measurement request into a provisional human-review plan."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
from afmflow.request_planner import SURVEY_KEYS, REQUESTS, plan, reveal_plan


def load(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw(r,survey,out,request):
    fig,ax=plt.subplots(1,3,figsize=(14,5.1),layout="constrained")
    covered=r["coverage"]
    p=np.where(covered,survey["survey_oof_score"],np.nan)
    b=r["relief_rank"]
    o=np.where(covered & np.isfinite(survey["survey_oof_score"]) & (survey["survey_fold"]>=0),survey["survey_outside_train_range"].astype(float),np.nan)
    for a,z,t,cmap,cbar in zip(ax,(p,b,o),("OOF Cu-higher score","BSD relief proxy percentile","Outside training range"),
                               ("viridis","magma","ood"),("Uncalibrated score","Relative percentile","Training range")):
        if cmap=="ood":
            palette=ListedColormap(["#e1f0eb","#990026"]).with_extremes(bad="#a7a7a7")
            im=a.imshow(z,origin="upper",cmap=palette,vmin=-.5,vmax=1.5,interpolation="nearest")
            cb=fig.colorbar(im,ax=a,shrink=.73,ticks=[0,1])
            cb.ax.set_yticklabels(["Within","Outside"])
        else:
            palette=plt.get_cmap(cmap).with_extremes(bad="#a7a7a7")
            im=a.imshow(z,origin="upper",cmap=palette,vmin=0,vmax=1,interpolation="nearest")
            fig.colorbar(im,ax=a,shrink=.73,label=cbar)
        a.set(title=t,xlabel="EDS x pixel",ylabel="EDS y pixel")
        for q in r["plan"].to_dict("records"):
            x,y=q["x_eds_pixel"],q["y_eds_pixel"]
            color="#00e0d3" if q["category"]=="target hypothesis" else "#ff6d00"
            a.add_patch(Circle((x,y),q["radius_pixels"],fill=False,color=color,lw=2))
            a.text(x+q["radius_pixels"],y,str(q["priority"]),color=color,weight="bold",fontsize=10,
                   bbox=dict(facecolor="#252525",alpha=.85,edgecolor="none",pad=1.5))
    handles=[Line2D([0],[0],color="#00a99e",lw=3,label="Target hypothesis (confirm first)"),
             Line2D([0],[0],color="#f06c00",lw=3,label="Diagnostic exploration (review evidence)")]
    ax[-1].legend(handles=handles,loc="lower center",fontsize=8)
    fig.suptitle("PIGEON | REQUEST-DRIVEN MEASUREMENT PREVIEW\n"+request+"\nPROVISIONAL registration • grey = unavailable • EDS pixels only • no instrument commands")
    fig.savefig(out,dpi=180)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True,help="Directory from run_brass_preview.py")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--request",default="cu_with_relief",help="Supported request ID or documented phrase")
    p.add_argument("--budget",type=int,default=5,help="Maximum distinct ROI visits; not instrument time")
    p.add_argument("--exploration",type=int,default=2)
    p.add_argument("--radius",type=int,default=3)
    p.add_argument("--min-separation",type=int,default=8)
    p.add_argument("--chemistry-gate",type=float,default=.5)
    p.add_argument("--relief-gate",type=float,default=.75)
    p.add_argument("--max-outside-fraction",type=float,default=0.)
    p.add_argument("--reveal",action="store_true",help="After plan is saved, audit against provisional measured data without changing it")
    a=p.parse_args()
    base=a.run
    path=base/"ml04/ml_features_04.npz"
    mpath=base/"ml04/ml_metadata_04.json"
    meta=json.loads(mpath.read_text())
    if meta["sample"]!="Brass" or meta["axis_order"]!=["y_pixel","x_pixel"]:
        raise ValueError("This request adapter is only validated for the brass EDS pixel grid")
    # Whitelist only: no measured EDS or AFM arrays are loaded during ranking.
    with np.load(path,allow_pickle=False) as z:
        survey={k:z[k] for k in SURVEY_KEYS}
    r=plan(survey,a.request,budget=a.budget,exploration=a.exploration,radius=a.radius,
           min_separation=a.min_separation,chemistry_gate=a.chemistry_gate,relief_gate=a.relief_gate,
           max_outside_fraction=a.max_outside_fraction)
    if a.reveal and r["goal"]!="cu_with_relief":
        p.error("--reveal currently supports only the joint chemistry-and-relief endpoint")
    a.out.mkdir(parents=True,exist_ok=False)
    pp=a.out/"request_plan.csv"
    r["plan"].to_csv(pp,index=False)
    r["pool"].to_csv(a.out/"survey_candidate_audit.csv",index=False)
    results=dict(status="HUMAN REVIEW ONLY; provisional registration; no stage moves",
                 goal=r["goal"],request=a.request,requested_budget=a.budget,unfilled=r["unfilled"],
                 target_hypotheses=int((r["plan"].category=="target hypothesis").sum()),
                 diagnostic_exploration=int((r["plan"].category=="diagnostic exploration").sum()),
                 eligible_centers=int(r["eligible"].sum()),survey_cells=int(r["coverage"].sum()),
                 predictor_keys=list(SURVEY_KEYS),stage_unit=meta["stage_unit"],
                 policy=dict(radius=a.radius,min_separation=a.min_separation,min_coverage=.8,
                             chemistry_gate=a.chemistry_gate,relief_gate=a.relief_gate,
                             max_outside_fraction=a.max_outside_fraction,reserved_exploration=a.exploration),
                 input_sha256={str(k):digest(k) for k in (path,mpath)},
                 frozen_plan_sha256=digest(pp),
                 notes=["Preliminary design gates, not validated probabilities.",
                        "ROI medians reduce reliance on single extreme score pixels.",
                        "Out-of-training-range is a simple marginal-feature check, not a full OOD detector.",
                        "Full survey coverage only; no acquired EDS labels, AFM heights or AFM coverage used for selection.",
                        "Existing survey scores trained with same-specimen spatial OOF and globally derived GMM labels.",
                        "Cu-higher EDS signal is not calibrated concentration; BSD proxy is not AFM roughness.",
                        "Five ROI visits do not mean five instrument acquisitions or a fixed runtime/dose.",
                        "Designed after observing prior benchmark; no independent performance claim."])
    (a.out/"request_manifest.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    draw(r,survey,a.out/"request_plan.png",a.request)
    print(json.dumps(results,indent=2))
    print(r["plan"][["priority","category","x_eds_pixel","y_eds_pixel","oof_cu_score_roi_median",
                     "bsd_relief_percentile_roi_median","outside_training_fraction","first_measurement"]].to_string(index=False))
    if a.reveal:
        sources=[base/"afm_on_eds_saved/afm_on_eds_grid.npz",base/"afm_on_eds_offset/afm_on_eds_grid.npz"]
        metas=[json.loads(x.with_suffix(".json").read_text()) for x in sources]
        if any(m["field"]!="brass" or m["height_unit"]!="um" or "provisional" not in m["registration_status"].lower() for m in metas):
            raise ValueError("Expected identified provisional brass height grids in um")
        if not np.allclose(metas[0]["afm_offset_um"],[0,0]) or np.allclose(metas[1]["afm_offset_um"],[0,0]):
            raise ValueError("Expected distinct saved and proposed alignment")
        # Reload saved plan, not a mutable ranking. Evaluate without changing selection.
        import pandas as pd
        audit=reveal_plan(pd.read_csv(pp),load(path),load(sources[0]),load(sources[1]))
        audit.to_csv(a.out/"retrospective_reveal.csv",index=False)
        audit_meta=dict(status="PROVISIONAL retrospective audit on previously inspected specimen",
                        plan_sha256=digest(pp),evaluated=int(audit.evaluable.sum()),
                        untested=int((~audit.evaluable).sum()),input_sha256={str(k):digest(k) for k in sources},
                        endpoint="Same chemistry and 31.45 nm height-range screen as measurement benchmark; no AFM/EDS coverage used to select",
                        caution="Not matched to the prior benchmark's common eligible area; do not compare hit counts directly.")
        if audit_meta["plan_sha256"]!=results["frozen_plan_sha256"]:
            raise RuntimeError("Plan changed between selection and reveal")
        (a.out/"reveal_manifest.json").write_text(json.dumps(audit_meta,indent=2))
        print("\nRetrospective audit (not a validation of tuned policy):")
        print(audit.to_string(index=False))
    print("Saved:",a.out)


if __name__=="__main__":
    main()
