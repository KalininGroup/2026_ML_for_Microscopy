"""Construct the common eligible survey population."""

import numpy as np
from scipy.cluster.vq import ClusterError, kmeans2
from adapter import clean_quadrants
SEED = 22031

CHANNELS = ("cu", "zn", "se", "ne", "nw", "qse", "sw")

FEATURES = ("cu", "zn", "cu_excess", "relief", "se")

COORDINATES = "zero-based-x-right-y-down-pixel-centers"

MIN_COVERAGE = .80

GATES = {"cu":.20, "cu_excess":.30, "relief":.12}

def interval_scale(values):
    values=np.asarray(values,dtype=float)
    if not values.size:
        return values
    lo,centre,hi=np.percentile(values,(10,50,90))
    if hi==lo:
        return np.zeros_like(values)
    return np.clip((values-centre)/(hi-lo),-1.5,1.5)

def fit_clusters(matrix):
    unique=np.unique(matrix,axis=0)
    count=min(5,len(unique))
    # Fixed initialization and lexicographic IDs across runs.
    for count in range(count,1,-1):
        try:
            centres,labels=kmeans2(matrix,count,iter=40,minit="++",seed=SEED,missing="raise")
            break
        except ClusterError:
            continue
    else:
        return np.mean(matrix,axis=0,keepdims=True),np.zeros(len(matrix),dtype=int)
    order=np.lexsort(tuple(centres[:,i] for i in reversed(range(centres.shape[1]))))
    inverse=np.argsort(order)
    return centres[order],inverse[labels]

def gated_reason(values, prefix):
    return [f"{prefix}: {name} below {threshold:.2f}" for name,threshold in GATES.items()
            if values[name]<threshold]

def plan_survey(inputs, pitch, tile):
    if not set(CHANNELS)<=inputs.keys() or not inputs.keys()<=set(CHANNELS)|{"survey_support"}:
        raise ValueError("Survey-only array roles required")
    cu,zn,se=[inputs[k] for k in ("cu","zn","se")]
    height=clean_quadrants(dict(ne=inputs["ne"],nw=inputs["nw"],se=inputs["qse"],sw=inputs["sw"]))
    support=np.isfinite(cu)&np.isfinite(zn)&np.isfinite(se)&np.isfinite(height)
    if "survey_support" in inputs:
        support &= inputs["survey_support"]
    records=[]
    for y0 in range(0,cu.shape[0],tile):
        for x0 in range(0,cu.shape[1],tile):
            y1,x1=min(y0+tile,cu.shape[0]),min(x0+tile,cu.shape[1])
            region=np.s_[y0:y1,x0:x1]
            good=support[region]
            y,x=(y0+y1-1)/2,(x0+x1-1)/2
            row=dict(tile=len(records)+1,x=x,y=y,x0=x0,x1=x1,y0=y0,y1=y1,
                     coverage=float(good.mean()),cluster=None,score=None,submission_state="reject",reason="",
                     width_um=float((x1-x0)*pitch[0]),height_um=float((y1-y0)*pitch[1]))
            if y1-y0<tile or x1-x0<tile:
                row["reason"]="edge tile smaller than the common measurement footprint"
            elif good.mean()<MIN_COVERAGE:
                row["reason"]="insufficient pre-known joint survey support"
            else:
                row["raw"]=[float(np.median(a[region][good])) for a in (cu,zn,se)]
                row["raw"].append(float(np.subtract(*np.percentile(height[region][good],(75,25)))))
            records.append(row)
    eligible=[r for r in records if "raw" in r]
    centres=[]
    if eligible:
        cu_z,zn_z,se_z,relief=map(interval_scale,np.asarray([r["raw"] for r in eligible]).T)
        excess=cu_z-zn_z
        matrix=np.column_stack((cu_z,zn_z,excess,relief,se_z))
        centroids,labels=fit_clusters(matrix)
        centres=[dict(cluster=i,tiles=int(np.sum(labels==i)),**dict(zip(FEATURES,map(float,c))))
                 for i,c in enumerate(centroids)]
        for r,vector,i in zip(eligible,matrix,labels):
            raw = r.pop("raw")
            r.update(dict(zip(("median_cu_au","median_zn_au","median_se_au","quadrant_height_iqr_proxy"),raw)))
            vals=dict(zip(FEATURES,map(float,vector)))
            local=gated_reason(vals,"tile")
            cluster=gated_reason(centres[i],"cluster centre")
            r.update(cluster=int(i),**vals,reason="; ".join(local+cluster))
            if not r["reason"]:
                r["submission_state"]="eligible"
                r["score"]=float(.5*vals["cu_excess"]+.25*vals["cu"]+.25*vals["relief"])
            elif vals["se"]>=.25 and local:
                r["reason"]+="; SE bright, chemistry or morphology evidence remains insufficient"
    ranked=sorted((r for r in eligible if r["submission_state"]=="eligible"),key=lambda r:(-r["score"],r["tile"]))
    selected=ranked[:3]
    for r in ranked[3:]:
        r.update(submission_state="eligible-unselected",reason="three-measurement budget exhausted")
    for i,r in enumerate(selected,1):
        r.update(submission_state="selected", rank=i,reason="Cu level, Cu-versus-Zn and relief supported locally and by cluster",
                 measurement="Square AFM height raster; report plane-leveled areal RMS Sq in um, trace and retrace separately",
                 prerequisite="Verify common SE/BSD/EDS/AFM fiducials and contact suitability; retain declared raster box, "
                              "or abstain if it cannot be acquired. No replacement after lock.",
                 fast_axis="x",slow_axis="y")
    return dict(query="cu-relief",seed=SEED,coordinates=COORDINATES,budget=3,
                eligible_tiles=len(eligible),total_tiles=len(records),filled_slots=len(selected),
                survey_covered_fraction=float(support.mean()),coverage_gate=MIN_COVERAGE,
                gates=GATES,cluster_centres=centres,selected=selected,tiles=records,
                scope="survey-only relative contrasts and uncalibrated quadrant relief; not elemental fractions or phase labels")

