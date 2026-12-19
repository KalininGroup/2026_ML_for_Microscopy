"""Brass request-to-measurement preview; deterministic, no instrument control.

The ranker is intentionally isolated from acquired EDS labels, AFM height, and
AFM coverage. Survey probabilities are already derived from a retrospective
same-specimen OOF model and must not be interpreted as calibrated confidence.
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd
from scipy.ndimage import convolve
from scipy.stats import rankdata

SURVEY_KEYS = ("survey_oof_score", "survey_fold", "survey_coverage",
               "survey_outside_train_range", "bsd_height_std")
REQUESTS = {
    "cu_with_relief": [
        "Find Cu-rich regions with notable surface relief and recommend where to measure roughness",
        "Find Cu-rich regions with significant surface relief",
    ],
    "cu_higher": ["Find Cu-rich regions", "Find Cu-higher contrast"],
    "relief": ["Find regions with significant surface relief", "Find high-relief regions"],
    "uncertain_chemistry": ["Find regions with uncertain chemistry", "Find ambiguous chemical contrast"],
}


def parse_request(request):
    """Match supported phrases or IDs exactly after benign normalization."""
    def norm(s):
        return re.sub(r"\s+", " ", s.strip().lower().replace("-", " ")).rstrip(".?!")
    value = norm(request)
    for key, phrases in REQUESTS.items():
        if value in {norm(key), *(norm(x) for x in phrases)}:
            return key
    raise ValueError(f"Unsupported request. Choose from {', '.join(REQUESTS)} or the documented phrases.")


def disk_offsets(radius):
    y, x = np.mgrid[-radius:radius+1, -radius:radius+1]
    disk = y*y+x*x <= radius*radius
    return np.column_stack((y[disk], x[disk]))


def roi_indices(y, x, offsets, shape):
    yy, xx = y+offsets[:,0], x+offsets[:,1]
    valid = (yy >= 0) & (xx >= 0) & (yy < shape[0]) & (xx < shape[1])
    return yy[valid], xx[valid]


def plan(survey, request="cu_with_relief", *, budget=5, exploration=2,
         radius=3, min_separation=8, min_coverage=.8,
         chemistry_gate=.5, relief_gate=.75, max_outside_fraction=0.):
    """Rank hypotheses then diagnostic ROIs, with hard separation and abstention.

    Gates are design parameters, not validated probabilities/significance levels.
    Missing/unsupported cells and apparent model extrapolation never promote a
    chemistry target. Diagnostic ROIs use available survey evidence only.
    """
    goal = parse_request(request)
    if not all(isinstance(n, (int, np.integer)) for n in (budget, exploration, radius, min_separation)):
        raise ValueError("Budget, exploration, radius and separation must be integers")
    if budget < 1 or not 0 <= exploration <= budget or radius < 1 or min_separation <= 2*radius:
        raise ValueError("Invalid budget, radius or separation")
    for v in (min_coverage, chemistry_gate, relief_gate, max_outside_fraction):
        if not np.isfinite(v) or not 0 <= v <= 1:
            raise ValueError("Invalid planner fraction")
    if min_coverage <= 0:
        raise ValueError("min_coverage must be positive")
    p = np.asarray(survey["survey_oof_score"],float)
    b = np.asarray(survey["bsd_height_std"],float)
    if p.ndim != 2 or not p.size or any(np.asarray(survey[k]).shape != p.shape for k in SURVEY_KEYS):
        raise ValueError("Expected matched two-dimensional survey arrays")
    if np.any((p[np.isfinite(p)] < 0) | (p[np.isfinite(p)] > 1)):
        raise ValueError("Invalid chemistry score")
    if np.any(b[np.isfinite(b)] < 0):
        raise ValueError("BSD relief variability cannot be negative")
    coverage = np.asarray(survey["survey_coverage"],bool)
    outside = np.asarray(survey["survey_outside_train_range"],bool)
    # OOF chemistry is mandatory for chemistry-linked requests, not for relief only.
    avail = coverage & np.isfinite(b)
    if goal != "relief":
        avail &= np.isfinite(p) & (survey["survey_fold"] >= 0)
    if not avail.any():
        raise ValueError("No survey support")
    proxy = np.full(p.shape,np.nan)
    proxy[avail] = rankdata(b[avail],method="average")/avail.sum()
    offsets = disk_offsets(radius)
    n = len(offsets)
    kernel = np.zeros((2*radius+1,2*radius+1),int)
    kernel[offsets[:,0]+radius,offsets[:,1]+radius] = 1
    cov = convolve(avail.astype(int),kernel,mode="constant",cval=0)/n
    eligible = avail & (cov >= min_coverage)
    if not eligible.any():
        raise ValueError("No eligible ROI centers")
    rows = []
    for y,x in np.argwhere(eligible):
        yy,xx = roi_indices(y,x,offsets,p.shape)
        mask = avail[yy,xx]
        yy,xx = yy[mask],xx[mask]
        pr = p[yy,xx]
        chem_present = np.isfinite(pr) & (survey["survey_fold"][yy,xx]>=0)
        # Report unavailable chemistry honestly for relief-only requests.
        cm = float(np.median(pr[chem_present])) if chem_present.any() else np.nan
        r = float(np.median(proxy[yy,xx]))
        o = float(outside[yy,xx][chem_present].mean()) if chem_present.any() else np.nan
        center_out = bool(outside[y,x]) if np.isfinite(p[y,x]) and survey["survey_fold"][y,x]>=0 else None
        support_ok = bool(chem_present.all() and center_out is False and o <= max_outside_fraction)
        chem_ok = bool(support_ok and cm >= chemistry_gate)
        relief_ok = bool(r >= relief_gate)
        target = {
            "cu_with_relief": chem_ok and relief_ok,
            "cu_higher": chem_ok,
            "relief": relief_ok,
            "uncertain_chemistry": False,
        }[goal]
        score = {"cu_with_relief": cm*r, "cu_higher": cm, "relief": r,
                 "uncertain_chemistry": 1-abs(2*cm-1)}[goal]
        # An extrapolating chemistry model is not used to rank diagnostic targets.
        # Rank unsupported/ambiguous targets by their diagnostic relevance and BSD contrast.
        ambiguity = 1-abs(2*cm-1) if np.isfinite(cm) else 0.
        if goal == "relief":
            diagnostic = r
        elif not support_ok:
            diagnostic = 1 + (o if np.isfinite(o) else 0.) if goal != "cu_with_relief" else 1 + r
        else:
            diagnostic = ambiguity * r if goal=="cu_with_relief" else ambiguity
        rows.append(dict(x_eds_pixel=int(x), y_eds_pixel=int(y), radius_pixels=int(radius),
                         survey_coverage=float(cov[y,x]), oof_cu_score_center=float(p[y,x]) if np.isfinite(p[y,x]) else np.nan,
                         oof_cu_score_roi_median=cm, bsd_relief_percentile_roi_median=r,
                         outside_training_fraction=o, outside_training_center=center_out,
                         chemistry_support_ok=support_ok, target_gate_pass=bool(target),
                         target_score=float(score), diagnostic_score=float(diagnostic)))
    pool = pd.DataFrame(rows)
    selected = []
    taken = []
    def add(order, limit, category):
        if limit<=0:
            return
        added=0
        for row in order.to_dict("records"):
            x,y=row["x_eds_pixel"],row["y_eds_pixel"]
            if any((x-u)**2+(y-v)**2<min_separation**2 for u,v in taken):
                continue
            taken.append((x,y))
            if category=="target hypothesis":
                reason = "ROI passes the heuristic request gates; not confirmed by measurement"
                first = "AFM topography" if goal=="relief" else "Local EDS map/spectra"
                follow = "AFM topography and native-scale roughness only if EDS supports the chemistry request" if goal=="cu_with_relief" else "No automatic follow-up"
            elif goal=="relief":
                reason = "Relief proxy exploration; BSD height is not calibrated AFM roughness"
                first = "AFM topography"
                follow = "Review measured relief"
            else:
                reason = "Chemistry extrapolation or incomplete model support; abstain from a chemical label" if not row["chemistry_support_ok"] else "Diagnostic or exploratory measurement; target not asserted"
                first = "Local EDS map/spectra"
                follow = "Consider AFM only after EDS and registration review" if goal=="cu_with_relief" else "Review signal and chemistry evidence"
            selected.append(dict(priority=len(selected)+1, category=category, **row,
                                 first_measurement=first, conditional_followup=follow,
                                 evidence_reason=reason, coordinate_status="unverified; EDS pixels only",
                                 execution_status="MANUAL REVIEW REQUIRED; NO STAGE COMMAND"))
            added+=1
            if added==limit:
                break
    if goal != "uncertain_chemistry":
        ranked = pool[pool.target_gate_pass].sort_values(
            ["target_score","y_eds_pixel","x_eds_pixel"],ascending=[False,True,True])
        add(ranked,budget-exploration,"target hypothesis")
    # Prefer candidates which failed the target gate; never silently upgrade them.
    diagnostic_order = pool[~pool.target_gate_pass].sort_values(
        ["diagnostic_score","y_eds_pixel","x_eds_pixel"],ascending=[False,True,True])
    add(diagnostic_order,budget-len(selected),"diagnostic exploration")
    # If there were too few diagnostic ROIs, fill only with explicitly gated hypotheses.
    if goal!="uncertain_chemistry" and len(selected)<budget:
        add(ranked,budget-len(selected),"target hypothesis")
    return dict(plan=pd.DataFrame(selected), pool=pool, eligible=eligible,
                coverage=avail, relief_rank=proxy, goal=goal,
                unfilled=budget-len(selected))


def reveal_plan(rows, ml, saved, offset, *, relief_threshold_nm=31.45, min_coverage=.8,
                min_assigned=.8, cu_fraction=.5):
    """Separate retrospective reveal; never used by plan()."""
    shape=np.asarray(ml["labels"]).shape
    if len(shape)!=2:
        raise ValueError("Expected 2D EDS labels")
    for g in (saved,offset):
        for k in ("height","valid","coverage"):
            if np.asarray(g[k]).shape!=shape:
                raise ValueError(f"Grid shape mismatch: {k}")
        for k in ("x_pixel","y_pixel","x_stage_sem_frame","y_stage_sem_frame"):
            if not np.array_equal(g[k], ml[k]):
                raise ValueError(f"Grid coordinate mismatch: {k}")
    for k in ("valid_mask","low_yield_mask","survey_coverage"):
        if np.asarray(ml[k]).shape!=shape:
            raise ValueError(f"EDS grid shape mismatch: {k}")
    common=(ml["valid_mask"].astype(bool) & ml["survey_coverage"].astype(bool) &
            np.isfinite(ml["survey_oof_score"]) & (ml["survey_fold"]>=0) & np.isfinite(ml["bsd_height_std"]) &
            saved["valid"].astype(bool) & offset["valid"].astype(bool) &
            np.isfinite(saved["height"]) & np.isfinite(offset["height"]))
    known=np.isin(ml["labels"],[0,1]) & ~ml["low_yield_mask"].astype(bool)
    result=[]
    for row in rows.to_dict("records"):
        y,x,r=int(row["y_eds_pixel"]),int(row["x_eds_pixel"]),int(row["radius_pixels"])
        offs=disk_offsets(r)
        yy,xx=roi_indices(y,x,offs,shape)
        mask=common[yy,xx]
        yy,xx=yy[mask],xx[mask]
        coverage=len(yy)/len(offs)
        resolved=False
        cu=af0=af1=np.nan
        assigned=np.nan
        if coverage>=min_coverage:
            k=known[yy,xx]
            assigned=float(k.mean())
            if k.any():
                cu=float((ml["labels"][yy[k],xx[k]]==1).mean())
            resolved=bool(assigned>=min_assigned)
            forname=[np.percentile(g["height"][yy,xx]*1000,[5,95]) for g in (saved,offset)]
            af0,af1=[float(b-a) for a,b in forname]
        eligible=coverage>=min_coverage
        result.append(dict(priority=int(row["priority"]),category=row["category"],x_eds_pixel=x,y_eds_pixel=y,
                           common_coverage=coverage,evaluable=bool(eligible),
                           assigned_fraction=assigned,chemistry_resolved=resolved if eligible else None,cu_higher_fraction_assigned=cu,
                           relief_saved_nm=af0,relief_offset_nm=af1,
                           joint_saved=bool(resolved and cu>=cu_fraction and af0>=relief_threshold_nm) if eligible else None,
                           joint_offset=bool(resolved and cu>=cu_fraction and af1>=relief_threshold_nm) if eligible else None,
                           joint_both=bool(resolved and cu>=cu_fraction and min(af0,af1)>=relief_threshold_nm) if eligible else None))
    return pd.DataFrame(result)
