"""Research-only paired centre-refinement benchmark; never changes production.

Default: 60 synthetic [110]-zone spot patterns, independent random parameters,
bright direct beam, one calibration. Models are toy kinematic approximations,
not experimental TEM. Run with --beam blocked as a separate stress test.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import wilcoxon

REFERENCES = {"au":4.078,"si":5.431,"sto":3.905}

def allowed(material,h,k,l):
    if material in ("au","si") and not (h%2==k%2==l%2):
        return False
    return not (material=="si" and h%2==0 and (h+k+l)%4!=0)

def simulate(material,a_true,center,rotation,rng,size,cal,dose,beam_visible=True):
    yy,xx=np.indices((size,size),dtype=float)
    cy,cx=center
    img=np.full((size,size),.06)
    if beam_visible:
        img+=4*np.exp(-((yy-cy)**2+(xx-cx)**2)/(2*3**2))
    c,s=np.cos(rotation),np.sin(rotation)
    n=int(np.ceil(size*cal*a_true))+1
    for m in range(-n,n+1):
        for l in range(-n,n+1):
            if (m==0 and l==0) or not allowed(material,m,-m,l):continue
            u,v=np.sqrt(2)*m/a_true,l/a_true
            x=cx+(c*u-s*v)/cal;y=cy+(s*u+c*v)/cal
            if not (-10<=x<size+10 and -10<=y<size+10):continue
            amplitude=np.exp(-(np.hypot(u,v)/.45)**2)
            img+=amplitude*np.exp(-((yy-y)**2+(xx-x)**2)/(2*2**2))
    return rng.poisson(img*dose).astype(float)

def estimate_center(pattern,coords,cal,pair_tol_px=2.0):
    """Research candidate: guarded direct-beam centroid, then mutual opposite spots.

    A direct beam must be sufficiently strong within the geometric-centre
    search window. A missing/unresolved beam falls back, not a guessed update.
    Bright-beam and pair thresholds are heuristic and not calibrated on experiments.
    """
    p=np.asarray(pattern,dtype=float)
    c0=(np.array(p.shape)-1)/2
    yy,xx=np.indices(p.shape,dtype=float)
    radius=np.hypot(yy-c0[0],xx-c0[1])
    search=radius*cal<.19
    if not search.any():return c0,0,"geometric:no-search"
    smooth=gaussian_filter(p,2.0)
    values=smooth[search]; baseline=float(np.median(values))
    mad=1.4826*float(np.median(np.abs(values-baseline)))
    smasked=np.where(search,smooth,-np.inf)
    peak=np.array(np.unravel_index(np.argmax(smasked),p.shape))
    signal=float(smooth[tuple(peak)]-baseline)
    # Reject near-edge peak or noise-only maximum. These are provisional safeguards.
    noise=max(mad,np.sqrt(max(baseline,0))/4,1e-10)
    if signal<8*noise or np.linalg.norm(peak-c0)+4>=.19/cal:
        return c0,0,"geometric:beam-unresolved"
    radius_peak=np.hypot(yy-peak[0],xx-peak[1])
    w=np.maximum(smooth-baseline-.5*signal,0)*(radius_peak<=6)*search
    if w.sum()<=0:return c0,0,"geometric:beam-unresolved"
    beam=np.array([(yy*w).sum(),(xx*w).sum()])/w.sum()
    coords=np.asarray(coords,dtype=float).reshape(-1,2)
    if len(coords)<2:return beam,0,"beam"
    d=np.linalg.norm(coords[:,None,:]+coords[None,:,:]-2*beam,axis=2)
    np.fill_diagonal(d,np.inf)
    nearest=d.argmin(axis=1)
    mid=[]
    for i,j in enumerate(nearest):
        if j>i and nearest[j]==i and d[i,j]<=pair_tol_px:
            mid.append((coords[i]+coords[j])/2)
    if len(mid)>=2:
        center=np.median(mid,axis=0)
        if np.linalg.norm(center-beam)<=pair_tol_px/2:
            return center,len(mid),"beam+pairs"
    return beam,len(mid),"beam"

def fit(q,weights,cal,diff):
    if len(q)==0 or not np.isfinite(q).all() or np.any(q<=0):
        raise ValueError("No usable reciprocal radii")
    matches={m:diff.material_match(q,weights,m,cal) for m in diff.REFERENCE}
    material=max(matches,key=lambda m:matches[m][1])
    a0=diff.REFERENCE[material];shells=diff.REFLECTIONS[material]
    index=np.abs(q[:,None]-shells[None,:]/a0).argmin(axis=1)
    each=shells[index]/q
    valid=(np.abs(each/a0-1)<.025)&(weights>=.15*weights.max())
    a=diff.weighted_median(each[valid],weights[valid]*q[valid]**2) if valid.any() else matches[material][0]
    return material,float(a),int(valid.sum())

def run_case(material,shift,rep,index,args,diff):
    rng=np.random.default_rng([args.seed,index])
    a=REFERENCES[material]*(1+rng.uniform(-.005,.005))
    direction=rng.uniform(0,2*np.pi); rotation=rng.uniform(0,np.pi)
    c0=(args.size-1)/2
    center=np.array([c0+shift*np.sin(direction),c0+shift*np.cos(direction)])
    pattern=simulate(material,a,center,rotation,rng,args.size,args.cal,args.dose,args.beam=="visible")
    row=dict(material=material,shift_px=shift,rep=rep,true_a_A=a,usable_A=False,usable_B=False,
             rel_err_A=np.nan,rel_err_B=np.nan,center_error_A_px=float(shift),
             center_error_B_px=np.nan,center_method="",center_pairs=0,note="")
    try:
        q,w,coords=diff.extract_diffraction_features(pattern,args.cal)
        old=fit(q,w,args.cal,diff)
        ref=diff.analyse_diffraction(pattern,args.cal)
        if old[0]!=ref["specimen"] or not np.isclose(old[1],ref["a_A"],rtol=1e-10,atol=1e-10):
            raise RuntimeError("Benchmark fit differs from production. Stop comparisons.")
    except (ValueError,ArithmeticError,IndexError) as exc:
        row["note"]=f"Baseline detection or fit failed: {type(exc).__name__}"
        return row
    row.update(specimen_A=old[0],a_A=old[1],indexed_A=old[2],usable_A=old[0]==material and np.isfinite(old[1]) and old[2]>=3)
    if row["usable_A"]:row["rel_err_A"]=abs(old[1]/a-1)
    est,pairs,how=estimate_center(pattern,coords,args.cal)
    row.update(center_error_B_px=float(np.linalg.norm(est-center)),center_method=how,center_pairs=pairs)
    try:
        new=fit(np.linalg.norm(coords-est,axis=1)*args.cal,w,args.cal,diff)
    except (ValueError,ArithmeticError,IndexError) as exc:
        row["note"]=f"Candidate failed: {type(exc).__name__}";return row
    row.update(specimen_B=new[0],a_B=new[1],indexed_B=new[2],usable_B=new[0]==material and np.isfinite(new[1]) and new[2]>=3)
    if row["usable_B"]:row["rel_err_B"]=abs(new[1]/a-1)
    return row

def summarize(g):
    paired=g.loc[g.usable_A & g.usable_B]
    return dict(n=len(g),usable_A=int(g.usable_A.sum()),usable_B=int(g.usable_B.sum()),
        lost_usable=int((g.usable_A&~g.usable_B).sum()),paired_correct=len(paired),
        paired_median_A=float(paired.rel_err_A.median()),paired_median_B=float(paired.rel_err_B.median()),
        median_center_error_A_px=float(g.center_error_A_px.median()),
        median_center_error_B_px=float(g.center_error_B_px.median()))

def not_worse(r,margin=1e-4,min_pairs=3):
    # Compare errors only on common usable cases, separately track lost cases.
    return r["lost_usable"]==0 and r["usable_B"]>=r["usable_A"] and r["paired_correct"]>=min_pairs and r["paired_median_B"]<=r["paired_median_A"]+margin

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size",type=int,default=256);p.add_argument("--cal",type=float,default=.00856654)
    p.add_argument("--dose",type=float,default=1000);p.add_argument("--shifts",type=float,nargs="+",default=[0,2,5,8])
    p.add_argument("--reps",type=int,default=5);p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--beam",choices=["visible","blocked"],default="visible")
    p.add_argument("--margin",type=float,default=1e-4);p.add_argument("--out-dir",type=Path,default=Path("center_benchmark"))
    args=p.parse_args()
    if args.size<64 or args.cal<=0 or args.dose<=0 or args.reps<1 or args.margin<0 or min(args.shifts)<0:p.error("Invalid settings")
    import diffraction as diff  # actual project detector; no substitute in the test
    rows=[]
    for m in REFERENCES:
        for shift in args.shifts:
            for rep in range(args.reps):
                rows.append(run_case(m,shift,rep,len(rows),args,diff))
    data=pd.DataFrame(rows)
    by_shift=pd.DataFrame([{"shift_px":k,**summarize(g)} for k,g in data.groupby("shift_px")])
    by_cell=pd.DataFrame([{"material":k[0],"shift_px":k[1],**summarize(g)} for k,g in data.groupby(["material","shift_px"])])
    centered=summarize(data[data.shift_px==0])
    shifted=data[data.shift_px>0]
    pool=summarize(shifted);paired=shifted[shifted.usable_A&shifted.usable_B]
    pval=1.
    if len(paired)>=6 and not np.allclose(paired.rel_err_A,paired.rel_err_B,rtol=0,atol=1e-12):
        try:pval=float(wilcoxon(paired.rel_err_B,paired.rel_err_A,alternative="less").pvalue)
        except ValueError:pass
    c1=bool(not_worse(centered,args.margin,min_pairs=3))
    c2=bool(not_worse(pool,args.margin,min_pairs=6) and pool["paired_median_B"]<pool["paired_median_A"] and pval<.05)
    c3=bool(all(not_worse(r,args.margin) for r in by_cell.to_dict("records")))
    verdict=dict(no_harm_when_centered=c1,benefit_when_shifted=c2,no_cell_worse=c3,
        paired_wilcoxon_p_shifted=pval,meets_toy_benchmark_gate=c1 and c2 and c3,
        production_refinement_enabled=False,settings={**vars(args),"out_dir":str(args.out_dir)},
        scope="Toy simulation with known [110] zone, exact calibration and assumed cubic symmetry. A pass only motivates a broader benchmark.")
    args.out_dir.mkdir(exist_ok=True,parents=True)
    data.to_csv(args.out_dir/"per_pattern.csv",index=False)
    by_shift.to_csv(args.out_dir/"by_shift.csv",index=False)
    by_cell.to_csv(args.out_dir/"by_material_and_shift.csv",index=False)
    (args.out_dir/"verdict.json").write_text(json.dumps(verdict,indent=2),encoding="utf-8")
    print(by_shift.to_string(index=False));print(json.dumps(verdict,indent=2))

if __name__=="__main__":main()
