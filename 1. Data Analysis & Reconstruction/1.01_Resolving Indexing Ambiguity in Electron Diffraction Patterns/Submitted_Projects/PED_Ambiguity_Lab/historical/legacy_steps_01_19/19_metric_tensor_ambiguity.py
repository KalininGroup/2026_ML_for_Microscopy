"""Step 19 — metric-only ambiguity test using a shared detector Gram matrix.

For g = B h, centered observed q = D P R g. On the observed reciprocal
subspace S (rank r), regression estimates M = D P R S. K = M M^T.
For rank 3 K = Q = D D^T; for rank 2 Q-K = vv^T (PSD rank <=1).
This eliminates each frame rotation analytically; no intensities in decisions.
Existing HKL correspondences remain conditional on upstream indexing.
"""
import argparse
import csv
import hashlib
import html
import io
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

T = np.array([[0,0,1],[0,-1,0],[1,0,0]],int)
I2 = np.eye(2)
WARN = ("Metric preferences are conditional on the paired upstream HKLs, the orthographic "
        "projection model, a shared linear detector transform and assumed centroid/error floors. "
        "Cross-fit calibration excludes the evaluated frame, but the previous indexing saw its "
        "spots; jackknife is a stability test, not independent experimental validation. "
        "Bootstrap/stress intervals and score thresholds are heuristic, not calibrated confidence "
        "levels. No atomic coordinates, space-group information, measured intensities or "
        "simulated intensities enter branch selection. Do not force unresolved frames. "
        "A successful structure solution or independent orientation reference is still needed.")
F = ["frame","filename","benchmark_status","prior_step12","status","reason","n_original",
     "rank","condition","linear_rms_px","metric_gap","metric_noise","gap_over_noise",
     "cost_A","cost_B","delta_B_minus_A","stress_delta_min","stress_delta_max",
     "jackknife_n","jackknife_agreement","fold","usable_I","exported_I"]

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def read(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def load(path):return json.loads(path.read_text(encoding="utf-8"))
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def atomic(path,text):
    tmp=path.with_suffix(path.suffix+".tmp");tmp.write_text(text,encoding="utf-8");os.replace(tmp,path)
def dump(path,obj):atomic(path,json.dumps(obj,indent=2,allow_nan=False))
def table(path,rows,fields):
    buf=io.StringIO(newline="");w=csv.DictWriter(buf,fieldnames=fields);w.writeheader();w.writerows(rows);atomic(path,buf.getvalue())
def key_h(h):return tuple(map(int,h))
def trans(h):return (h[2],-h[1],h[0])
def orbit(h):
    h=key_h(h);j=trans(h)
    return min(h,j,tuple(-x for x in h),tuple(-x for x in j))
def hkl(row,branch):return tuple(int(row[k+"_"+branch]) for k in "hkl")
def sound(kind):
    try:
        import winsound
        for v in ([1000,1500] if kind=="success" else [750,750]):winsound.Beep(v,220)
    except (ImportError,OSError,RuntimeError):pass

def one(h,q,sigma,B,cal):
    """Weighted free affine projection and conservative first-order K uncertainty."""
    g=h@B.T; w=1/np.square(sigma); sw=np.sqrt(w)
    gc=g-np.average(g,axis=0,weights=w)
    yc=q-np.average(q,axis=0,weights=w)
    _,s,vt=np.linalg.svd(gc*sw[:,None],full_matrices=False)
    rank=int(np.sum(s>s[0]*1e-9)) if len(s) and s[0]>0 else 0
    if rank<2 or len(h)<rank+3:return None
    cond=s[0]/s[rank-1]
    if cond>100:return None
    X=gc@vt[:rank].T; Xw=X*sw[:,None]
    M=np.linalg.lstsq(Xw,yc*sw[:,None],rcond=None)[0].T
    err=yc-X@M.T
    inflate=max(1.,float(np.sqrt(np.sum((err*sw[:,None])**2)/max(1,2*(len(h)-rank-1)))))
    cov=np.linalg.inv(Xw.T@Xw)*inflate**2
    # Covariance of (Kxx,Kyy,sqrt(2)Kxy), so Euclidean norm = Frobenius norm.
    J=np.zeros((3,2*rank));J[0,:rank]=2*M[0];J[1,rank:]=2*M[1]
    J[2,:rank]=np.sqrt(2)*M[1];J[2,rank:]=np.sqrt(2)*M[0]
    C=np.zeros((2*rank,2*rank));C[:rank,:rank]=cov;C[rank:,rank:]=cov
    eta=float(np.sqrt(max(1e-20,np.linalg.eigvalsh(J@C@J.T)[-1])))
    return dict(K=M@M.T,noise=eta,rank=rank,condition=float(cond),
                rms_px=float(np.sqrt(np.mean(np.sum(err**2,axis=1)))/cal))

def pair(h,q,sigma,B,cal):
    if len(h)<6:return None
    a=one(h,q,sigma,B,cal);b=one(h@T.T,q,sigma,B,cal)
    if a is None or b is None or a["rank"]!=b["rank"]:return None
    eta=max(a["noise"],b["noise"])
    return dict(K=np.stack([a["K"],b["K"]]),noise=eta,rank=a["rank"],
                condition=max(a["condition"],b["condition"]),rms_px=max(a["rms_px"],b["rms_px"]),
                gap=float(np.linalg.norm(a["K"]-b["K"])))

def mat(x):return np.array([[1+x[0],x[2]],[x[2],1+x[1]]])
def vec(Q):return np.array([Q[0,0]-1,Q[1,1]-1,Q[0,1]])

def batch(records):
    return (np.stack([r["K"] for r in records]),
            np.asarray([r["noise"] for r in records]),
            np.asarray([r["rank"] for r in records]))

def costs(data,Q):
    K,noise,rank=data
    E=Q[None,None]-K
    a=E[...,0,0];b=E[...,1,1];c=E[...,0,1]
    # For rank2, project Q-K onto positive semidefinite rank-one cone.
    # Eigenvalues lambda_minus <= lambda_plus.
    mid=(a+b)/2;rad=np.hypot((a-b)/2,c)
    lo=mid-rad;hi=mid+rad
    d3=a*a+b*b+2*c*c
    d2=lo*lo+np.minimum(hi,0)**2
    return np.where(rank[:,None]==3,d3,d2)/noise[:,None]**2

def robust_loss(data,Q):
    v=np.min(costs(data,Q),axis=1)
    return float(np.mean(2*(np.sqrt(1+v)-1)))

def fit(data,bound,starts):
    def fun(x):return robust_loss(data,mat(x))
    results=[minimize(fun,np.array(x),method="L-BFGS-B",bounds=[(-bound,bound)]*3,
                       options={"maxiter":150,"ftol":1e-11}) for x in starts]
    good=[r for r in results if r.success and np.isfinite(r.fun)]
    if not good: return None,[]
    best=min(good,key=lambda r:r.fun)
    near=[r.x.copy() for r in good if r.fun<=best.fun+0.015]
    return best,near

def calibration(records,bound,boot,seed,stress_floor):
    if len(records)<20:return None
    d=batch(records)
    starts=[np.zeros(3)]+[np.eye(3)[i]*s*bound*.6 for i in range(3) for s in (-1,1)]
    best,near=fit(d,bound,starts)
    if best is None:return None
    rng=np.random.default_rng(seed);bs=[]
    for _ in range(boot):
        ids=rng.integers(0,len(records),len(records))
        dd=tuple(v[ids] for v in d)
        r,_=fit(dd,bound,[best.x,np.zeros(3)])
        if r is not None:bs.append(r.x)
    if len(bs)<max(5,int(.75*boot)):return None
    # Broad empirical calibration stress region, not a formal CI. Include every
    # fitted bootstrap estimate and an axis-aligned stress box around the best.
    X=np.array(bs); spread=np.maximum(np.max(abs(X-best.x),axis=0),
                                      np.full(3,stress_floor))
    if near:spread=np.maximum(spread,np.max(abs(np.asarray(near)-best.x),axis=0))
    boundary=bool(np.any(abs(best.x)+spread>=bound*.98))
    directions=np.array([[i,j,k] for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1)])
    vectors=np.vstack([best.x,np.asarray(bs),np.asarray(near),best.x+directions*spread])
    # If stress touches search limit do NOT select any branch from this calibration.
    vectors=np.clip(vectors,-bound,bound)
    Qs=[mat(x) for x in vectors]
    return dict(Q=mat(best.x),stress=Qs,spread=spread,boot_ok=len(bs),
                boundary=boundary,train_loss=float(best.fun),train_nominal=robust_loss(d,I2))

def jackknife(h,q,sigma,B,cal,Q,sign):
    groups=sorted({orbit(x) for x in h})
    if len(groups)<5:return 0,None
    # Leave out disjoint orbit blocks (incl. pseudo-swap and Friedel partners);
    # no Friedel or space-group merging is performed.
    groups=np.array(groups,int)
    blocks=np.array_split(np.arange(len(groups)),min(5,len(groups)))
    obs=[orbit(x) for x in h];delta=[]
    for block in blocks:
        drop={tuple(groups[k]) for k in block}
        keep=np.array([x not in drop for x in obs])
        r=pair(h[keep],q[keep],sigma[keep],B,cal)
        if r is None:continue
        c=costs(batch([r]),Q)[0];delta.append(float(c[1]-c[0]))
    return len(delta),float(np.mean(np.asarray(delta)*sign>0)) if delta else None

def evaluate(r,fit_result,B,cal,min_delta):
    d=batch([r])
    Q=I2 if fit_result is None else fit_result["Q"]
    c=costs(d,Q)[0];delta=float(c[1]-c[0]);sign=1 if delta>=0 else -1
    stress=[delta] if fit_result is None else [float(x[1]-x[0]) for x in (costs(d,v)[0] for v in fit_result["stress"])]
    lo,hi=min(stress),max(stress)
    reason="calibration stress interval does not support either branch";st="unresolved"
    if fit_result is None:reason="insufficient calibration training or optimizer failure"
    elif fit_result["boundary"]:reason="calibration stress reaches assumed search bound"
    elif fit_result.get("generalization_failed"):reason="shared calibration did not generalize to held-out frames"
    elif r["rms_px"]>1.75:reason="free affine projection residual too large"
    elif min(c)>9.:reason="neither branch adequately satisfies the metric"
    elif lo>min_delta or hi< -min_delta:
        j,agree=jackknife(r["h"],r["q"],r["sigma"],B,cal,Q,sign)
        if j>=3 and agree==1.:
            st="metric_supported_A" if sign>0 else "metric_supported_B"
            reason="same branch across calibration stress and all evaluable orbit deletions"
        else:reason="insufficient/unstable HKL-orbit deletion tests"
        return dict(status=st,reason=reason,cost_A=float(c[0]),cost_B=float(c[1]),
                    delta_B_minus_A=delta,stress_delta_min=lo,stress_delta_max=hi,
                    jackknife_n=j,jackknife_agreement=agree)
    return dict(status=st,reason=reason,cost_A=float(c[0]),cost_B=float(c[1]),delta_B_minus_A=delta,
                stress_delta_min=lo,stress_delta_max=hi,jackknife_n=0,jackknife_agreement=None)

def selftest(B,cal):
    # Exact pseudo-metric null: when a=c, rotation can absorb T. No metric-only
    # discrimination is possible, even at arbitrarily small measurement noise.
    direct=np.linalg.inv(B).T
    direct[:,2]*=np.linalg.norm(direct[:,0])/np.linalg.norm(direct[:,2])
    eq=np.linalg.inv(direct).T
    require(np.allclose(T.T@(eq.T@eq)@T,eq.T@eq,atol=1e-10),"Unexpected cell metric for exact null.")
    rng=np.random.default_rng(19)
    D=np.array([[1.003,.001],[.001,.997]]);Q=D@D.T
    from scipy.spatial.transform import Rotation
    rows=[]
    # Ideal orthographic stress test, intentionally not a full PED simulator.
    for name,BB in [("exact_a_equals_c",eq),("reference_metric",B)]:
        for rank in (2,3):
            for noise_px in (.05,.15,.35):
                correct=wrong=undecided=0;gaps=[]
                for i in range(30):
                    h=rng.integers(-6,7,(32,3))
                    if rank==2:h[:,1]=0
                    h=np.unique(h,axis=0);h=h[np.any(h!=0,axis=1)]
                    truth=i%2
                    H=h if truth==0 else h@T.T
                    R=Rotation.random(random_state=rng).as_matrix()
                    q=(H@BB.T@R.T)[:,:2]@D.T+rng.normal(0,noise_px*cal,(len(h),2))
                    sigma=np.full(len(h),noise_px*cal)
                    r=pair(h,q,sigma,BB,cal)
                    require(r is not None,"Synthetic metric profile failed.")
                    rr=pair(h@T.T,q,sigma,BB,cal)
                    require(np.allclose(r["K"],rr["K"][::-1],atol=1e-9),"A/B swap invariant failed.")
                    c=costs(batch([r]),Q)[0];delta=c[1]-c[0]
                    gaps.append(r["gap"]/r["noise"])
                    if name=="exact_a_equals_c":
                        require(np.allclose(r["K"][0],r["K"][1],atol=1e-9),"Exact metric must not prefer A/B.")
                        require(abs(delta)<1e-6,"Exact metric produced a false preference.")
                    if abs(delta)>9 and min(c)<=9:
                        if (delta>0)==(truth==0):correct+=1
                        else:wrong+=1
                    else:undecided+=1
                rows.append(dict(sampling="ideal_orthographic",metric=name,rank=rank,noise_px=noise_px,trials=30,correct=correct,
                                 wrong=wrong,unresolved=undecided,median_gap_over_noise=float(np.median(gaps))))
    return rows


def ped_like_controls(B,cal,kv=200.,alpha=1.,zmargin=.012):
    """Synthetic near-Ewald spot selection, not a dynamical/intensity simulator.
    Known D and correspondences; estimates an optimistic sensitivity limit.
    Same approximate excitation band as the earlier indexing steps.
    """
    from scipy.spatial.transform import Rotation
    rng=np.random.default_rng(19029)
    direct=np.linalg.inv(B).T;direct[:,2]*=np.linalg.norm(direct[:,0])/np.linalg.norm(direct[:,2])
    eq=np.linalg.inv(direct).T
    D=np.array([[1.003,.001],[.001,.997]]);Q=D@D.T
    lam=12.2639/np.sqrt(kv*1000*(1+kv*1000/1021997.9));rock=np.sin(np.deg2rad(alpha))
    hgrid=np.array([(i,j,k) for i in range(-12,13) for j in range(-8,9)
                    for k in range(-12,13) if i or j or k],int)
    out=[]
    for name,BB in [("exact_a_equals_c",eq),("reference_metric",B)]:
        G=hgrid@BB.T
        # Use the inner diffraction disk, so simulated coordinates fit typical TIFFs.
        keep=np.linalg.norm(G,axis=1)<=.9;G=G[keep];H=hgrid[keep]
        pool=[]
        for j in range(60):
            R=Rotation.random(random_state=rng).as_matrix();g=G@R.T;rad=np.linalg.norm(g[:,:2],axis=1)
            cand=np.flatnonzero((abs(g[:,2]+.5*lam*rad**2)<rock*rad+zmargin)&(rad>.06))
            if len(cand)>32:cand=rng.choice(cand,32,replace=False)
            truth=j%2;h=H[cand] if truth==0 else H[cand]@T.T
            pool.append((h,g[cand,:2]@D.T,truth))
        for noise_px in (.05,.15,.35):
            counts={r:Counter() for r in (2,3,0)};gaps=defaultdict(list)
            for h,q,truth in pool:
                q=q+rng.normal(0,noise_px*cal,q.shape);sig=np.full(len(h),noise_px*cal)
                r=pair(h,q,sig,BB,cal)
                if r is None:counts[0]["unresolved"]+=1;continue
                c=costs(batch([r]),Q)[0];delta=c[1]-c[0];rank=r["rank"]
                gaps[rank].append(r["gap"]/r["noise"])
                if name=="exact_a_equals_c":require(abs(delta)<1e-5,"Near-Ewald exact-metric null failed.")
                if abs(delta)>9 and min(c)<=9:
                    counts[rank]["correct" if (delta>0)==(truth==0) else "wrong"]+=1
                else:counts[rank]["unresolved"]+=1
            for rank,c in counts.items():
                if not sum(c.values()):continue
                out.append(dict(sampling="near_Ewald_band",metric=name,rank=rank,noise_px=noise_px,
                    trials=sum(c.values()),correct=c["correct"],wrong=c["wrong"],unresolved=c["unresolved"],
                    median_gap_over_noise=float(np.median(gaps[rank])) if gaps[rank] else None))
    return out


def report(s,rows,folds,syn):
    def fmt(x):
        return "—" if x is None or x=="" else f"{x:.4g}" if isinstance(x,float) else str(x)
    cards=[("All patterns",s["total_frames"]),("Candidate patterns",s["candidates"]),
           ("Evaluable",s["evaluable"]),("Step 12 preferences",s["prior_preferences"]),
           ("Metric-supported A/B",s["metric_supported"]),("New preferences",s["new_preferences"]),
           ("Usable exported I",s["exported_observations"])]
    cc="".join(f'<div class="card"><small>{k}</small><strong>{v:,}</strong></div>' for k,v in cards)
    rank_counts=s["rank_counts"]
    rr=[r for r in rows if r["benchmark_status"] in ("baseline_candidate","control_supported_candidate")]
    rr.sort(key=lambda r:(not r["status"].startswith("metric_supported"),-(abs(r.get("delta_B_minus_A") or 0)),r["frame"]))
    cols=["frame","status","n_original","rank","metric_gap","gap_over_noise","cost_A","cost_B",
          "stress_delta_min","stress_delta_max","jackknife_agreement","reason","exported_I"]
    body="".join("<tr>"+"".join("<td>"+html.escape(fmt(r.get(k)))+"</td>" for k in cols)+"</tr>" for r in rr)
    sc=["sampling","metric","rank","noise_px","trials","correct","wrong","unresolved","median_gap_over_noise"]
    controls="".join("<tr>"+"".join("<td>"+html.escape(fmt(r[k]))+"</td>" for k in sc)+"</tr>" for r in syn)
    foc=["fold","train","test","boot_ok","boundary","train_loss","test_nominal","test_fitted","generalization_failed","Qxx","Qyy","Qxy"]
    fbody="".join("<tr>"+"".join("<td>"+html.escape(fmt(r.get(k)))+"</td>" for k in foc)+"</tr>" for r in folds)
    links="".join(f'<li><a href="/api/metric_tensor_download?file={name}">{label}</a></li>' for name,label in [
        ("frame_metric_evidence.csv","Metric evidence by frame"),("metric_supported_unmerged.hkl","Metric-supported only · HKL"),
        ("metric_supported_unmerged.csv","Metric-supported only · CSV"),("synthetic_controls.csv","Synthetic sensitivity"),
        ("calibration_folds.csv","Shared detector cross-fit"),("metric_tensor_summary.json","Summary JSON")])
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ED-Refine · Metric tensor ambiguity</title><style>
body{{background:#111821;color:#e2eaf2;font:15px system-ui;padding:24px;margin:0}}main{{max-width:1400px;margin:auto}}nav{{display:flex;gap:17px;flex-wrap:wrap}}a{{color:#8bd2ff}}p,small{{color:#a9bed0;line-height:1.55}}h1{{font-size:28px;margin-bottom:5px}}h2{{font-size:19px;margin-top:25px}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;margin:18px 0}}.card{{background:#192632;border:1px solid #334557;border-radius:10px;padding:14px;display:grid;gap:8px}}strong{{font-size:27px}}.scroll{{overflow:auto;border:1px solid #334557;border-radius:9px;max-height:540px}}table{{width:100%;border-collapse:collapse;font-size:12px}}td,th{{padding:10px;white-space:nowrap;text-align:left;border-bottom:1px solid #334557}}th{{background:#192632;color:#a9bed0;position:sticky;top:0}}.note{{border-left:3px solid #e4b565;padding-left:13px}}.equation{{background:#192632;border-radius:9px;padding:14px;font:17px monospace}}ul{{display:grid;grid-template-columns:repeat(auto-fit,minmax(245px,1fr));gap:8px}}</style></head><body><main><nav><a href="/">Patterns</a><a href="/global">Step 12</a><a href="/ expanded">Step 18</a></nav>
<h1>Step 19 · Metric tensor ambiguity</h1><p>Test both local indexing hypotheses against the geometry of a common detector, without using intensities to choose the branch.</p><div class="cards">{cc}</div>
<p>Rank 2 profiles: {rank_counts.get("2",0)} · Rank 3 profiles: {rank_counts.get("3",0)} · Unresolved or not evaluable among candidates: {s["candidates"]-s["metric_supported"]}.</p>
<div class="equation">K = M Mᵀ; rank 3: K = Q; rank 2: Q − K = vvᵀ</div><p>Q is the detector Gram matrix fitted on other patterns; M is a weighted affine projection of the reciprocal basis. Positive score difference favors A; negative favors B. The stress interval must stay beyond ±{s["threshold"]:.1f} and orbit-deletion tests must agree. A large gap/noise alone is not enough.</p>
<h2>Per-pattern metric evidence</h2><div class="scroll"><table><thead><tr>{"".join("<th>"+x+"</th>" for x in cols)}</tr></thead><tbody>{body or '<tr><td>No candidates to evaluate.</td></tr>'}</tbody></table></div>
<h2>Calibration trained on other patterns</h2><div class="scroll"><table><thead><tr>{"".join("<th>"+x+"</th>" for x in foc)}</tr></thead><tbody>{fbody}</tbody></table></div>
<h2>Ideal synthetic sensitivity · known calibration</h2><p>Reference-metric controls show whether the a/c difference is detectable at different centroid noise levels. Exact-metric controls must remain unresolved. Near-Ewald controls select reciprocal points in the approximate precession band (rank 0: not evaluable). Both are ideal geometric simulations with known calibration and correspondences, not experimental results or full dynamical PED simulations.</p><div class="scroll"><table><thead><tr>{"".join("<th>"+x+"</th>" for x in sc)}</tr></thead><tbody>{controls}</tbody></table></div>
<h2>Conditional export</h2><p>Only usable Step 18 intensities from metric-supported frames; unresolved data are preserved in Step 18. Neither merging nor scale correction is applied.</p><ul>{links}</ul><p class="note">{html.escape(WARN)}</p></main></body></html>'''.replace('/ expanded','/expanded')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",default="results")
    ap.add_argument("--sigma-floor",type=float,default=.35,help="assumed centroid/systematic position floor (px)")
    ap.add_argument("--cal-bound",type=float,default=.02,help="absolute search bound on Gram elements around identity")
    ap.add_argument("--stress-floor",type=float,default=.0005,help="minimum Gram stress half-width")
    ap.add_argument("--min-delta",type=float,default=9.)
    ap.add_argument("--bootstrap",type=int,default=12)
    ap.add_argument("--no-sound",action="store_true")
    a=ap.parse_args()
    require(0<a.sigma_floor<=2 and .001<=a.cal_bound<=.05 and 0<a.stress_floor<a.cal_bound
            and a.min_delta>0 and a.bootstrap>=8,"Invalid settings.")
    b=Path(a.results);m18=load(b/"step18/manifest.json")
    for path,v in m18["inputs"].items():
        require(sha(b/path.replace("\\","/"))==v,"Step 18 input changed: "+path)
    meta=load(b/"step02/reciprocal_summary.json")
    B=np.array(meta["reciprocal_basis_columns_A^-1"]);cal=float(meta["calibration_A^-1_per_px"])
    require(B.shape==(3,3) and cal>0 and abs(np.linalg.det(B))>1e-12,"Invalid reciprocal basis.")
    frames=read(b/"frames.csv")
    fa=read(b/"step18/frame_export_audit.csv")
    bench={int(r["frame"]):r for r in fa}
    require(len(frames)==len(fa)==len(bench),"Step 18 frame count mismatch.")
    prior_rows=read(b/"step12/frame_global_ambiguity.csv")
    prior={int(r["frame"]):r["status"] for r in prior_rows}
    s18=load(b/"step18/expanded_summary.json")
    audit=read(b/"step18/expanded_observation_audit.csv")
    require(len(audit)==len(read(b/"step13/integrated_reflections.csv"))+s18["new_candidate_observations"],
            "Step 18 observation audit incomplete.")
    ref={}
    for r in read(b/"step04/refined_spots.csv"):
        if r["accepted"]=="1":
            key=(r["frame"],str(r["spot_id"]))
            require(key not in ref,"Duplicate refined spot ID.")
            ref[key]=r
    originals=defaultdict(list);usable=defaultdict(list);seen=set()
    for r in audit:
        i=int(r["frame"]);name=r["filename"]
        require(1<=i<=len(frames) and name==frames[i-1]["frame"]==bench[i]["filename"],"Frame identity mismatch.")
        ha,hb=hkl(r,"A"),hkl(r,"B")
        require(ha!=(0,0,0) and hb==trans(ha),"Invalid paired HKL.")
        if int(r["usable"])==1:usable[i].append(r)
        if r["source"] not in ("original","pattern_rescued") or int(r["geometry_B_pass"])!=1:continue
        p=ref.get((name,str(r["spot_id"])))
        require(p is not None,"Missing independently detected original centroid: "+name)
        xy=np.array([float(p["x_refined_px"]),float(p["y_refined_px"])])
        require(np.allclose(xy,[float(r["x_px"]),float(r["y_px"])],atol=1e-7,rtol=0),"Centroid mismatch: "+name)
        key=(i,ha);require(key not in seen,"Duplicate geometry HKL.");seen.add(key)
        sigma=float(np.hypot(float(p["sigma_position_px"]),a.sigma_floor))
        require(np.isfinite(sigma) and sigma>0,"Invalid centroid uncertainty.")
        originals[i].append((ha,xy,sigma))
    require(sum(map(len,usable.values()))==s18["expanded_quality_observations"],"Step 18 usable count mismatch.")
    profiles=[];rows=[]
    for i,f in enumerate(frames,1):
        bb=bench[i];status=bb["benchmark_status"];rr=originals[i]
        row=dict(frame=i,filename=f["frame"],benchmark_status=status,prior_step12=prior.get(i,"not_evaluable"),
                 status="not_evaluable",reason="outside candidate set",n_original=len(rr),usable_I=len(usable[i]),exported_I=0)
        rows.append(row)
        if status not in ("baseline_candidate","control_supported_candidate"):continue
        row["reason"]="fewer than six original common spots or insufficient/ill-conditioned reciprocal rank"
        if len(rr)<6:continue
        h=np.array([x[0] for x in rr],int)
        q=(np.array([x[1] for x in rr])-[float(f["center_x_px"]),float(f["center_y_px"])])*[cal,-cal]
        sigma=np.array([x[2] for x in rr])*cal
        r=pair(h,q,sigma,B,cal)
        if r is None:continue
        r.update(h=h,q=q,sigma=sigma,frame=i)
        profiles.append(r)
        row.update(status="unresolved",reason="awaiting shared calibration",rank=r["rank"],condition=r["condition"],
                   linear_rms_px=r["rms_px"],metric_gap=r["gap"],metric_noise=r["noise"],gap_over_noise=r["gap"]/r["noise"])
    print(f"Step 19: {len(frames)} frames | {len(profiles)} evaluable metric profiles.",flush=True)
    syn=selftest(B,cal)
    settings=load(b/"step05/manifest.json")["settings"] if (b/"step05/manifest.json").exists() else {}
    syn+=ped_like_controls(B,cal,float(settings.get("kv",200)),float(settings.get("precession",1)),float(settings.get("z_margin",.012)))
    print("Exact-metric null and A/B permutation tests passed.",flush=True)
    # Deterministic shuffled 4-fold frame split (same frame never in training).
    order=np.random.default_rng(19026).permutation(len(profiles))
    foldmap={profiles[idx]["frame"]:int(j%4)+1 for j,idx in enumerate(order)}
    folds=[]
    for k in range(1,5):
        train=[r for r in profiles if foldmap[r["frame"]]!=k];test=[r for r in profiles if foldmap[r["frame"]]==k]
        if not test:continue
        fi=calibration(train,a.cal_bound,a.bootstrap,19026+k,a.stress_floor)
        frec=dict(fold=k,train=len(train),test=len(test),boot_ok=0,boundary=None,train_loss=None,test_nominal=robust_loss(batch(test),I2),
                  test_fitted=None,generalization_failed=None,Qxx=None,Qyy=None,Qxy=None)
        if fi is not None:
            # Cross-frame calibration diagnostic; a poor fit never licenses decisions.
            te=robust_loss(batch(test),fi["Q"])
            fail=te>frec["test_nominal"]+max(.10,.10*frec["test_nominal"])
            fi["generalization_failed"]=bool(fail)
            anne=fi["Q"]
            frec.update(boot_ok=fi["boot_ok"],boundary=fi["boundary"],train_loss=fi["train_loss"],
                        test_fitted=te,generalization_failed=bool(fail),Qxx=float(anne[0,0]),Qyy=float(anne[1,1]),Qxy=float(anne[0,1]),
                        stress_xx=float(fi["spread"][0]),stress_yy=float(fi["spread"][1]),stress_xy=float(fi["spread"][2]))
        folds.append(frec)
        for r in test:
            row=rows[r["frame"]-1]
            v=evaluate(r,fi,B,cal,a.min_delta)
            row.update(v,fold=k)
            if row["status"].startswith("metric_supported") and row["prior_step12"] in ("provisional_A","provisional_B") and row["status"][-1]!=row["prior_step12"][-1]:
                row.update(status="unresolved",reason="conflicting Step 12 metric preference")
        print(f"Fold {k}/4 | train {len(train)} | test {len(test)} | calibration {'available' if fi else 'insufficient'}",flush=True)
    exported=[]
    for r in rows:
        if not r["status"].startswith("metric_supported"):continue
        branch=r["status"][-1]
        for v in usable[r["frame"]]:
            h=hkl(v,branch);I=float(v["intensity_counts"]);sig=float(v["sigma_bg_counts"])
            require(I>0 and sig>0 and np.isfinite([I,sig]).all(),"Invalid usable intensity.")
            exported.append(dict(frame=r["frame"],filename=r["filename"],spot_id=v["spot_id"],source=v["source"],
                                 branch=branch,h=h[0],k=h[1],l=h[2],I=I,sigma_bg=sig,
                                 metric_status=r["status"],delta_B_minus_A=r["delta_B_minus_A"]))
        r["exported_I"]=len(usable[r["frame"]])
    ncan=sum(r["benchmark_status"] in ("baseline_candidate","control_supported_candidate") for r in rows)
    ns=sum(r["status"].startswith("metric_supported") for r in rows)
    npref=sum(r["prior_step12"] in ("provisional_A","provisional_B") for r in rows)
    s=dict(total_frames=len(frames),candidates=ncan,evaluable=len(profiles),
           rank_counts={str(k):v for k,v in Counter(r["rank"] for r in profiles).items()},
           prior_preferences=npref,metric_supported=ns,new_preferences=sum(r["status"].startswith("metric_supported") and r["prior_step12"] not in ("provisional_A","provisional_B") for r in rows),
           status_counts=dict(Counter(r["status"] for r in rows)),reasons=dict(Counter(r["reason"] for r in rows)),
           exported_observations=len(exported),metric_supported_frames_with_I=sum(r["exported_I"]>0 for r in rows),
           threshold=a.min_delta,sigma_floor_px=a.sigma_floor,calibration_bound=a.cal_bound,
           stress_floor=a.stress_floor,bootstrap=a.bootstrap,warning=WARN)
    out=b/"step19";out.mkdir(exist_ok=True)
    table(out/"frame_metric_evidence.csv",rows,F)
    ffields=["fold","train","test","boot_ok","boundary","train_loss","test_nominal","test_fitted","generalization_failed","Qxx","Qyy","Qxy","stress_xx","stress_yy","stress_xy"]
    table(out/"calibration_folds.csv",folds,ffields)
    table(out/"synthetic_controls.csv",syn,list(syn[0]))
    fields="frame filename spot_id source branch h k l I sigma_bg metric_status delta_B_minus_A".split()
    table(out/"metric_supported_unmerged.csv",exported,fields)
    atomic(out/"metric_supported_unmerged.hkl","".join(f"{r['h']} {r['k']} {r['l']} {r['I']:.10g} {r['sigma_bg']:.10g}\n" for r in exported))
    dump(out/"metric_tensor_summary.json",s)
    dump(out/"manifest.json",dict(version="1.0",settings=vars(a),inputs={**m18["inputs"],**{v:sha(b/v) for v in ["step18/manifest.json","step18/frame_export_audit.csv","step18/expanded_observation_audit.csv","step18/expanded_summary.json"]}}))
    atomic(out/"metric_report.html",report(s,rows,folds,syn))
    print(json.dumps(s,indent=2),flush=True)
    if not a.no_sound:sound("success" if ns else "warning")

if __name__=="__main__":main()
