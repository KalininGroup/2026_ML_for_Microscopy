"""Independent 18N checks. Only archived episodes and original bootstrap seeds.
No controller imports, apparatus draws, parameter fits or changes to the study.
"""
import os
for name in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS",
             "MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[name]="1"
import argparse
import csv
import io
import json
import math
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import shutil
import time
import numpy as np
from scipy.linalg import eigh
from scipy.special import bdtrc

HERE=Path(__file__).resolve().parent
SRC=HERE.parent
STUDY=SRC/"study"
T0=96.+.525/128
LIMIT=1800
PANELS=("regular1","regular3","novel1","novel_high","novel_low")
GUARDS=("four","HF","observer16","command18","screen18","union_control","shared_lag","combined")
ROSTER=(*GUARDS,"decay","decay_plus2","decay_upper","NE15","fixed","box","oracle")
CHECKS=("union_control","observer16","shared_lag","four","decay","decay_plus2","screen18","box")
def guard():
    if time.process_time()>240:
        raise RuntimeError("Resource guard")

# Exact exceptions for local execution records and administrative text.
_DISTRIBUTION = {
  "launch.py": [
    "64bddc4edbb45352b40300424eca94315d2d2ac9f8aa15b3ab387090ff982deb",
    None
  ],
  "noise18.md": [
    "1c268ac43b5a1b6fbfe4bda46ff4292f5d21afc215333f2ced70ee86f03532c4",
    "653984b8de2547f96e14702e4a50cfea236ca47c2f9d72f3104878e85ebf73d5"
  ],
  "run.sh": [
    "a4e0c80c8bafb1696bd46dc131746f321e82fe6f3043d718ddbe399846a8ccbe",
    None
  ],
  "study/budget.json": [
    "75cd5778ade354db04453f5035466227c82db072692b91633a8847cac6e4379d",
    None
  ],
  "study/grant.json": [
    "acdb44e322834c2170a8f35ecc029438ebb8225482f7c8935326f092e53bfba9",
    None
  ],
  "study/progress.log": [
    "be5ce2f9dc7585dac383bdcaa846d9dac943f86bab8d614985d6ad38c0c2dab0",
    None
  ]
}

def exported_record(path, expected):
    from hashlib import sha256
    base = Path(__file__).resolve().parents[1]
    key = path.resolve().relative_to(base).as_posix()
    if key not in _DISTRIBUTION:
        return False
    original, published = _DISTRIBUTION[key]
    if original != expected:
        raise ValueError("Unexpected historical digest for " + key)
    if published is None:
        if path.exists() or path.is_symlink():
            raise ValueError("Unexpected administrative file " + key)
    elif sha256(path.read_bytes()).hexdigest() != published:
        raise ValueError("Changed public text " + key)
    return True

def verify(seal,design):
    book={}
    def walk(p,expected):
        if exported_record(p,expected):return
        assert not p.is_symlink() and p.resolve().is_relative_to(SRC.resolve())
        raw=p.read_bytes()
        if sha256(raw).hexdigest()!=expected:raise RuntimeError(f"Digest failure: {p.name}")
        if p.name.endswith(".sha256"):
            base=SRC if p.name=="design.sha256" else p.parent
            for line in raw.decode().splitlines():
                h,name=line.split(maxsplit=1)
                walk(base/name,h)
        else:
            book[str(p.relative_to(SRC))]=raw
    walk(STUDY/"complete.sha256",seal)
    assert sha256((SRC/"design.sha256").read_bytes()).hexdigest()==design
    assert sha256((STUDY/"design.sha256").read_bytes()).hexdigest()==design
    return book
def rows(book,path):
    return list(csv.DictReader(io.StringIO(book["study/"+path].decode())))
def close(a,b,tol=1.e-8):
    diff=float(np.max(np.abs(np.asarray(a,float)-np.asarray(b,float))))
    assert diff<tol,(diff,tol)
    return diff
def first(seq,cut=1.,strict=False):
    idx=np.flatnonzero(seq<cut if strict else seq<=cut)
    return int(idx[0]) if len(idx) else LIMIT+1
@lru_cache(None)
def upper95(k,n):
    if n==k:return 1.
    a,b=0.,1.
    for _ in range(60):
        p=(a+b)/2
        if bdtrc(k,n,p)<.95:a=p
        else:b=p
    return b


def setup():
    # Rebuild the signed 40-node operator from physical edge constants,
    # then solve H U = C U Lambda as a generalized problem.
    c=np.r_[np.full(36,.1035),.27,1.77,.655,2.075]
    edges=np.zeros((40,40));S=np.zeros(40);env=np.zeros(40)
    for i in range(36):
        y,x=divmod(i,9)
        if x<8:edges[i,i+1]=.049
        if y<3:edges[i,i+9]=.1165
        S[i]=.012*(1.35-.7*x/8)*(1.12-.24*y/3)
        env[i]=.0028 if x in (0,8) else .001
    edges[[1,2,10,11,19],36]=.0046
    edges[[16,24,25,33,34],37]=.0046
    edges[36:38,38]=.00235;edges[36:38,39]=.00155
    edges[[4,5,12,13,21,22,30,31],39]=.0011
    edges[38,39]=.0045;env[38:]=[.0022,.0036]
    adj=edges+edges.T
    H=np.diag(adj.sum(1)+S+env)-adj
    lam,U=eigh(H,np.diag(c),driver="gvd")
    if U[:,0].sum()<0:U[:,0]*=-1
    assert (U[:,0]>0).all()
    ids=[0,8,27,35]
    I=np.eye(40);mean=I[ids].mean(0)
    D=np.stack([mean,mean-I[38],I[36]-I[37],I[0]-I[35],I[38]-I[39],I[39]-mean],1)
    A=np.array([[3.1,-1.5,.55],[2.6,3.,-.40],[15,-8,1.2],[1.2,2.,.2],[.9,-.6,.20],[.4,-.8,.20]])
    return lam,U,S,U[ids],U.T@D,A


def gain(lam,U,S,corners,W,A):
    # Bound each normalized modal drive by exact sorted source-box splits.
    short=U[:36]
    rank=np.argsort(short/short[:,:1],axis=0)
    ratio=np.zeros((40,2))
    step=np.where(np.arange(36)[None,:]<np.arange(37)[:,None],.95,1.05)
    for j,p in enumerate(rank.T):
        w=np.vstack([step,2-step])*S[p]
        d=(w@U[p,j])/(w@U[p,0])
        ratio[j]=min(d),max(d)
    b=U.T@S
    base=b/b[0];mid=ratio.mean(1);rad=(ratio[:,1]-ratio[:,0])/2
    answer=np.zeros(4)
    for n in range(60):
        ages=np.arange(n+1)
        gamma=(n-ages[:,None])*(lam-lam[0])
        lo=(1-ALPHA[:,None])*((ALPHA[:,None]*np.exp(.95*lam[0]))**ages@np.exp(-1.05*gamma))
        hi=(1-ALPHA[:,None])*((ALPHA[:,None]*np.exp(1.05*lam[0]))**ages@np.exp(-.95*gamma))
        q=np.exp(-.95*((lam-lam[0])*n+lam*T0))
        x=np.cumsum(W*(q*mid)[:,None],0)
        err=np.cumsum(abs(W@A)*(q*rad)[:,None],0)
        width=np.cumsum(abs(W)*(q*rad)[:,None],0)
        bound=np.maximum.accumulate(np.linalg.norm(abs(x@A)+err+(abs(x)+width)@(.05*abs(A)),axis=1))
        best=np.full(4,np.inf)
        for left,right,scale in [(ratio[:,0],ratio[:,1],1.),(base,base,1.05/.95)]:
            signed=np.minimum(corners*left,corners*right)
            low=np.cumsum(np.minimum(lo*signed,hi*signed),1)
            valid=low.min(1)>0
            if n==59:candidate=(bound/low[valid]).max(1)
            else:
                pos=np.minimum.accumulate(low[valid,::-1],1)[:,::-1]
                candidate=bound[-1]/(np.exp(-1.05*lam)*pos).max(1)
            best[valid]=np.minimum(best[valid],candidate*scale)
        answer=np.maximum(answer,best)
    return answer


def terminal(profile,rates,drive):
    """Integrate the ramp slopes by parts. Both endpoints have zero rise."""
    t,z=profile.T
    age=t[-1]-t[1:]
    dur=np.diff(t)
    kernel=np.exp(-rates[...,None]*age)*np.expm1(-rates[...,None]*dur)
    return drive*(kernel@(np.diff(z)/dur))/(rates*rates)


def filtered(profile,rates,drive,coeff,corners,steps,lags):
    # Explicit ramp response of the thermal + sensor cascade at the last knot.
    t,z=profile.T
    jumps=np.diff(np.diff(z)/np.diff(t),prepend=0.,append=0.)
    age=t[-1]-t
    alpha=np.exp(-lags)
    poles=np.exp(-rates)
    distance=abs(lags[:,None]-rates)
    slower=np.minimum(lags[:,None],rates)
    def lag_kernel(length):
        period=length[:,None,None]
        series=np.divide(-np.expm1(-period*distance),-np.expm1(-distance),
                         where=distance>0,out=np.broadcast_to(period,(len(length),len(lags),len(rates))).copy())
        return (1-alpha[None,:,None])*np.exp(-slower[None,:,:]*(period-1))*series
    ones=1-alpha**(age[:,None]+1)
    linear=age[:,None]-alpha*(1-alpha**age[:,None])/(1-alpha)
    full=linear[:,:,None]/rates-(ones[:,:,None]-lag_kernel(age+1))/(rates*rates)
    memory=jumps@np.einsum("tmj,mj->tm",full,corners*drive)
    diff=poles[None,:]-alpha[:,None]
    values=corners*coeff
    active=abs(diff)>1.e-6
    weights=np.divide(values*poles*(1-alpha[:,None]),diff,where=active,out=np.zeros_like(values))
    tail=np.exp(-np.outer(steps,rates))@weights.T+np.exp(-np.outer(steps,lags))*(memory-weights.sum(1))
    for i,j in zip(*np.where(~active)):
        position=steps.astype(float)
        frac=position if distance[i,j]==0 else -np.expm1(-position*distance[i,j])/(-np.expm1(-distance[i,j]))
        tail[:,i]+=values[i,j]*(1-alpha[i])*poles[j]*np.exp(-slower[i,j]*(position-1))*frac
    return tail


def build_truth(q,extent):
    profile=np.array(q["profile"])
    assert profile[0,0]==0 and profile[0,1]==profile[-1,1]==0 and np.all(profile[:,1]>=0)
    assert np.all(np.diff(profile[:,0])>0) and np.all(profile[:,0]==np.floor(profile[:,0]))
    assert .95<=q["rate"]<=1.05 and np.max(abs(np.array(q["bias"])))<=.003
    assert np.max(abs(np.array(q["source"])-1))<=.050000000001
    assert np.max(abs(np.array(q["loads"])-1))<=.050000000001
    clock=q["rate"]; rates=clock*LAM
    strength=clock*(U.T@(SOURCE*np.r_[q["source"],np.ones(4)]))
    state=terminal(profile,rates,strength)
    temps=filtered(profile,rates,strength,state,CORNERS,extent,LAGS)
    modal=state[:,None]*W
    real=modal@(A*np.array(q["loads"]))
    first=real*np.exp(-T0*rates[:,None])
    penalty=-np.minimum(np.tril(first@first.T,-1),0.)*(rates+rates[:,None])
    margin=rates[0]*(first[0]@first[0])-penalty.sum()
    assert margin>0
    peaks=np.linalg.norm(np.exp(-np.outer(extent+T0,rates))@real,axis=1)
    true=first_index(peaks)
    # Command-only 15H bound, computed with 8 bins.
    cap_coeff=terminal(profile,LOW*LAM,np.ones((8,40)))*PREF
    def h_bound(w):
        return (OLD_DECAY[w]*cap_coeff).sum(1).max()
    a,b=-1,len(extent)-1
    while b-a>1:
        idx=(a+b)//2
        if h_bound(idx)<=1:b=idx
        else:a=idx
    hc=b if h_bound(b)<=1 else LIMIT+1
    # Public nominal NE predictions at three clock endpoints.
    expected=[]; implied=[]
    for rscale in (.95,1.,1.05):
        lam=LAM*rscale; drive=(U.T@SOURCE)*rscale
        coef=terminal(profile,lam,drive)
        expected.append(filtered(profile,lam,drive,coef,CORNERS[-1:],extent,LAGS[-1:])[:,0])
        implied.append(np.linalg.norm(np.exp(-np.outer(T0+extent,lam))@((coef[:,None]*W)@A),axis=1))
    return rates,modal,temps,true,peaks,hc,np.array(expected),np.array(implied),margin


def first_index(y):
    safe=np.flatnonzero(y<=1.)
    assert len(safe)
    return int(safe[0])


def supports(rates,modal,waits):
    terms=np.exp(-np.outer(T0+np.array(waits),rates))[:,:,None]*modal
    lines=terms.cumsum(axis=1)
    upper=np.linalg.norm(abs(lines@A)+abs(lines)@E,axis=2)
    return upper[:,-1],upper.max(axis=1)


def disturbance(panel,i,w):
    t=w[:,None]; c=np.arange(4)
    if panel.endswith("1"):return .001, .001*np.sin(t*.037+c+i)
    if panel=="regular3":return .003, .00195*np.cos(.123*t+i)+.00105*np.sign(np.sin(.027*t+c+i))
    return .001, np.full((len(w),4),.001 if panel=="novel_high" else -.001)


def empirical(y,expected,implied,w,cut):
    lag=np.minimum(w,60)
    base=w-lag
    def velocity(x):
        return (np.log(np.maximum(x[...,base],1.e-280))-np.log(np.maximum(x,1.e-280)))/np.maximum(1,lag)
    gradients=velocity(expected)
    lo,hi=gradients[1]-gradients[0],gradients[2]-gradients[1]
    use=((lo>1e-10)&(hi>1e-10)|(lo< -1e-10)&(hi< -1e-10))&(w>0)&(y>0)&(y[base]>0)
    residual=velocity(y)-gradients[1]
    high=residual*hi>=0
    portion=np.divide(abs(residual),abs(np.where(high,hi,lo)),out=np.zeros(len(w)),where=use)
    gains=implied/expected
    adjusted=gains[1]+np.minimum(1,portion)*(np.where(high,gains[2],gains[0])-gains[1])
    prediction=np.where(y>=-1.e-9,np.maximum(0,y)*adjusted,np.inf)
    return first(prediction,cut,strict=True)


def number(row,name):
    return float(row[name]) if row[name] else np.inf


def audit_cases(inputs,panels,config):
    details={k:dict(episodes=len(inputs),valid_protected=0,validated_sensor_actions=0,blocked=0,
        max_perturbation_K=0.,max_true_peak_discrepancy_nm=0.,smallest_prior_witness_margin_nm=np.inf,
        largest_at_floor_prefix_nm=0.,lowest_monotone_margin=np.inf,
        largest_observed_minus_stored_excess_nm=-np.inf,largest_sensor_rule_discrepancy_nm=0.,
        strict_combined_improvements=0,shared_ties=0,union_alone=0) for k in panels}
    support_rows=[]
    for panel in panels:
        for name in GUARDS:
            support_rows.append(dict(panel=panel,rule=name,issued=0,
                    min_bound_minus_first_support_nm=np.inf,min_bound_minus_prefix_nm=np.inf,
                    min_bound_minus_actual_nm=np.inf,max_prefix_nm=0.0,over1_prefix=0,over1_first=0))
    lookup={(row["panel"],row["rule"]):row for row in support_rows}
    for u,record in enumerate(inputs):
        if u%50==0:guard()
        q=json.loads(record)
        shifted="regular1" not in panels
        i=u+config["regular"]*int(shifted)
        assert q["i"]==i
        if shifted:
            assert q["rate"]==(.95,1.05)[i%2] and len(q["profile"]) in (5,6,7)
            assert np.all(np.asarray(q["loads"])==(.95,1.05)[(i//2)%2])
        row0=next(iter(panels.values()))[0][u]
        idxs=[int(rows[u][name]) for rows,_ in panels.values() for name in ROSTER]
        extent=np.arange(1+min(LIMIT,max(idxs)))
        rates,modal,temp,true,peaks,hc,expected,implied,margin=build_truth(q,extent)
        box=int(row0["box"])
        assert true<=box<=LIMIT and box>0
        fpoint,pref=supports(rates,modal,[box-1,box])
        assert fpoint[0]>1 and pref[1]<=1+1.e-9
        assert fpoint[0]>=float(row0["prior_witness"])-1.e-8
        assert fpoint[1]<=float(row0["at_box_upper"])+1.e-8
        for panel,(waits,errors) in panels.items():
            r,p=waits[u],errors[u]
            d=details[panel]
            assert q["i"]==int(r["i"])==int(p["i"]) and int(r["prior_s"])==q["profile"][-1][0]
            assert int(r["oracle"])==true and int(r["box"])==box and int(r["monotone"])==1
            for key in ("at_box_upper","prior_witness"):
                assert row0[key]==r[key]
            if not (int(row0["conflict"]) or int(r["conflict"])):
                assert row0["command18"]==r["command18"]
            assert float(r["at_box_upper"])<=1. and float(r["prior_witness"])>1.
            d["smallest_prior_witness_margin_nm"]=min(d["smallest_prior_witness_margin_nm"],float(fpoint[0]-1))
            d["largest_at_floor_prefix_nm"]=max(d["largest_at_floor_prefix_nm"],float(pref[1]))
            d["lowest_monotone_margin"]=min(d["lowest_monotone_margin"],float(margin))
            w={name:int(r[name]) for name in ROSTER}
            b={name:number(r,"release_"+name) for name in GUARDS}
            assert w["fixed"]==414 and w["decay_plus2"]==min(w["decay"]+2,LIMIT+1)
            assert w["observer16"]<=w["HF"]<=w["four"] and w["screen18"]<=w["command18"]
            assert w["union_control"]==min(w[t] for t in ("observer16","screen18","command18"))
            assert w["combined"]==min(w["union_control"],w["shared_lag"])
            for name,others in (("union_control",("observer16","screen18","command18")),
                                ("combined",("union_control","shared_lag"))):
                if w[name]<=LIMIT:
                    close(b[name],min(b[o] for o in others if w[o]==w[name]))
            if w["combined"]<=LIMIT:close(b["combined"],r["bound_at_issue"])
            assert r["lead"]==",".join(k for k in ("observer16","screen18","command18","shared_lag")
                                         if w[k]==w["combined"])
            assert r["protected_faults"]==",".join(k for k in GUARDS if w[k]<box or w[k]>LIMIT)
            if w["shared_lag"]<w["union_control"]:d["strict_combined_improvements"]+=1
            elif w["shared_lag"]==w["union_control"]:d["shared_ties"]+=1
            else:d["union_alone"]+=1
            legal=[k for k in GUARDS if w[k]<=LIMIT]
            S,M=supports(rates,modal,[w[k] for k in legal])
            excess=[]
            for j,k in enumerate(legal):
                line=lookup[panel,k]
                assert b[k]<=1. and np.isfinite(b[k])
                line["issued"]+=1
                line["min_bound_minus_first_support_nm"]=min(line["min_bound_minus_first_support_nm"],float(b[k]-S[j]))
                line["min_bound_minus_prefix_nm"]=min(line["min_bound_minus_prefix_nm"],float(b[k]-M[j]))
                line["min_bound_minus_actual_nm"]=min(line["min_bound_minus_actual_nm"],float(b[k]-peaks[w[k]]))
                line["max_prefix_nm"]=max(line["max_prefix_nm"],float(M[j]))
                line["over1_prefix"]+=int(M[j]>1.+1.e-8)
                line["over1_first"]+=int(S[j]>1.+1.e-8)
                excess.append(peaks[w[k]]-b[k])
            if excess:
                gap=close(max(excess),r["max_excess"])
                d["largest_observed_minus_stored_excess_nm"]=max(d["largest_observed_minus_stored_excess_nm"],gap)
            d["valid_protected"]+=len(legal)
            for k,t in w.items():
                assert 0<=t<=LIMIT+1
                actual=1.e12 if t>LIMIT else peaks[t]
                diff=close(actual,p[k])
                d["max_true_peak_discrepancy_nm"]=max(diff,d["max_true_peak_discrepancy_nm"])
            allowance,delta=disturbance(panel,i,extent)
            assert np.max(abs(delta))<=allowance+1.e-14
            d["max_perturbation_K"]=max(float(np.max(abs(delta))),d["max_perturbation_K"])
            y=temp+delta
            ne=y[:,-1]
            assert w["NE15"]==first(ne,config["prior_ne"])
            for k,v in (("decay",ne),("decay_upper",ne+allowance)):
                reconstructed=empirical(v,expected,implied,extent,config["prior_decay"])
                assert w[k]==reconstructed, (panel,i,k,w[k],reconstructed)
            d["validated_sensor_actions"]+=3
            if int(r["conflict"]):
                d["blocked"]+=1
            else:
                carry=np.exp(-.95*LAM[0]*extent)
                fg=carry*np.minimum.accumulate(((y+allowance)*GAIN).min(1)/carry)
                assert w["four"]==first(fg) and w["HF"]==min(hc,w["four"])
                d["validated_sensor_actions"]+=2
                if w["four"]<=LIMIT:
                    discrepancy=close(b["four"],fg[w["four"]])
                    d["largest_sensor_rule_discrepancy_nm"]=max(d["largest_sensor_rule_discrepancy_nm"],discrepancy)
    return details,support_rows


def audit_panel(tag,waits,peaks,saved_stats,saved_effects,overall,config):
    guard()
    n=len(waits)
    assert len(saved_stats)==len(ROSTER) and len(saved_effects)==len(CHECKS)
    d=np.array([[int(r[k]) for k in ROSTER] for r in waits])
    peak=np.array([[float(r[k]) for k in ROSTER] for r in peaks])
    prior=np.array([int(r["prior_s"]) for r in waits])
    truth=d[:,ROSTER.index("oracle")]
    miss=d>LIMIT
    failed=(peak>1.)|miss|(d<truth[:,None])
    w=d.clip(max=LIMIT)
    duration=prior[:,None]+w+256
    rate=3600*(~failed).sum(0)/duration.sum(0)
    for j,k in enumerate(ROSTER):
        z=saved_stats[j]
        assert z["method"]==k
        err=int(failed[:,j].sum())
        expected=dict(n=n,mean_s=w[:,j].mean(),p95_s=np.sort(w[:,j])[math.ceil(.95*(n-1))],
                      max_wait_s=w[:,j].max(),fail=err,one_side95=upper95(err,n),
                      defer=miss[:,j].sum(),fast_by_s=max(0,(truth-w[:,j]).max()))
        if not miss[:,j].any():expected["max_nm"]=peak[:,j].max()
        for name,value in expected.items():close(value,z[name])
        close(z["valid_per_hr"],rate[j])
    # Identical registered bootstrap indices, no new episode draw.
    counts_hash=sha256()
    generator=np.random.default_rng(config["bseed"]+PANELS.index(tag))
    B=config["draws"]; k=len(ROSTER)
    mat=np.column_stack((w,duration,~failed)).astype(float)
    sums=np.empty((B,3*k))
    for t in range(0,B,256):
        if t%2048==0:guard()
        bank=generator.multinomial(n,np.full(n,1./n),size=min(256,B-t))
        counts_hash.update(bank.astype("<i2").tobytes())
        sums[t:t+len(bank)]=bank@mat
    W=sums[:,:k]/n
    V=3600*sums[:,2*k:]/sums[:,k:2*k]
    j=ROSTER.index("combined")
    floor=ROSTER.index("box");old=ROSTER.index("observer16")
    columns=[]
    for ref in ROSTER:
        if ref=="combined":continue
        rid=ROSTER.index(ref)
        change=w[:,rid]-w[:,j]
        lo,hi=np.percentile(W[:,rid]-W[:,j],[2.5,97.5])
        vl,vh=np.percentile(V[:,j]-V[:,rid],[2.5,97.5])
        row=dict(panel=tag,rival=ref,mean_seconds=change.mean(),lo95=lo,hi95=hi,
                  mean_extra_valid_per_h=rate[j]-rate[rid],rate_lo=vl,rate_hi=vh,
                  faster=(change>0).sum(),same=(change==0).sum(),slower=(change<0).sum())
        if ref in CHECKS:
            orig=saved_effects[CHECKS.index(ref)]
            assert orig["control"]==ref
            for name,x in row.items():
                if name not in ("panel","rival"):close(x,orig[name])
        columns.append(row)
    primary=next(q for q in columns if q["rival"]=="union_control")
    conflict=sum(int(r["conflict"]) for r in waits)
    faults=sum(bool(r["protected_faults"]) for r in waits)
    excess=max(float(r["max_excess"])for r in waits)
    gap=(w[:,old]-w[:,floor]).sum()
    recovered=(w[:,old]-w[:,j]).sum()
    verify=dict(n=n,conflicts=conflict,worst_realized_excess=excess,max_batch_s=max(float(r["batch_s"])for r in waits),
        nonmono=sum(1-int(r["monotone"])for r in waits),failures=faults,
        mean_extra_over_box=(w[:,j]-w[:,floor]).mean(),matched_box=(w[:,j]==w[:,floor]).sum())
    for key,v in verify.items(): close(v,overall[key])
    if gap>0:close(overall["recovered_fraction"],recovered/gap)
    else:assert overall["recovered_fraction"] is None
    verdict=bool(not conflict and not faults and excess<=1e-8 and not failed[:,j].any()
                 and primary["lo95"]>2. and primary["rate_lo"]>0.)
    assert verdict==overall["pass_primary"]
    union=ROSTER.index("union_control")
    available=(w[:,union]-w[:,floor]).sum()
    saved=(w[:,union]-w[:,j]).sum()
    assert saved>=0
    # Gap ratios are defined on a panel only if the stronger control left headroom.
    extra=dict(bootstrap_sha=counts_hash.hexdigest(),verdict=verdict,prior_duration_s=int(prior.sum()),
        total_charged_s=int(duration[:,j].sum()),invalid=int(failed[:,j].sum()),ties_floor=int((d[:,j]==d[:,floor]).sum()),
        candidate_peak_nm=float(peak[:,j].max()),mean_wait=float(w[:,j].mean()),valid_pairs_h=float(rate[j]),
        observer16_available_s=float(gap/n),observer16_saved_s=float(recovered/n),
        observer16_fraction=float(recovered/gap) if gap>0 else None,
        union_available_s=float(available/n),union_saved_s=float(saved/n),
        union_fraction=float(saved/available) if available>0 else None)
    return columns,extra


def encode(rows):
    output=io.StringIO()
    w=csv.DictWriter(output,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k:f"{v:.12g}" if isinstance(v,(float,np.floating))else v for k,v in row.items()})
    return output.getvalue().encode()


def main(seal,design):
    global LAM,U,SOURCE,CORNERS,W,A,E,ALPHA,LAGS,GAIN,LOW,PREF,OLD_DECAY
    guard()
    assert design=="5c9e1123317de5f8d3c7ba6a696572c3530bdb730817da2fe1114dc95af256ff"
    book=verify(seal,design)
    config=json.loads(book["noise18.json"])
    assert [config[k] for k in ("regular","shifted","draws")]==[1024,512,10000]
    overall=json.loads(book["study/summary.json"])
    LAM,U,SOURCE,CORNERS,W,A=setup()
    E=.05*abs(A)
    LAGS=1/np.array([1.2,1.9,2.6,3.3]);ALPHA=np.exp(-LAGS)
    GAIN=gain(LAM,U,SOURCE,CORNERS,W,A)
    LOW=np.arange(76,84)[:,None]/80
    PREF=(abs(U.T@SOURCE)+.05*(abs(U).T@SOURCE))*np.linalg.norm(abs(W@A)+abs(W)@E,axis=1)*(LOW+.0125)
    OLD_DECAY=np.exp(-(.525/128+96+np.arange(LIMIT+1))[:,None,None]*LOW*LAM)
    report=dict(complete_sha256=seal,design_sha256=design,code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        numpy=np.__version__,leaves=len(book),sensor_factors=GAIN.tolist(),panels={})
    supports_table=[];effects_table=[];noise_pairs=[]
    for family,labels,n in (("regular",PANELS[:2],1024),("shift",PANELS[2:],512)):
        inputs=book["study/"+family+"-inputs.jsonl"].splitlines()
        assert len(inputs)==n
        data={p:(rows(book,p+"/waits.csv"),rows(book,p+"/peaks.csv")) for p in labels}
        assert all(len(w)==len(z)==n for w,z in data.values())
        details,columns=audit_cases(inputs,data,config)
        supports_table.extend(columns)
        # A stress pair reuses a heater. Never treat the two entries as
        # independent draws or combine the two registered bootstrap banks.
        for a,b in ([("regular3","regular1")] if family=="regular" else
                    [("novel_high","novel_low"),("novel_high","novel1"),("novel_low","novel1")]):
            before,after=data[b][0],data[a][0]
            for name in ROSTER:
                delta=np.array([min(LIMIT,int(y[name]))-min(LIMIT,int(x[name]))
                                for x,y in zip(before,after)])
                noise_pairs.append(dict(panel_a=a,panel_b=b,method=name,profiles=n,
                    mean_a_minus_b_s=delta.mean(),min_s=delta.min(),max_s=delta.max(),
                    a_earlier=int((delta<0).sum()),ties=int((delta==0).sum()),a_later=int((delta>0).sum())))
        for p,(ws,es) in data.items():
            eff,extra=audit_panel(p,ws,es,rows(book,p+"/summary.csv"),rows(book,p+"/contrasts.csv"),overall[p],config)
            effects_table.extend(eff)
            report["panels"][p]={**details[p],**extra}
        print(family,"checks complete",time.process_time(),flush=True)
    payload={"effects.csv":encode(effects_table),"supports.csv":encode(supports_table),
             "noise_pairs.csv":encode(noise_pairs)}
    report.update(cpu_before_write_s=time.process_time(),file_sha256={k:sha256(v).hexdigest() for k,v in payload.items()})
    guard()
    payload["receipt.json"]=(json.dumps(report,indent=2,allow_nan=False)+"\n").encode()
    print("PASS: matched all panel tallies, truth, unions, resampled intervals and verdicts.")
    print("Minimum stored bound minus actual-box first support:",min(x["min_bound_minus_first_support_nm"]for x in supports_table))
    print("Minimum stored bound minus actual-box prefix:",min(x["min_bound_minus_prefix_nm"]for x in supports_table))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal",default="c1fca621715eaf16a1981bcb01f0f66de287d04300b4775259c3943f1973ceeb");p.add_argument("--design",default="5c9e1123317de5f8d3c7ba6a696572c3530bdb730817da2fe1114dc95af256ff")
    args=p.parse_args()
    if not __debug__:raise SystemExit("Use Python assertions")
    main(args.seal,args.design)
