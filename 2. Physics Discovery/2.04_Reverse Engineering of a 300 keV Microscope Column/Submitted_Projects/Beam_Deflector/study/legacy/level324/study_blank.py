"""Frozen L3 camera-only estimator. No access to answers, reference map or public simulator."""
from common import *
from copy import deepcopy
import paired,precision,sourcefit,gfit,baseline

COST={"prior":0,"rising":38,"pair72":72,"pooled_zero":102,"pooled":102,"linear":102,
      "joint":102,"radius":102,"micro":102,"milli":102}
def solve(frames,methods=None):
    if len(frames)!=102:raise ValueError("expected the full public record")
    if methods is None:methods=set(COST)
    results={};diagnostics={}
    def record(method,est,**diag):
        results[method]=fill(est)
        diagnostics[method]=diag
    def failed(method,exc):
        record(method,{},failure=type(exc).__name__+" "+str(exc))
    if "prior" in methods:record("prior",{})
    if "rising" in methods:
        try:record("rising",baseline.rising(frames[:38]))
        except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:failed("rising",exc)
    if "pair72" in methods:
        try:
            st=paired.solve(frames[:72])
            q,cov,rms,n=st["joint"]
            record("pair72",paired.estimates(q,cov),rms=rms,iterations=n)
        except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:failed("pair72",exc)
    for method in ["joint","radius","micro","milli"]:
        if method not in methods and not (method=="joint" and set(methods)&{"linear","pooled","pooled_zero"}):continue
        rows=deepcopy(frames)
        log={"source":"ok","gun":"ok","downstream":"ok"}
        common={};src=None
        try:
            if method=="radius":
                p=precision.Probe(rows);p.isig=1e12
                src,V,cost,n=p.step(None,70,True)
            else:
                tol={"micro":1e-6,"milli":1e-3,"joint":1e-8}[method]
                if method!="joint":
                    for r in rows:
                        if not r["pixels"] and "beam_current_A" not in r["meta"]:continue
                        v=math.log(r["meta"]["beam_current_A"]*1e9)
                        r["meta"]["beam_current_A"]=math.exp(round(v/tol)*tol)*1e-9
                src,V,cost=precision.execute(rows,tol)
            if not np.isfinite(cost):raise ValueError("nonfinite source objective")
            common.update(sourcefit.estimates(src,V))
            log.update(source_cost=cost)
        except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
            log["source"]=str(exc);src=None
        try:
            usable=[r for r in rows if r["pixels"] or r["control"]["d"]!=-1]
            gun,rms=gfit.fit(usable,src if src is not None else np.zeros(13))
            if not math.isfinite(rms):raise ValueError("no valid gun frames")
            common.update(gun);log["gun_rms"]=rms
        except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:log["gun"]=str(exc)
        try:stages=paired.solve(rows,src)
        except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
            log["downstream"]=str(exc);stages={}
        for k in (["pooled_zero","pooled","linear","joint"] if method=="joint" else [method]):
            if k not in methods:continue
            key=k if k in ("pooled","linear") else "pooled" if k=="pooled_zero" else "joint"
            est=deepcopy(common)
            diag=deepcopy(log)
            if key in stages:
                q,V,rms,n=stages[key]
                b=paired.estimates(q,V)
                if k=="pooled":
                    for e in b:
                        if "hysteresis" in b[e]:b[e]["hysteresis"]=[.0025,.0015]
                est.update(b);diag.update(rms=rms,iterations=n)
            record(k,est,**diag)
    return results,diagnostics
