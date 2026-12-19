"""Prefix policies. Inputs are the arm's own measured ranking, code and thresholds only."""
import numpy as np
from common import *
def ratios(s,table):
    n=len(table)-np.searchsorted(table,s,side='left')
    return 128.*np.arange(1,len(s)+1)/(1.+n)
def reference(pairs):
    if any(len(v)!=150 for pair in pairs for v in pair):return None
    assert len(pairs)==128
    table=np.maximum(np.array([p[0][:,2] for p in pairs]),np.array([p[1][:,2] for p in pairs]))
    assert table.shape==(128,150)
    return np.sort(table.ravel()).tolist()
def calibrated(pairs,table):
    if table is None or any(len(v)!=150 for pair in pairs for v in pair):return None
    assert len(pairs)==48
    t=np.asarray(table)
    return dict(gate=float(max(ratios(v[:,2],t).max() for pair in pairs for v in pair)),table=table)
def prepare(p):
    for methods in p.values():
        for g in methods.values():
            if g['continuous'] is not None:
                c=g['continuous'];t=np.asarray(c['table'])
                assert t.shape==(19200,) and np.isfinite(t).all() and np.all(np.diff(t)>=0)
                assert c['gate']>0 and np.isfinite(c['gate'])
                c['table']=t
    return p
def take(v,rule,pars):
    if not len(v):return None
    if rule in CAPS:return CAPS[rule]
    if rule=='archived':return int((v[:,2]>4.25).sum())
    p=pars[rule]
    if p is None:return None
    if rule=='tuned':
        m=int((v[:,2]>p['H']).sum())
        return m if m<p['trigger'] else max(m,int((v[:,2]>=p['cut']).sum()))
    assert rule=='continuous'
    idx=np.flatnonzero(ratios(v[:,2],p['table'])>p['gate'])
    return int(idx[-1]+1) if len(idx) else 0
def decide(row,code,p):
    v=np.array(row['ranked'],dtype=float).reshape(-1,3)
    dec={}
    for r in rules(code):
        t=time.perf_counter_ns()
        n=take(v,r,p)
        if n is not None:_=v[:n].copy()
        dec[r]=dict(n=n or 0,valid=n is not None,ms=(time.perf_counter_ns()-t)/1e6)
    return dec
