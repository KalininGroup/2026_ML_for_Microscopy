"""Generate paired counterfactual STM scans with a known angle change and a known gate drift.

Only instrument axes and conductance reach the profiling code. The evaluator keeps labels.
"""
from continuous import restrict,support,render_rows,audit_extent
import numpy as np
from cascade_hunters._pseudoexp import Grid, DEFAULT_PRIOR, sample_params, make_pseudo

REGIMES = dict(stable=(0.,0.), slight=(.4,.01), moderate=(1.,.03), large=(1.6,.06))
PARAMETER_NAMES = ('theta','eps','w0w1')

def axes(kind):
    if kind=='wide':
        return np.linspace(-40,40,161),np.linspace(-32,32,65)
    if kind=='zoom':
        return np.linspace(-10,10,81),np.linspace(-32,-16,33)
    if kind=='widebias':
        return np.linspace(-40,40,161),np.linspace(-32,-16,33)
    if kind=='widegate':
        return np.linspace(-10,10,81),np.linspace(-32,32,65)
    if kind=='reservoir':
        return np.unique(np.r_[np.linspace(-40,40,161),np.linspace(-10,10,81)]),np.linspace(-32.,32.,129)
    if kind in ('bias33','gate33','both33','centre','anchors','hybrid','anchors_bias','hybrid_anchors'):
        v=np.linspace(-10,10,81)
        g=np.linspace(-32,-16,33)
        if kind in ('gate33','both33'):g=np.linspace(-32,32,33)
        if kind=='centre':g=np.linspace(-8,8,33)
        if kind in ('anchors','anchors_bias','hybrid_anchors'):
            g=np.r_[np.delete(g,np.arange(2,33,4)),np.arange(-14.,15.,4.)]
        if kind in ('bias33','both33','anchors_bias'):v=np.linspace(-40,40,81)
        if kind in ('hybrid','hybrid_anchors'):
            tail=np.arange(12.,35.,2.)
            v=np.r_[-tail[::-1],np.linspace(-7,7,57),tail]
        assert len(v)==81 and len(g)==33
        return v,g
    raise ValueError(kind)

def neighbours(params,delta=.02):
    same=(params[:,None,1:]==params[None,:,1:]).all(2)
    diff=np.abs(params[:,None,0]-params[None,:,0])
    rows=[np.flatnonzero(row) for row in same & np.isclose(diff,delta)]
    assert all(len(s) for s in rows)
    return rows

def draw(rng):
    p=sample_params(DEFAULT_PRIOR,rng)
    p.update(T_exp=4.0,V_mod=1.,sigma_E=float(rng.uniform(.2,2.4)),
             dE0=float(rng.uniform(-1.3,1.3)), gamma_tip=float(rng.uniform(-.55,.55)),
             r_cf=float(rng.uniform(.05,.45)),sigma_nu=float(rng.uniform(.008,.045)),
             c_nl=0.,V_set=-75.,I_set=-.55)
    return p

def simulate(th,p,kind,seed,continuous=False):
    v,g=axes(kind)
    # Simulate the full setpoint sweep first. Use the same energy axis for all fields of view.
    original=np.unique(np.r_[np.linspace(-75,75,301),np.linspace(-10,10,81)])
    full_gate=np.linspace(-32.,32.,129)
    if continuous:th,p=render_rows(th,p,full_gate)
    observation=make_pseudo(th,p,grid=Grid(original,full_gate),rng=np.random.default_rng(seed),
                            max_nu_gap=.151,clip_gate=False,noise=True)
    loc=np.searchsorted(original,v)
    np.testing.assert_allclose(original[loc],v,atol=1.e-10)
    col=np.searchsorted(full_gate,g)
    np.testing.assert_array_equal(full_gate[col],g)
    arr=observation['didv'][np.ix_(loc,col)].astype(np.float32)
    assert np.isfinite(arr).all() and arr.shape==(len(v),len(g))
    return arr

def generate(lib, ids, seed, rep=0, kind='zoom',stress='primary',delta=.02):
    P=lib.labels()
    neigh=neighbours(P,delta)
    X,Y,meta=[],[],[]
    common=support(lib) if stress=='common' else None
    continuous=stress in ('continuous','common')
    def item(k):
        return lib.cascade(k) if common is None else restrict(lib.cascade(k),common)
    for si,idx in enumerate(ids):
        rg=np.random.default_rng(np.random.SeedSequence([seed,rep,int(idx)]))
        other=int(rg.choice(neigh[idx]))
        v0=rg.uniform(-.375,.375)
        gain=rg.uniform(-.015,.015)
        sv,sg=rg.choice([-1.,1.],size=2)
        p0=draw(rg);p1=draw(rg)
        p0.update(V_cnp=v0,dV_per_nu=9.5*(1+gain))
        seed0,seed1=(int(k) for k in rg.integers(1,2**32-1,size=2))
        if stress=='curved':
            p1['c_nl']=rg.choice([-1,1])*rg.uniform(.08,.14)
        elif stress=='noise':
            for key in ['noise_white','noise_floor','noise_pink']:p1[key]*=2.5
        elif stress not in ('primary','common','continuous'):raise ValueError(stress)
        X.append(simulate(item(idx),p0,'wide',seed0,continuous))
        for drift,(dv,dg) in REGIMES.items():
            p1.update(V_cnp=v0+dv*sv, dV_per_nu=9.5*(1+gain+dg*sg))
            for change,k in enumerate([idx,other]):
                th=item(k)
                Y.append(simulate(th,p1,kind,seed1,continuous))
                nout,gap=audit_extent(th,p1,axes(kind)[1])
                meta.append(dict(source=int(idx),target=int(k),change=change,drift=drift,block=si,
                                 rep=rep,field=kind,stress=stress,n_out=nout,max_gap=gap,dv=float(sv*dv),dg=float(sg*dg)))
    return np.stack(X),np.stack(Y),meta
