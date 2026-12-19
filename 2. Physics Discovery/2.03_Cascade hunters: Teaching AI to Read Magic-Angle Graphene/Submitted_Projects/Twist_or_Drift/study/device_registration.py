"""Reproduce the two native-geometry measurements and put simulated controls on the identical scale."""
import argparse,sys,json,queue,time,concurrent.futures
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from chreal.panels import PAIRS,load_panel,nominal_nu
from chreal.engine import poly_basis
from chreal.library import Library
from cascade_hunters.forward import nuisance_off,make_pseudo,Grid
from cascade_hunters._pseudoexp import gate_to_nu
from continuous import render_rows
from generate_profiles import write,utc
from statistics_pairs import auc,summarize_groups
from pairs import neighbours
from registered import coords
KERNEL=Path(__file__).with_suffix('.cu').read_text()
SEED=9542157
ARMS=['ideal','shared','independent','high_noise','imposed']
# Values measured in advance in real_features.py. The last condition is conditioned on these.
IMPOSED={'wong2020':(.2,1.01,-1.5),'oh2021':(1.1,.88,.25)}

class Pair:
    def __init__(self,key):
        self.key=key
        A,B=[load_panel(key,k) for k in PAIRS[key]]
        self.A,self.B=A,B
        emax=min(max(abs(A['bias'])),max(abs(B['bias'])),60.)
        self.bs=np.abs(B['bias'])<=emax+1.e-6
        self.gs=(np.abs(nominal_nu(B))<=3.9)&(B['gate']>=A['gate'].min()+6.)&(B['gate']<=A['gate'].max()-6.)
        v=B['bias'][self.bs];g=B['gate'][self.gs];g0=g.mean()
        self.v,self.g,self.g0=v,g,g0
        self.Q=poly_basis(v,1)
        self.de=np.arange(-2,2.01,.25)
        self.maps=np.array([(o,r) for o in np.arange(-5.,5.01,.1) for r in np.arange(.85,1.1501,.01)])
        self.gA=g0+self.maps[:,0:1]+self.maps[:,1:2]*(g-g0)[None,:]
        pos=(self.gA-A['gate'][0])/(A['gate'][1]-A['gate'][0])
        pos=np.clip(pos,0,len(A['gate'])-1.001)
        self.J=np.floor(pos).astype(np.int32);self.W=pos-self.J
        self.I,self.E=coords(A['bias'],np.clip(v[None,:]+self.de[:,None],A['bias'][0],A['bias'][-1]))
        self.ident=(np.argmin(abs(self.de)),np.argmin(((self.maps-[0.,1.])**2).sum(1)))
        assert np.allclose(np.diff(A['gate']),np.diff(A['gate'])[0])
    def decode(self,Z,src=None,dst=None):
        k,l=np.unravel_index(Z.argmin(),Z.shape)
        d,s=self.maps[l]
        r=dict(gate_offset_V=float(d),lever_ratio=float(s),bias_offset_mV=float(self.de[k]),
               misfit_best=float(Z[k,l]),misfit_identity=float(Z[self.ident]))
        if src is not None:
            inside=(self.gA[l]>=self.A['gate'][0])&(self.gA[l]<=self.A['gate'][-1])
            ok=inside&src[self.J[l]]&src[self.J[l]+1]
            r.update(n_source_out=int((~ok).sum()),n_target_out=int((~dst[self.gs]).sum()),
                     n_registration_out=int((~inside).sum()))
        return r
    def reference(self,A,B,ij):
        # Literal, slow interpolation and column-by-column normalization. No CUDA code.
        def prep(x):
            z=x-self.Q@(self.Q.T@x)
            return z/(np.linalg.norm(z,axis=0,keepdims=True)+1e-30)
        T=prep(B[np.ix_(self.bs,self.gs)])
        scores=[]
        for i,j in ij:
            X=np.array([np.interp(self.v+self.de[i],self.A['bias'],col) for col in A.T]).T
            L=self.J[j];w=self.W[j]
            U=prep(X[:,L]*(1.-w)+X[:,L+1]*w)
            scores.append(np.mean(1.-np.maximum(0,(U*T).sum(0))**2))
        return np.array(scores)
    def score(self,A,B,xp):
        # Affine background projection and gate interpolation commute. Normalization does not.
        cast=lambda a:xp.asarray(a,dtype=xp.float64)
        n=len(A);nc=len(self.g);na=A.shape[2];ne=len(self.de);nj=len(self.J)
        Q=cast(self.Q);i=xp.asarray(self.I);e=cast(self.E)
        A=cast(A)
        X=A[:,i,:]*(1.-e[None,:,:,None])+A[:,i+1,:]*e[None,:,:,None]
        X=xp.ascontiguousarray(X.transpose(0,1,3,2)).reshape(n*ne,na,-1)
        X-=((X@Q)@Q.T)
        T=cast(B[:,self.bs,:][:,:,self.gs].transpose(0,2,1))
        T-=((T@Q)@Q.T)
        T/=xp.sqrt((T*T).sum(2,keepdims=True))+1.e-30
        N=(X*X).sum(2)
        P=(X[:,1:]*X[:,:-1]).sum(2)
        R=T[:,None]@X.reshape(n,ne,na,-1).transpose(0,1,3,2)
        if xp is np:
            Z=np.empty((n*ne,nj))
            cols=np.arange(nc)[None,:]
            for k in range(n*ne):
                dot=R.reshape(-1,nc,na)[k]
                for b in range(0,nj,64):
                    L=self.J[b:b+64];a=self.W[b:b+64]
                    num=dot[cols,L]*(1.-a)+dot[cols,L+1]*a
                    den=N[k,L]*(1.-a)**2+N[k,L+1]*a**2+2*a*(1.-a)*P[k,L]
                    Z[k,b:b+64]=1.-(np.maximum(num,0.)**2/np.maximum(den,1.e-60)).mean(1)
            return Z.reshape(n,ne,nj)
        Z=xp.empty((n*ne,nj),dtype=xp.float64)
        kernel=xp.RawKernel(KERNEL,'loss')
        kernel((nj,n*ne),(128,),(xp.ascontiguousarray(R),xp.ascontiguousarray(N),xp.ascontiguousarray(P),
                    xp.asarray(self.J),cast(self.W),Z,*[np.int32(k) for k in (nc,na,nj)]))
        event=xp.cuda.Event(block=True,disable_timing=True);event.record();event.synchronize()
        return Z.get().reshape(n,ne,nj)

def check_measurements(h,devices,path):
    with open(path) as f:known=json.load(f)['registration'][h.key]
    A=h.A['didv'];B=h.B['didv']
    rng=np.random.default_rng(SEED)
    sample=[h.ident]+[(rng.integers(len(h.de)),rng.integers(len(h.J))) for _ in range(57)]
    report=dict(n_col=int(h.gs.sum()),bias_count=int(h.bs.sum()),pivot_V=float(h.g0),n_candidates=len(h.de)*len(h.J))
    assert report['n_col']==known['n_col']
    scores={}
    for dev in devices:
        if dev is None:
            Z=h.score(A[None],B[None],np)[0]
        else:
            import cupy as cp
            with cp.cuda.Device(dev):
                cp.get_default_memory_pool().set_limit(size=1250*2**20)
                Z=h.score(A[None],B[None],cp)[0]
        r=h.decode(Z)
        for k,v in r.items():np.testing.assert_allclose(v,known[k],atol=5.e-10,rtol=0.)
        scores[str(dev)]=Z
    first=scores[str(devices[0])]
    sample.append(np.unravel_index(first.argmin(),first.shape))
    ref=h.reference(A,B,sample)
    err=max(float(np.max(abs(ref-[z[i,j] for i,j in sample]))) for z in scores.values())
    diff=max(float(np.max(abs(first-z))) for z in scores.values())
    assert err<5e-10 and diff<5e-10 and np.isfinite(first).all()
    report.update(h.decode(first))
    report.update(checks=len(sample),cpu_reference_max_error=err,across_devices_max_error=diff)
    return report

def params(p,rng):
    q=nuisance_off()
    sg=lambda:rng.choice([-1.,1.])
    q.update(V_cnp=p['V_cnp']+rng.uniform(-1,1),dV_per_nu=p['dV']*(1+rng.uniform(-.04,.04)),
        dE0=rng.uniform(-1.5,1.5),gamma_tip=rng.uniform(-.5,.5),sigma_E=rng.uniform(0.,2.),
        sigma_nu=rng.uniform(0.,.03),r_cf=rng.uniform(0.,.3),kappa=sg()*.15*rng.uniform(.7,1.3),
        c1=sg()*1.e-3*rng.uniform(.7,1.3),c2=sg()*5.e-6*rng.uniform(.7,1.3),p_glitch=.02,
        current_noise=.005,noise_white=.035,noise_floor=.012,noise_pink=.01,col_jitter=.05)
    return q

def configuration(h,seed,arm):
    rng=np.random.default_rng(seed)
    q0=params(h.A,rng);q1=params(h.B,rng)
    if arm=='ideal':
        q0=nuisance_off()
        q0.update(V_cnp=h.A['V_cnp'],dV_per_nu=h.A['dV'],r_cf=.15)
        q1=q0.copy()
    if arm=='shared':q1=q0.copy()
    if arm=='imposed':
        d,s,de=IMPOSED[h.key]
        q0['gamma_tip']=0.
        q1.update(gamma_tip=0.,V_cnp=h.g0-(h.g0+d-q0['V_cnp'])/s,dV_per_nu=q0['dV_per_nu']/s,dE0=q0['dE0']-de)
        test=gate_to_nu(h.g,q1['V_cnp'],q1['dV_per_nu'])
        np.testing.assert_allclose(q0['V_cnp']+q0['dV_per_nu']*test,h.g0+(h.g-h.g0)*s+d,atol=1.e-10)
    currents={'wong2020':(-1.,-1.),'oh2021':(-.8,-1.8)}[h.key]
    for j,(p,q) in enumerate([(h.A,q0),(h.B,q1)]):
        if arm=='high_noise':
            for k in ('noise_white','noise_floor','noise_pink','col_jitter'):q[k]*=2.
        q.update(T_exp=p['T_K'],V_mod=p['V_mod'],V_set=-100. if h.key=='wong2020' else -80.,I_set=currents[j])
    return q0,q1

def simulated(c,p,q,mode,seed,noise):
    v=p['bias'];g=p['gate']
    e=np.unique(np.r_[np.arange(q['V_set'],v.min(),.25),v])
    assert e[0]==q['V_set'] and np.array_equal(e[np.searchsorted(e,v)],v)
    nu=gate_to_nu(g,q['V_cnp'],q['dV_per_nu'],q['c_nl'])
    keep=(nu>=c.nu[0]-1.e-8)&(nu<=c.nu[-1]+1.e-8)
    m,kw=render_rows(c,q,g) if mode=='linear' else (c,q)
    with np.errstate(over='ignore'):
        obs=make_pseudo(m,kw,Grid(e,g),np.random.default_rng(seed),max_nu_gap=.301,clip_gate=False,noise=noise)
    x=obs['didv'][np.searchsorted(e,v)]
    assert np.isfinite(x).all()
    return x,keep

def experiment(h,lib,mode,arm,k,u):
    seed=[SEED,list(PAIRS).index(h.key),k]
    q0,q1=configuration(h,seed+[0],arm)
    data=[];masks=[]
    for i,(p,q,j) in enumerate([(h.A,q0,k),(h.B,q1,k),(h.B,q1,u)]):
        X,keep=simulated(lib.cascade(j),p,q,mode,seed+[i+1],arm!='ideal')
        data.append(X);masks.append(keep)
    return data,masks

def evaluate_maps(h,batch,dev,verify):
    A=np.stack([entry[0][0] for entry in batch for _ in range(2)])
    B=np.stack([entry[0][y+1] for entry in batch for y in range(2)])
    if dev is None:
        Z=h.score(A,B,np)
    else:
        import cupy as cp
        with cp.cuda.Device(dev):
            cp.get_default_memory_pool().set_limit(size=1550*2**20)
            Z=h.score(A,B,cp)
    if verify:
        for i in range(len(Z)):
            ij=[h.ident,np.unravel_index(Z[i].argmin(),Z[i].shape),(0,0),(len(h.de)-1,len(h.J)-1)]
            expected=h.reference(A[i],B[i],ij)
            np.testing.assert_allclose([Z[i][x,y] for x,y in ij],expected,atol=5.e-10,rtol=0.)
    assert np.isfinite(Z).all() and Z.min()>=-1.e-8 and Z.max()<=1.+1.e-8
    return [[h.decode(Z[2*i+y],m[0],m[y+1]) for y in range(2)] for i,(_,m) in enumerate(batch)]

def stats(rows,observed):
    if not rows:return None
    y=np.tile([0,1],len(rows))
    group=np.repeat(np.array([r['family'] for r in rows]),2)
    z=np.array([v['misfit_best'] for r in rows for v in r['results']])
    raw=np.array([v['misfit_identity'] for r in rows for v in r['results']])
    q=[.0,.25,.5,.75,.95,1.]
    return dict(n0=len(rows),n1=len(rows),families=len(set(group)),
          null={str(round(t*100)):float(np.quantile(z[y==0],t)) for t in q},
          null_above=int(np.sum(z[y==0]>=observed)),change_median=float(np.median(z[y==1])),
          misfit_identity_median=float(np.median(raw[y==0])),auc=auc(y,z),macro_auc=float(summarize_groups(y,z,group).mean()),
          identity_auc=auc(y,raw),identity_macro_auc=float(summarize_groups(y,raw,group).mean()))

def paired(a,h,lib,mode,arm,ref):
    P=lib.labels()
    _,fam=np.unique(P[:,1:],return_inverse=True,axis=0)
    adj=neighbours(P)
    observed=ref['misfit_best']
    base=a.out/h.key
    base.mkdir(exist_ok=True,parents=True)
    file=base/(mode+'_'+arm+'.json')
    indices=list(range(len(lib))) if not a.pilot else [0,21,65,84]
    cfg=dict(geometry=h.key,material_ids=indices,mode=mode,arm=arm,seed=SEED,observed=observed)
    if file.exists():
        prev=json.loads(file.read_text())
        assert prev['config']==cfg and len(prev['data'])==len(indices)
        return prev['summary']
    jobs=queue.Queue();out={}
    for i in range(0,len(indices),a.batch):jobs.put(indices[i:i+a.batch])
    def worker(dev):
        count=0
        while True:
            try:ids=jobs.get_nowait()
            except queue.Empty:return count
            nbrs=[int(np.random.default_rng([SEED,k,44]).choice(adj[k])) for k in ids]
            data=[experiment(h,lib,mode,arm,k,j) for k,j in zip(ids,nbrs)]
            scores=evaluate_maps(h,data,dev,a.pilot or ids[0]==0)
            for k,j,res in zip(ids,nbrs,scores):
                out[k]=dict(source=k,target=j,family=int(fam[k]),results=res)
                count+=1
    t=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(a.devices)) as pool:
        counts=list(pool.map(worker,a.devices))
    assert sum(counts)==len(indices) and set(out)==set(indices)
    full=[out[k] for k in indices]
    unclipped=[r for r in full if all(v['n_source_out']==v['n_target_out']==0 for v in r['results'])]
    summary=dict(all=stats(full,observed),unclipped=stats(unclipped,observed),n_clipped=len(full)-len(unclipped))
    write(file,dict(config=cfg,summary=summary,data=full,counts=counts,seconds=time.perf_counter()-t))
    v=summary['all']
    print(utc(),h.key,mode,arm,*[round(v['null'][k],4) for k in ['50','95','100']],v['null_above'],len(unclipped),round(v['macro_auc'],4),flush=True)
    return summary

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--features',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--batch',type=int,default=2)
    parser.add_argument('--devices',default='0,1,2,3')
    parser.add_argument('--pilot',action='store_true')
    a=parser.parse_args()
    if a.pilot:assert 'pilot' in a.out.name
    a.devices=[None] if a.devices=='cpu' else list(map(int,a.devices.split(',')))
    a.out.mkdir(exist_ok=True,parents=True)
    lib=Library();report={}
    for key in PAIRS:
        h=Pair(key);ref=check_measurements(h,a.devices,a.features)
        report[key]=dict(measured=ref)
        for mode in ('linear','nearest'):
            report[key][mode]={}
            arms=['ideal','imposed'] if a.pilot else ARMS
            for arm in arms:
                report[key][mode][arm]=paired(a,h,lib,mode,arm,ref)
    write(a.out/'summary.json',report)
if __name__=='__main__':main()
