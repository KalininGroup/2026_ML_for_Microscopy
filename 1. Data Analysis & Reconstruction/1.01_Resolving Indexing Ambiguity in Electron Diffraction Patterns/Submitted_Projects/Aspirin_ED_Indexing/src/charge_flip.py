"""Ab initio phasing test of the merged list: charge flipping in P1 (Oszlanyi & Suto). Inputs: merged 2/m intensities + cell.
No atoms, no space group. Output: best density map (results/cf_map.npy) and R history."""
import sys,os,json,numpy as np,pandas as pd; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from cell import *
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/results'; setting=sys.argv[1] if len(sys.argv)>1 else 'A'
m=pd.read_csv(f'{R}/aspirin_merged_2m_setting_{setting}.csv'); m=m[m.I>0]
N=(48,28,48)
# expand 2/m asu to full sphere (Laue 2/m from the metric + Friedel)
H=m[['H','K','L']].values; E2=m.I.values; g=m.g.values
sh=np.quantile(g,np.linspace(0,1,11)); b=np.clip(np.searchsorted(sh,g)-1,0,9); E2=E2/np.array([E2[b==k].mean() for k in range(10)])[b]
MODE=os.environ.get('CFMODE','E')
E=np.sqrt(np.minimum(E2,9)) if MODE=='E' else np.sqrt(m.I.values)/np.sqrt(m.I.values).mean()
keep=g>(1/3.0 if os.environ.get('CFLOW','0')=='1' else 0); H,E=H[keep],E[keep]
ops=[np.diag([1,1,1]),np.diag([-1,1,-1]),np.diag([-1,-1,-1]),np.diag([1,-1,1])]
amp={}
for h,e in zip(H,E):
    for M in ops: amp[tuple(M@h)]=e
idx=np.array(list(amp.keys())); A=np.array(list(amp.values())); ix=tuple((idx%np.array(N)).T)
def run(seed,ncyc=3000,dfrac=0.8):
    rng=np.random.default_rng(seed); F=np.zeros(N,complex); ph=rng.uniform(0,2*np.pi,len(A))
    F[ix]=A*np.exp(1j*ph); F[ix]=(F[ix]+np.conj(F[tuple((-idx%np.array(N)).T)]))/2   # hermitian start
    best=(9,None); hist=[]
    for c in range(ncyc):
        rho=np.fft.ifftn(F).real; d=dfrac*rho.std(); rho=np.where(rho<d,-rho,rho); G=np.fft.fftn(rho)
        Gi=G[ix]; k=A.sum()/np.abs(Gi).sum(); r=np.sum(np.abs(k*np.abs(Gi)-A))/A.sum(); hist.append(r)
        F=G*k; F[ix]=A*np.exp(1j*np.angle(Gi)); F[0,0,0]=0
        if r<best[0]: best=(r,np.fft.ifftn(F).real)
    return best,hist
if __name__=='__main__':
    out=[]
    for s in range(int(sys.argv[2]) if len(sys.argv)>2 else 4):
        (r,rho),h=run(s); out.append(dict(mode=MODE,lowcut=os.environ.get('CFLOW','0'),peak_over_sd=float(rho.max()/rho.std()),seed=s,R_min=float(r),R_start=float(np.mean(h[:50])),R_end=float(np.mean(h[-100:])))); print(out[-1],flush=True)
        np.save(f'{R}/cf_map_{setting}_{MODE}{os.environ.get("CFLOW","0")}_{s}.npy',rho.astype(np.float32))
    json.dump(dict(setting=setting,n_unique=len(m),n_p1=len(A),runs=out),open(f'{R}/charge_flip_{setting}_{MODE}{os.environ.get("CFLOW","0")}.json','w'),indent=1)
