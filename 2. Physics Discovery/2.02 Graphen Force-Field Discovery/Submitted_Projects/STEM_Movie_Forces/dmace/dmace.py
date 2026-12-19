"""MACE + Delta (3-fold Si only): a STEM-fitted three-body term on Si:  E = K * sum_Si sum_{j<k in C neighbours} f_ij f_ik (cos theta_jik - c0)^2
f = smooth cutoff (1 below 2.1 A, cosine to 0 at 2.4 A). Forces by autograd."""
import sys, json, time, os, numpy as np, torch
torch.set_num_threads(1)
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.mixing import SumCalculator
from ase.neighborlist import neighbor_list
from ase.build import graphene
from ase.optimize import FIRE
R1,R2=2.1,2.4
class SiAngle(Calculator):
    implemented_properties=['energy','forces','free_energy']
    def __init__(self,K,c0,**kw): super().__init__(**kw); self.K=K; self.c0=c0
    def calculate(self,atoms=None,properties=['energy'],system_changes=all_changes):
        super().calculate(atoms,properties,system_changes); a=self.atoms
        sy=np.array(a.get_chemical_symbols()); i,j,S=neighbor_list('ijS',a,R2)
        m=(sy[i]=='Si')&(sy[j]=='C'); i,j,S=i[m],j[m],S[m]
        pos=torch.tensor(a.positions,requires_grad=True); cell=torch.tensor(np.array(a.cell))
        E=torch.zeros((),dtype=torch.float64)
        if len(i):
            v=pos[j]-pos[i]+torch.tensor(S,dtype=torch.float64)@cell; r=v.norm(dim=1)
            f=torch.where(r<R1,torch.ones_like(r),0.5*(1+torch.cos(np.pi*(r-R1)/(R2-R1)))); f=torch.where(r>R2,torch.zeros_like(r),f)
            for s in np.unique(i):
                idx=np.nonzero(i==s)[0]
                if len(idx)<3: continue          # only 3-fold Si (the pucker); 2-fold edge Si left to MACE
                for p in range(len(idx)):
                    for q in range(p+1,len(idx)):
                        a1,a2=idx[p],idx[q]; c=(v[a1]*v[a2]).sum()/(r[a1]*r[a2]); E=E+self.K*f[a1]*f[a2]*(c-self.c0)**2
        E.backward() if E.requires_grad else None
        F=-pos.grad.numpy() if pos.grad is not None else np.zeros((len(a),3))
        self.results={'energy':float(E),'free_energy':float(E),'forces':F}
_mace=None
def mace():
    global _mace
    if _mace is None:
        from mace.calculators import mace_mp; _mace=mace_mp(model='medium',default_dtype='float64',device='cpu')
    return _mace
def calc_for(K,c0): return mace() if K==0 else SumCalculator([mace(),SiAngle(K,c0)])
A=2.4718; ACC=A/np.sqrt(3)
def sheet(n=6):
    g=graphene(a=A,size=(n,n,1),vacuum=8.0); g.pbc=True; return g
def setsi(g,idx):
    s=list(g.get_chemical_symbols())
    for k in idx: s[k]='Si'
    g.set_chemical_symbols(s)
    for k in idx: g.positions[k,2]+=0.3
def hole(n=6):
    g=sheet(n); cen=g.cell[0]/2+g.cell[1]/2
    del g[[k for k in range(len(g)) if np.linalg.norm((g.positions[k]-cen)[:2])<1.76*A]]
    while True:
        i,j=neighbor_list('ij',g,1.2*ACC); d=np.bincount(i,minlength=len(g)); bad=np.nonzero(d<2)[0]
        if len(bad)==0: break
        del g[list(bad)]
    return g,cen
def build(env):
    if env=='lattice':
        g=sheet(); c=g.cell[0]/2+g.cell[1]/2; si=int(np.argmin(np.linalg.norm((g.positions-c)[:,:2],axis=1))); setsi(g,[si]); return g,si,None
    if env=='pair':
        g=sheet(); c=g.cell[0]/2+g.cell[1]/2; si=int(np.argmin(np.linalg.norm((g.positions-c)[:,:2],axis=1))); i,j=neighbor_list('ij',g,1.2*ACC); s2=int(j[i==si][0]); setsi(g,[si,s2]); return g,si,s2
    g,cen=hole(); i,j=neighbor_list('ij',g,1.2*ACC); d=np.bincount(i,minlength=len(g)); P=g.positions; edge=np.nonzero(d==2)[0]
    nbs=lambda k:[int(jj) for ii,jj in zip(i,j) if ii==k]
    cand=[k for k in edge if any(n in edge for n in nbs(k))] if env=='edge' else [k for k in range(len(g)) if d[k]==3 and any(n in edge for n in nbs(k))]
    si=min(cand,key=lambda k:(P[k]-cen)[1]**2-(P[k]-cen)[0]); setsi(g,[si]); return g,si,None
def ratio(at,si):
    sy=np.array(at.get_chemical_symbols()); i,j,d,D=neighbor_list('ijdD',at,2.15)
    m=(i==si)&(sy[j]=='C'); sic=np.linalg.norm(D[m][:,:2],axis=1).mean()
    ic,jc,dc,Dc=neighbor_list('ijdD',at,1.75); mid=at.positions[ic]+Dc/2; deg=np.bincount(ic,minlength=len(at))
    dsi=np.linalg.norm((mid-at.positions[si])[:,:2],axis=1)
    keep=(sy[ic]=='C')&(sy[jc]=='C')&(dsi>4.0)&(deg[ic]==3)&(deg[jc]==3)
    ref=np.median(np.linalg.norm(Dc[keep][:,:2],axis=1)); return float(sic/ref)
def angles(at,si):
    sy=np.array(at.get_chemical_symbols()); i,j,D=neighbor_list('ijD',at,2.15); v=D[(i==si)&(sy[j]=='C')]
    return [float(np.degrees(np.arccos(np.dot(v[p],v[q])/np.linalg.norm(v[p])/np.linalg.norm(v[q])))) for p in range(len(v)) for q in range(p+1,len(v))]
if __name__=='__main__':
    env,K,c0=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]); t=time.time()
    start=f'start_{env}.xyz'
    from ase.io import read, write
    if os.path.exists(start) and K>0:
        g=read(start); si=int(open(start+'.si').read()); g.positions[si,2]+=float(os.environ.get('LIFT','0.8'))
    else:
        g,si,_=build(env)
    g.calc=calc_for(K,c0); FIRE(g,logfile=None).run(fmax=0.02,steps=2000)
    if K==0: write(start,g); open(start+'.si','w').write(str(si))
    out=dict(env=env,K=K,c0=c0,ratio=ratio(g,si),height=float(g.positions[si,2]-np.median(g.positions[:,2])),angles=angles(g,si),sec=round(time.time()-t))
    print(json.dumps(out),flush=True); open('runs.jsonl','a').write(json.dumps(out)+'\n')
