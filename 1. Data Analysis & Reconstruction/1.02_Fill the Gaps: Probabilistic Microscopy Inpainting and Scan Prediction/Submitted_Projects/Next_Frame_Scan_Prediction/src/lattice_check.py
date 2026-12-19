"""Checks on VALIDATION (STEM_LB) before training: is the lattice input informative, and can it see the hidden pixels?"""
from model import *; import time
net=load("stem_v3"); R=[]; t=0
for k in eval_subset("stem_val",4).key:
    g=images()[k].astype(float)
    for p,f in BENCH:
        m=bench_mask(k,g.shape,p,f,seed=77); x=np.where(m,0,g); pr=prepare(x,m); b=pr[0]*pr[3]+pr[2]; t0=time.time(); q=lattice_part(x,m,b); t+=time.time()-t0
        g2=np.where(m,np.random.default_rng(0).permutation(g.ravel()).reshape(g.shape),g); x2=np.where(m,0,g2); pr2=prepare(x2,m); assert np.array_equal(q,lattice_part(x2,m,pr2[0]*pr2[3]+pr2[2]))   # hidden pixels changed -> same result
        r=predict([net],x,m,1,pre=pr)[0]; e=(g-r)[m]; s=np.c_[q[m],np.ones(m.sum())]; c=np.linalg.lstsq(s,e,rcond=None)[0]
        R.append((p,f,np.corrcoef(q[m],g[m])[0,1],np.corrcoef(r[m],g[m])[0,1],np.corrcoef(q[m],e)[0,1],c[0],10*np.log10((e**2).mean()/((e-s@c)**2).mean()),q[m].std()/g[m].std()))
d=pd.DataFrame(R,columns=["pattern","f","corr(lattice,truth)","corr(stem_v3,truth)","corr(lattice,residual of v3)","slope","best linear gain dB","std ratio"])
print(d.groupby(["pattern","f"],dropna=False).mean().round(3).to_string()); print(d.drop(columns=["pattern","f"]).mean().round(4)); print("s per image",t/len(d))
a=torch.rand(8,1,176,176,device=DEV); r=(a*.5).requires_grad_(); L=lattice_loss(a,r,(torch.rand_like(a)>.5).float()); L.backward(); print("loss check (expected",round(np.log(.25)**2,3),")",L.item(),"finite grad",bool(torch.isfinite(r.grad).all()))
