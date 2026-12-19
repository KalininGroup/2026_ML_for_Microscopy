"""Planted truth. Spots from a RANDOM fake molecule (not aspirin, CIF never read) are added to real blank frames.
Output: TIFF frames + truth.npz. The analysis reads only the TIFFs."""
import sys,os,numpy as np,gemmi,tifffile
from cell import *
from indexer import Indexer,uncorrect
def fake_F2(seed,H,g,symmetric=False,nat=13,Biso=3.0):
    """|F|^2 of nat random-walk atoms, 4 symmetry copies as in P21/c (truth side only)."""
    rng=np.random.default_rng(seed); A=np.linalg.inv(Bmat(CELL)); x=[rng.random(3)@np.diag(CELL[:3])]   # A: cart->frac
    while len(x)<nat:
        n=x[rng.integers(len(x))]+1.42*(lambda v:v/np.linalg.norm(v))(rng.normal(size=3))
        if min(np.linalg.norm(n-y) for y in x)>1.3: x.append(n)
    X=np.array(x)@A; el=['C']*9+['O']*4; s2=(g/2)**2; F=0
    for e,(u,v,w) in zip(el,X):
        f=np.array([gemmi.Element(e).c4322.calculate_sf(t) for t in s2])*np.exp(-Biso*s2)
        for p in ((u,v,w),(-u,v+.5,-w+.5)): F=F+2*f*np.cos(2*np.pi*(H@np.array(p)))
    I=F**2
    if symmetric:                                   # null plant: intensity invariant under the swap
        d={tuple(h):i for h,i in zip(H,I)}; I=np.array([(d[tuple(h)]+d.get(tuple(SWAP@h),d[tuple(h)]))/2 for h in H])
    return I
def make(out,blanks,centres,n=200,seed=0,dyn=0.5,dose=1.0,P=None,scale=SCALE,jit=0.004,pos=0.6,symmetric=False,fseed=11):
    os.makedirs(out,exist_ok=True); rng=np.random.default_rng(seed); I=Indexer(step=20,scale=scale)
    F2=fake_F2(fseed,I.H,I.g,symmetric); F2=F2/F2.mean(); yy,xx=np.mgrid[:512,:512]; T=[]
    for f in range(n):
        q=rng.normal(size=4); q/=np.linalg.norm(q); a,b,c,d=q
        R=np.array([[a*a+b*b-c*c-d*d,2*(b*c-a*d),2*(b*d+a*c)],[2*(b*c+a*d),a*a-b*b+c*c-d*d,2*(c*d-a*b)],[2*(b*d-a*c),2*(c*d+a*b),a*a-b*b-c*c+d*d]])
        k=rng.integers(len(blanks)); im=blanks[k].astype(float); cen=centres[k]
        qv=I.Q@R.T; ex=qv[:,2]+LAM*I.g**2/2; w=PREC*I.g; t=np.linspace(0,2*np.pi,48,endpoint=False)
        PP=np.exp(-.5*((ex[:,None]+w[:,None]*np.sin(t))/.0025)**2).mean(1)      # rocking curve averaged over the precession circle
        m=PP>.02; J=(F2*PP)[m]*rng.lognormal(0,dyn,m.sum())*rng.lognormal(0,.4)*2500*dose
        A=I.A@(np.eye(2)+rng.normal(0,jit,(2,2))/1.4); p=uncorrect(qv[m,:2]@A.T,cen,P)+cen+rng.normal(0,pos,(m.sum(),2))
        add=np.zeros((512,512))
        for (x,y),j in zip(p,J):
            if not(6<x<505 and 6<y<505): continue
            x0,y0=int(x),int(y); s=np.s_[y0-6:y0+8,x0-6:x0+8]; add[s]+=j/(2*np.pi*1.8**2)*np.exp(-((xx[s]-x)**2+(yy[s]-y)**2)/(2*1.8**2))
        im+=4*rng.poisson(np.clip(add,0,None)/4)
        tifffile.imwrite(f'{out}/{f:04d}.tiff',im.astype(np.uint32)); T.append(R)
    np.savez(out+'_truth.npz',R=np.array(T),H=I.H,F2=F2)
