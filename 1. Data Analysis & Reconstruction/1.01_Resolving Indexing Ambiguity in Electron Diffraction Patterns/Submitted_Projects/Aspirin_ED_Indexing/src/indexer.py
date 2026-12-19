"""Orientation search + refinement against the cell metric. No intensities model, no atoms, no space group."""
import numpy as np, numba as nb
from cell import *
DEL=0.0035      # extra excitation-error tolerance (1/A) beyond the precession cone
NR,NPHI=200,360
def friedel_centre(pk,cx,cy,win=7,sig=1.0):
    """Refine the beam centre from midpoints of spot pairs (+g,-g)."""
    if len(pk)<8: return cx,cy,0.
    p=pk[:,:2]; w=np.minimum(np.log(np.maximum(pk[:,2],1.1)),3); i,j=np.triu_indices(len(p),1)
    m=(p[i]+p[j])/2-[cx,cy]; d=np.hypot(*(p[i]-p[j]).T); k=(np.abs(m).max(1)<win)&(d>25)
    if k.sum()<3: return cx,cy,0.
    m=m[k]; w=(w[i]*w[j])[k]; gx=np.arange(-win,win+.1,.25); X,Y=np.meshgrid(gx,gx)
    V=(w[:,None,None]*np.exp(-((X-m[:,0,None,None])**2+(Y-m[:,1,None,None])**2)/(2*sig**2))).sum(0)
    a=np.unravel_index(V.argmax(),V.shape); sc=(V.max()-np.median(V))/(V.std()+1e-9)
    return cx+X[a],cy+Y[a],sc
def directions(step):
    """Beam directions over the quarter sphere that is unique under the metric pseudo-group 222."""
    n=int(4*np.pi/np.deg2rad(step)**2); i=np.arange(n)+.5
    z=1-2*i/n; ph=np.pi*(1+5**.5)*i; r=np.sqrt(1-z*z); D=np.c_[r*np.cos(ph),r*np.sin(ph),z]
    # crystal Cartesian: x along a*, y along b, z in the a*c* plane (from Bmat)
    return D
def frame_from_dir(d):
    a=np.array([0,1.,0]) if abs(d[1])<.9 else np.array([1.,0,0]); u=np.cross(a,d); u/=np.linalg.norm(u)
    return np.array([u,np.cross(d,u),d])
class Indexer:
    def __init__(s,cell=CELL,step=1.2,dmin_t=1.35,dmin=0.95,scale=SCALE,aniso=(0,0),sdD=(.008,.008)):
        s.sdD=sdD
        s.cell=cell; s.B=Bmat(cell); s.H,s.g=hkls(cell,dmin); s.Q=s.H@s.B.T; s.scale=scale
        e1,e2=aniso; s.A=(np.eye(2)+np.array([[e1,e2],[e2,-e1]]))/scale
        D=directions(step); Ops=[s.B@M@np.linalg.inv(s.B) for M in OPS]
        key=np.array([1.,.0137,.00071]); v=np.stack([(D@O.T)@key for O in Ops]); D=D[v[0]>=v.max(0)-1e-12]; s.D=D
        k=s.g<1/dmin_t; Q=s.Q[k]; g=s.g[k]; R_,P_,W_,off=[],[],[],[0]; s.R0=[]
        for d in D:
            R=frame_from_dir(d); q=Q@R.T; ex=q[:,2]+LAM*g*g/2; m=np.abs(ex)<PREC*g+DEL
            r=g[m]/scale; ph=np.rad2deg(np.arctan2(q[m,1],q[m,0]))%360
            R_.append(r); P_.append(ph); W_.append(np.exp(-1.5*g[m]**2)); off.append(off[-1]+m.sum()); s.R0.append(R)
        s.tr=np.concatenate(R_); s.tp=np.concatenate(P_); s.tw=np.concatenate(W_); s.off=np.array(off); s.R0=np.array(s.R0)
    def polar(s,xy,w):
        pol=np.zeros((NR,NPHI)); r=np.hypot(*xy.T); p=np.rad2deg(np.arctan2(xy[:,1],xy[:,0]))
        for ri,pi,wi in zip(r,p,w):
            sp=max(np.rad2deg(1.6/ri),.9); R=np.arange(max(int(ri)-5,0),min(int(ri)+7,NR)); dp=(np.arange(NPHI)-pi+180)%360-180
            pol[R]=np.maximum(pol[R],wi*np.exp(-(R[:,None]-ri)**2/(2*1.6**2))*np.exp(-dp**2/(2*sp**2)))
        return pol-pol.mean(1,keepdims=True),pol.var(1)
    def search(s,xy,w,ntop=40):
        pol,var=s.polar(xy,w); S=_score(pol,var,s.tr,s.tp,s.tw,s.off); b=S.argmax(1); v=S.max(1); o=np.argsort(-v)[:ntop]
        out=[]
        for i in o:
            f=np.deg2rad(b[i]); c,n=np.cos(f),np.sin(f); out.append(np.array([[c,-n,0],[n,c,0],[0,0,1]])@s.R0[i])
        return out,v[o]
    def predict(s,R,pad=DEL):
        q=s.Q@R.T; ex=q[:,2]+LAM*s.g**2/2; m=np.abs(ex)<PREC*s.g+pad
        return s.H[m],q[m],ex[m],s.g[m],m
    def lin(s,D): return s.A+np.array([[D[0]+D[1],D[2]],[D[2],D[0]-D[1]]])/s.scale
    def llr(s,R,cen,xy,w,sig=1.0,bgf=0.12,D=(0,0,0)):
        """log-likelihood ratio: spot positions from lattice vs azimuthally uniform, given their radii."""
        H,q,ex,g,_=s.predict(R); p=q[:,:2]@s.lin(D).T
        return _llr(xy-cen,w,p,g/s.scale,np.exp(-.5*(ex/(PREC*g+DEL/2))**4),sig,bgf)
    def refine(s,R,xy,w,cen=(0.,0.),n=8,tols=(4,4,3,3,2.5,2,2,2),D=None,sdD=(.008,.008)):
        """Gauss-Newton on rotation(3), centre(2) and per-frame distortion D=(scale,e1,e2) with Gaussian prior widths sdD."""
        cen=np.array(cen,float); D=np.zeros(3) if D is None else np.array(D,float); pr=np.array([1/sdD[0],1/sdD[1],1/sdD[1]])
        rms=9.
        for it in range(n):
            A=s.lin(D); H,q,ex,g,_=s.predict(R,DEL+.004); p=q[:,:2]@A.T+cen
            d2=((xy[:,None]-p[None])**2).sum(-1)+ (40*np.maximum(np.abs(ex)-PREC*g*.8,0)/.01)[None]**2*0.02
            j=d2.argmin(1); ok=d2[np.arange(len(xy)),j]<tols[it]**2
            if ok.sum()<5: return R,cen,D,9.,int(ok.sum())
            j=j[ok]; qq=q[j]; e=(xy[ok]-p[j]); W=np.sqrt(w[ok]); n_=len(j); J=np.zeros((3*n_+5,8)); r=np.zeros(3*n_+5); z=0*qq[:,0]
            Cx=np.c_[z,qq[:,2],-qq[:,1]]; Cy=np.c_[-qq[:,2],z,qq[:,0]]; Cz=np.c_[qq[:,1],-qq[:,0],z]; u=qq[:,:2]/s.scale
            J[:n_,:3]=(A[0,0]*Cx+A[0,1]*Cy)*W[:,None]; J[:n_,3]=W; r[:n_]=e[:,0]*W
            J[n_:2*n_,:3]=(A[1,0]*Cx+A[1,1]*Cy)*W[:,None]; J[n_:2*n_,4]=W; r[n_:2*n_]=e[:,1]*W
            J[:n_,5:]=np.c_[u[:,0],u[:,0],u[:,1]]*W[:,None]; J[n_:2*n_,5:]=np.c_[u[:,1],-u[:,1],u[:,0]]*W[:,None]
            ws=.35*W/(PREC*g[j]*.6+.003); J[2*n_:3*n_,:3]=Cz*ws[:,None]; r[2*n_:3*n_]=-ex[j]*ws
            J[3*n_,3]=J[3*n_+1,4]=.5; r[3*n_]=-cen[0]*.5; r[3*n_+1]=-cen[1]*.5
            for k in range(3): J[3*n_+2+k,5+k]=pr[k]; r[3*n_+2+k]=-D[k]*pr[k]
            x=np.linalg.lstsq(J,r,rcond=None)[0]; th=np.linalg.norm(x[:3])
            if th>.06: x[:3]*=.06/th
            K=np.array([[0,-x[2],x[1]],[x[2],0,-x[0]],[-x[1],x[0],0]]); U,_,V=np.linalg.svd((np.eye(3)+K+K@K/2)@R); R=U@V
            cen=cen+x[3:5]; D=D+x[5:]
        rms=np.sqrt((e**2).sum(1).mean()/2); return R,cen,D,rms,n_
    def index(s,pk,cx,cy,ntop=40,sig=1.0,recentre=True):
        if len(pk)<8: return None
        cx,cy,fs=friedel_centre(pk,cx,cy) if recentre else (cx,cy,0.); xy=pk[:,:2]-[cx,cy]; r=np.hypot(*xy.T); k=(r>10)&(r<1/.95/s.scale); xy=xy[k]
        w=np.clip(np.log(pk[k,2]/2.5),.2,3); w=w/w.mean()
        if len(xy)<8: return None
        C,v=s.search(xy,w,ntop); res=[]
        for R in C:
            R1,c1,D1,rms,n=s.refine(R,xy,w,sdD=s.sdD); L,nm=s.llr(R1,c1,xy,w,sig,D=D1); res.append((L-.5*np.sum((D1/np.array([s.sdD[0],s.sdD[1],s.sdD[1]]))**2),R1,c1,rms,nm,D1))
        res.sort(key=lambda t:-t[0]); L,R,c,rms,nm,D=res[0]
        # best competitor that is a genuinely different lattice (not related by the 4 pseudo-operators)
        Bi=np.linalg.inv(s.B); L2=-1e9
        for t in res[1:]:
            if min(np.degrees(np.arccos(np.clip((np.trace(R.T@t[1]@(s.B@M@Bi))-1)/2,-1,1))) for M in OPS)>3:
                # same pattern turned by 180 deg about the beam is the Friedel mate, not a competitor
                Z=np.diag([-1,-1,1.]); 
                if min(np.degrees(np.arccos(np.clip((np.trace(R.T@Z@t[1]@(s.B@M@Bi))-1)/2,-1,1))) for M in OPS)>4: L2=t[0]; break
        return dict(L=L,L2=L2,R=R,cen=np.array([cx,cy])+c,c0=np.array([cx,cy]),rms=rms,nm=nm,n=len(xy),xy=xy,w=w,c=c,v=v[0],fs=fs,D=D)
    def swapped(s,R,M=SWAP):
        """Orientation that indexes the same spots with h'=M h: B h = R' B M h  ->  R'=R B M^-1 B^-1 (nearest rotation)."""
        U,_,V=np.linalg.svd(R@s.B@np.linalg.inv(M)@np.linalg.inv(s.B)); return U@V
@nb.njit(fastmath=True,cache=True)
def _score(pol,var,tr,tp,tw,off):
    n=len(off)-1; S=np.zeros((n,NPHI),np.float32)
    for i in range(n):
        vv=1e-9
        for j in range(off[i],off[i+1]):
            r=int(tr[j]+.5); p=int(tp[j]+.5)%NPHI
            if r>=NR: continue
            vv+=tw[j]**2*var[r]+2e-4
            row=pol[r]
            for f in range(NPHI-p): S[i,f]+=tw[j]*row[f+p]
            for f in range(NPHI-p,NPHI): S[i,f]+=tw[j]*row[f+p-NPHI]
        S[i]/=np.sqrt(vv)
    return S
@nb.njit(fastmath=True,cache=True)
def _llr(xy,w,p,pr,pw,sig,bgf):
    # for each spot: prob density of its position given its radius. model: predicted spots within the radial band share the mass
    L=0.; nm=0; band=3.0*sig+3
    for i in range(len(xy)):
        r=np.hypot(xy[i,0],xy[i,1]); num=0.; den=1e-3; best=1e9
        for j in range(len(p)):
            dr=r-pr[j]
            if abs(dr)>band: continue
            kr=pw[j]; den+=kr; d2=(xy[i,0]-p[j,0])**2+(xy[i,1]-p[j,1])**2; num+=kr*np.exp(-d2/(2*sig*sig)); 
            if d2<best: best=d2
        # radial-band area = 2*pi*r*2*band ; uniform density = 1/that
        ratio=(num/(den+.3))/(2*np.pi*sig*sig)*(2*np.pi*r*2*band)
        L+=w[i]*np.log(bgf+(1-bgf)*ratio)
        if best<(2.5*sig)**2: nm+=1
    return L,nm
import itertools
MON=[e for e in itertools.product(range(4),repeat=4) if 1<=sum(e)<=3 and e[2]+e[3]>=1]      # monomials cx^a cy^b gx^c gy^d
def design(c,g):
    v=np.c_[np.broadcast_to((np.asarray(c,float)-256)/50,(len(g),2)),np.asarray(g,float)/100]
    return np.stack([np.prod(v**np.array(e),1) for e in MON],1)
def correct(g,c,P):
    """measured spot vector g (px, from beam centre c) -> ideal px. P: polynomial coefficients from calibrate.py"""
    return np.asarray(g,float) if P is None else g-design(c,g)@P
def uncorrect(gi,c,P,n=8):
    if P is None: return np.asarray(gi,float)
    g=np.array(gi,float)
    for _ in range(n): g=gi+design(c,g)@P
    return g
