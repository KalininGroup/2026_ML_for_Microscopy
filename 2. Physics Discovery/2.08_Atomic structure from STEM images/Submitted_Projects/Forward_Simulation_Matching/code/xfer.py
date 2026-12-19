import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, itertools, re
from collections import Counter, defaultdict
from scipy.interpolate import interp1d
from stemsim import Z, parse_answer, gauss, lor2
class Rend:
    def __init__(s,n=256,px=0.05,power=1.7,gw=0.5,lw=0.5,ratio=0.5,nbins=100):
        s.n,s.px,s.power=n,px,power; s.m=int(np.ceil(5/px)); m=s.m
        x=np.fft.fftfreq(n)*n*px; r=np.sqrt(x[:,None]**2+x[None]**2)
        xx=np.linspace(0,4*lw,nbins); prof=gauss(xx,gw)+ratio*lor2(xx,lw); prof/=prof.max()
        it=interp1d(xx,prof,fill_value=0,bounds_error=False)(r); it=np.fft.fftshift(it); it=np.pad(it,(m,m)); it=np.fft.fftshift(it)
        s.FI=np.fft.rfft2(it); s.S=n+2*m
    def render(s,pos_xy,nums):
        """pos_xy: (k,2) Å in image coords (x=col,y=row); nums atomic numbers."""
        S,m,px=s.S,s.m,s.px; arr=np.zeros((S,S))
        if len(pos_xy):
            r=pos_xy[:,1]/px+m; c=pos_xy[:,0]/px+m; r0=np.floor(r).astype(int); c0=np.floor(c).astype(int); dr=r-r0; dc=c-c0; w=np.asarray(nums,float)**s.power
            ok=(r0>=0)&(r0<S-1)&(c0>=0)&(c0<S-1); r0,c0,dr,dc,w=r0[ok],c0[ok],dr[ok],dc[ok],w[ok]
            for (ri,ci,ww) in ((r0,c0,(1-dr)*(1-dc)),(r0+1,c0,dr*(1-dc)),(r0,c0+1,(1-dr)*dc),(r0+1,c0+1,dr*dc)):
                arr+=np.bincount(ri*S+ci,weights=w*ww,minlength=S*S).reshape(S,S)
        out=np.fft.irfft2(np.fft.rfft2(arr)*s.FI,s=(S,S)); return out[m:-m,m:-m]
def tile(a,b,fxy,t,view,eps=0.6):
    M=np.array([a,b]); Mi=np.linalg.inv(M)
    corners=np.array([[-eps,-eps],[view+eps,-eps],[-eps,view+eps],[view+eps,view+eps]])-t
    fr=corners@Mi; i0,i1=int(np.floor(fr[:,0].min()))-1,int(np.ceil(fr[:,0].max()))+1; j0,j1=int(np.floor(fr[:,1].min()))-1,int(np.ceil(fr[:,1].max()))+1
    ii,jj=np.meshgrid(np.arange(i0,i1+1),np.arange(j0,j1+1),indexing='ij'); org=np.stack([ii.ravel(),jj.ravel()],1)@M
    base=fxy@M; pos=(org[:,None,:]+base[None,:,:]).reshape(-1,2)+t; idx=np.tile(np.arange(len(fxy)),len(org))
    ok=(pos[:,0]>-eps)&(pos[:,0]<view+eps)&(pos[:,1]>-eps)&(pos[:,1]<view+eps); return pos[ok],idx[ok]
def ncc(A,B):
    A=A-A.mean();B=B-B.mean(); return float((A*B).sum()/np.sqrt((A*A).sum()*(B*B).sum()+1e-12))
def fit_translation(R,I,a,b,fxy,nums_site,t0=np.zeros(2),refine=True):
    """coarse: circular xcorr with t=0 render; then exact re-render at that t; returns best t, ncc."""
    view=R.px*(R.n-1)
    pos,idx=tile(a,b,fxy,t0,view); img0=R.render(pos,nums_site[idx])
    A=img0-img0.mean(); B=I-I.mean(); c=np.fft.ifft2(np.fft.fft2(B)*np.conj(np.fft.fft2(A))).real
    k=np.unravel_index(c.argmax(),c.shape); dy,dx=[(v if v<R.n//2 else v-R.n) for v in k]   # I(x) ≈ img0(x-d)
    best=None
    for ox,oy in ((0,0),):
        t=t0+np.array([dx,dy])*R.px
        pos,idx=tile(a,b,fxy,t,view); sc=ncc(R.render(pos,nums_site[idx]),I)
        best=(sc,t)
    if refine:
        sc,t=best; step=R.px*0.5
        for it in range(3):
            improved=False
            for d in ((step,0),(-step,0),(0,step),(0,-step)):
                tt=t+np.array(d); pos,idx=tile(a,b,fxy,tt,view); s2=ncc(R.render(pos,nums_site[idx]),I)
                if s2>sc+1e-5: sc,t,improved=s2,tt,True
            if not improved: step*=0.5
        best=(sc,t)
    return best
def mappings(tc,fc):
    """tc: Counter species->count for template; fc: dict el->reduced count. Return list of dict species->el."""
    ns=sum(tc.values()); nf=sum(fc.values())
    if ns%nf: return []
    k=ns//nf
    if len(tc)!=len(fc): return []
    # required template count for each target element
    need={e:c*k for e,c in fc.items()}
    sp_by=defaultdict(list)
    for s,c in tc.items(): sp_by[c].append(s)
    el_by=defaultdict(list)
    for e,c in need.items(): el_by[c].append(e)
    if {c:len(v) for c,v in sp_by.items()}!={c:len(v) for c,v in el_by.items()}: return []
    groups=[]
    for c in sp_by: groups.append([dict(zip(sp_by[c],p)) for p in itertools.permutations(el_by[c])])
    out=[]
    for combo in itertools.product(*groups):
        m={}; [m.update(g) for g in combo]; out.append(m)
    return out
