"""Repeated-scan truth and a two-column evidence score for raw nearest-neighbour spacings. NumPy and SciPy only.
The Zhang 500-frame HAADF series is read from the folder named by ZHANG118 (S2_2.ser, S2.emi),
the Vasudevan and Duscher 25-frame stack from the folder named by VASUDEVAN118 (STO-stack.h5 converted by uncertainty/prepare_stack.py to stack.npy)."""
import os,sys,struct,hashlib
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'trust-118'),str(ROOT/'pairs/evidence/Learned')]
import trust118 as T, tool118
SHA={'S2_2.ser':'31956aed9ca5ba5b477d098d3a0000937c5528d16fe3c4c9d403a3cb1d6b36e3','S2.emi':'714e8f25f94bd0081b96204980e2ddf7631754332365d8a38a134752cfe6f46f'}
PIX=21.763757545821197;OUT=15.625;N=352;BLOCK=25;TEST=(2,7,12,17,22)
MAXSTEP=6;MATCH=2.0;AMBIG=3.0;NODE=3.0;PAD=4;EDGE=8
def frames():
    src=Path(os.environ['ZHANG118'])
    for n,h in SHA.items():assert hashlib.sha256((src/n).read_bytes()).hexdigest()==h,n
    buf=(src/'S2_2.ser').read_bytes();h=struct.unpack_from('<HHHIIIIII',buf);assert h[:7]==(18761,407,528,16674,16722,500,500)
    offs=struct.unpack_from('<500I',buf,h[7]);y,x=np.mgrid[:N,:N];c=[(y-175.5)*OUT/PIX+127.5,(x-175.5)*OUT/PIX+127.5]
    def get(k):
        img=np.frombuffer(buf,dtype='<u2',offset=offs[k]+50,count=65536).reshape(256,256).astype(float)
        return ndi.map_coordinates(img,c,order=3,mode='reflect')
    return get
def stack():
    src=Path(os.environ['VASUDEVAN118'])/'stack.npy';assert hashlib.sha256(src.read_bytes()).hexdigest()=='65f0c0d41d0276bfe512b029b4575627376c431364ac4739471b305bb8bef2b8'
    z=np.load(src,allow_pickle=False);assert z.shape==(25,512,512);return lambda k:np.asarray(z[k],float)
def step(a,b):
    """shift (dy,dx) that moves b onto a, searched within MAXSTEP px, parabolic sub-pixel; None if the peak sits on the search edge"""
    A=np.fft.rfft2(a-a.mean());B=np.fft.rfft2(b-b.mean());c=np.fft.irfft2(A*np.conj(B),s=a.shape)
    m=MAXSTEP;w=np.roll(np.roll(c,m,0),m,1)[:2*m+1,:2*m+1];i,j=np.unravel_index(w.argmax(),w.shape)
    if i in(0,2*m) or j in(0,2*m):return None
    def sub(l,c0,r):
        d=l-2*c0+r;return 0. if d==0 else .5*(l-r)/d
    return np.array([i-m+sub(w[i-1,j],w[i,j],w[i+1,j]),j-m+sub(w[i,j-1],w[i,j],w[i,j+1])])
def register(imgs):
    """cumulative shifts onto the first frame; frames whose step from the last kept frame leaves the search window are dropped"""
    sh={};keys=sorted(imgs);last=keys[0];sh[last]=np.zeros(2)
    for k in keys[1:]:
        s=step(imgs[last],imgs[k])
        if s is None:continue
        sh[k]=sh[last]+s;last=k
    return sh
def lattice(P,amp,shape):
    """affine lattice through the brightest half of the consensus maxima; returns nodes of both sublattices inside the frame"""
    o=np.argsort(-amp)[:len(P)//2];S=P[o];d,ix=cKDTree(S).query(S,k=5);V=(S[ix[:,1:]]-S[:,None]).reshape(-1,2);L=np.hypot(*V.T)
    V=V[(L>.8*np.median(L))&(L<1.2*np.median(L))];ang=np.arctan2(V[:,1],V[:,0])%np.pi;a0=np.median(ang[ang<np.pi/2]) if (ang<np.pi/2).sum()>(ang>=np.pi/2).sum() else np.median(ang[ang>=np.pi/2])-np.pi/2
    near=lambda t:V[np.abs(((ang-t+np.pi/2)%np.pi)-np.pi/2)<.2]
    a=near(a0%np.pi);a=np.median(a*np.sign(a@np.array([np.cos(a0),np.sin(a0)]))[:,None],0);b=near((a0+np.pi/2)%np.pi);b=np.median(b*np.sign(b@np.array([-np.sin(a0),np.cos(a0)]))[:,None],0)
    M=np.column_stack([a,b]);org=S[0]
    for _ in range(3):
        ij=np.rint(np.linalg.solve(M,(S-org).T).T);A=np.column_stack([ij,np.ones(len(S))]);res=S-(ij@M.T+org);ok=np.hypot(*res.T)<4
        sol=np.linalg.lstsq(A[ok],S[ok],rcond=None)[0];M=sol[:2].T;org=sol[2]
    r=np.arange(-40,41);I,J=np.meshgrid(r,r);ij=np.column_stack([I.ravel(),J.ravel()]).astype(float);nodes=np.vstack([ij@M.T+org,(ij+.5)@M.T+org])
    kind=np.r_[np.zeros(len(ij),int),np.ones(len(ij),int)];ok=(nodes>=0).all(1)&(nodes[:,0]<=shape[1]-1)&(nodes[:,1]<=shape[0]-1);return nodes[ok],kind[ok],M
def consensus(get,block,first=None):
    """registered mean of the 20 frames of a block that are not test frames, the lattice-confirmed columns in it, and the test frames' shifts"""
    first=block*BLOCK if first is None else first;ks=[first+i for i in range(BLOCK)];imgs={k:get(k) for k in ks};sh=register(imgs)
    ref=[k for k in ks if k in sh and (k-first) not in TEST];test=[k for k in ks if k in sh and (k-first) in TEST]
    mean=np.mean([ndi.shift(imgs[k],sh[k],order=3,mode='reflect') for k in ref],0)
    sm=ndi.gaussian_filter(mean,1.5);mx=(sm==ndi.maximum_filter(sm,size=9));yy,xx=np.nonzero(mx);P=np.column_stack([xx,yy]).astype(float);amp=sm[yy,xx]
    # centre of mass in a 5x5 window for sub-pixel column positions
    for n,(x0,y0) in enumerate(P.astype(int)):
        if 2<=x0<sm.shape[1]-2 and 2<=y0<sm.shape[0]-2:
            w=sm[y0-2:y0+3,x0-2:x0+3]-sm[y0-2:y0+3,x0-2:x0+3].min();g=np.mgrid[-2:3,-2:3];s=w.sum()
            if s>0:P[n]=[x0+(w*g[1]).sum()/s,y0+(w*g[0]).sum()/s]
    nodes,kind,M=lattice(P,amp,sm.shape);d,j=cKDTree(P).query(nodes);conf=d<=NODE
    margin=EDGE+float(np.max(np.abs([sh[k] for k in sh])))
    return dict(mean=mean,cols=P[j[conf]],kind=kind[conf],unconfirmed=nodes[~conf],nodes=len(nodes),margin=margin,shifts=sh,ref=ref,test=test,imgs=imgs,M=M,
                dropped=[k for k in ks if k not in sh])
def label_sites(raw,shift,C):
    """1 real, 0 spurious, -1 excluded (edge, ambiguous distance or near an unconfirmed node). raw is (x,y) in the test frame."""
    p=raw+shift[::-1];lab=np.zeros(len(raw),int);col=np.full(len(raw),-1)
    if not len(raw):return lab,col
    d,j=cKDTree(C['cols']).query(p);tr=cKDTree(p);dn,jn=tr.query(C['cols']);first=np.zeros(len(raw),bool);first[jn[dn<=MATCH]]=True
    lab[(d<=MATCH)&first]=1;col[(d<=MATCH)&first]=j[(d<=MATCH)&first];lab[(d>MATCH)&(d<=AMBIG)]=-1
    m=C['margin'];h,w=C['mean'].shape;lab[(p<m).any(1)|(p[:,0]>w-1-m)|(p[:,1]>h-1-m)]=-1
    if len(C['unconfirmed']):lab[cKDTree(C['unconfirmed']).query(p)[0]<=NODE+1]=-1
    return lab,col
def gauss(shape,cx,cy,s):
    y,x=np.mgrid[:shape[0],:shape[1]];return np.exp(-((x-cx)**2+(y-cy)**2)/(2*s*s))
def evidence(scaled,a,b,s):
    """n*ln(RSS of the best simpler model / RSS of two columns) minus the BIC penalty for the extra parameters.
    Models on the window around the pair, each with a plane background: no column, one column (centre searched along the segment), two columns at the raw sites.
    Amplitudes are not allowed below zero."""
    x0=int(np.floor(min(a[0],b[0])))-PAD;x1=int(np.ceil(max(a[0],b[0])))+PAD+1;y0=int(np.floor(min(a[1],b[1])))-PAD;y1=int(np.ceil(max(a[1],b[1])))+PAD+1
    x0,y0=max(x0,0),max(y0,0);w=scaled[y0:y1,x0:x1];n=w.size;y,x=np.mgrid[:w.shape[0],:w.shape[1]];B=np.column_stack([np.ones(n),x.ravel(),y.ravel()]);v=w.ravel()
    def rss(cols):
        A=np.column_stack([B]+[c.ravel() for c in cols]);c=np.linalg.lstsq(A,v,rcond=None)[0]
        if len(cols) and (c[3:]<0).any():
            keep=[k for k in range(len(cols)) if c[3+k]>0];return rss([cols[k] for k in keep]) if len(keep)<len(cols) else float(((v-A@c)**2).sum())
        return float(((v-A@c)**2).sum())
    r0=rss([]);ga=gauss(w.shape,a[0]-x0,a[1]-y0,s);gb=gauss(w.shape,b[0]-x0,b[1]-y0,s);r2=rss([ga,gb])
    r1=min(rss([gauss(w.shape,a[0]-x0+t*(b[0]-a[0]),a[1]-y0+t*(b[1]-a[1]),s)]) for t in np.linspace(0,1,9))
    # two columns add two parameters to the plane; one column with a searched centre has as many parameters as two fixed ones
    e0=n*np.log(max(r0,1e-300)/max(r2,1e-300))-2*np.log(n);e1=n*np.log(max(r1,1e-300)/max(r2,1e-300))
    return min(e0,e1)
def score_frame(img,shift,C,s):
    """one row per changed spacing with both endpoints labelled: label, evidence score and the comparison scores"""
    det=T.detect(img);sg=T.signals(det);e=sg['e'];lk=sg['link'];lab,col=label_sites(det['raw'],shift,C)
    lo,hi=np.percentile(img,[1,99]);scaled=(img-lo)/max(hi-lo,1e-12);first=ndi.gaussian_filter(img,1.)
    ff=T.starter_fast.predict(first,0.,4,T.CUT)['xy']
    rows=[];m=tool118.model();tool=tool118.score(sg['X'],m) if len(e) else np.empty(0)
    back=T.links(det['raw'],ff)
    for k,(i,j) in enumerate(e):
        if sg['length'][k]<=T.LINK or (lk[i]>=0 and lk[j]>=0):continue
        if lab[i]<0 or lab[j]<0:rows.append(dict(excluded=True));continue
        real=bool(lab[i]==1 and lab[j]==1 and col[i]!=col[j])
        rows.append(dict(excluded=False,real=real,evidence=evidence(scaled,det['raw'][i],det['raw'][j],s),tool=float(tool[k]),confidence=float(sg['X'][k,0]),margin=float(np.clip(sg['X'][k,1],-.25,1.75)),
            agreement=float(-sg['X'][k,2]),length=float(sg['length'][k]),returns=float((lk[i]>=0 or back[i]>=0) and (lk[j]>=0 or back[j]>=0))))
    return rows,dict(raw=len(det['raw']),enhanced=len(det['enh']),real_sites=int((lab==1).sum()),spurious_sites=int((lab==0).sum()),excluded_sites=int((lab<0).sum()))
def auc(s,r):
    s=np.asarray(s,float);r=np.asarray(r,bool)
    if r.all() or not r.any():return float('nan')
    o=np.argsort(s,kind='stable');rk=np.empty(len(s));rk[o]=np.arange(1,len(s)+1)
    for v in np.unique(s[np.r_[False,np.diff(s[o])==0][np.argsort(o)]]) if len(s)>1 else []:
        q=s==v;rk[q]=rk[q].mean()
    return float((rk[r].sum()-r.sum()*(r.sum()+1)/2)/(r.sum()*(~r).sum()))
