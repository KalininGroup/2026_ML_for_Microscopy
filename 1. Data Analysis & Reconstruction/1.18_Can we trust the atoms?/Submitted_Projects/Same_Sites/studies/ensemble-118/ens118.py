"""A small ensemble of denoising networks and the scores read from it. Two ways to train it, neither uses a reference position of a test image:
  synthetic  supervised, noisy procedural image -> clean column map (ParticleLocSeg training file)
  blindspot  self-supervised on noisy frames alone, the centre pixel hidden from the network (Noise2Void)
PyTorch for the networks; scoring is NumPy and SciPy."""
import os,sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'ranking-118'),str(ROOT/'repeat-118')]
import rank118 as K
R=K.R;T=K.T
MEMBERS=5;BASE=24;WIN=2;BANK=(.75,1.,1.25,1.5,2.)
DET=(.25,0.)                                 # cutoff and member vote of the ensemble detector; replaced from choice.json when it exists
if (HERE/'choice.json').exists():
    import json as _j;DET=tuple(_j.loads((HERE/'choice.json').read_text())['detector'])
DEV_FRAMES=range(25,75)                      # Zhang blocks 1 and 2, the only repeated-scan frames any network may train on
def scale(x):
    lo,hi=np.percentile(x,[1,99]);return ((x-lo)/max(hi-lo,1e-12)).astype(np.float32)
# ---------------------------------------------------------------- networks
def net(torch):
    nn=torch.nn
    def blk(a,b):return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.LeakyReLU(.1),nn.Conv2d(b,b,3,padding=1),nn.LeakyReLU(.1))
    class U(nn.Module):
        def __init__(s):
            super().__init__();s.e1=blk(1,BASE);s.e2=blk(BASE,2*BASE);s.m=blk(2*BASE,4*BASE);s.d2=blk(6*BASE,2*BASE);s.d1=blk(3*BASE,BASE);s.o=nn.Conv2d(BASE,1,1);s.p=nn.MaxPool2d(2);s.u=nn.Upsample(scale_factor=2,mode='nearest')
        def forward(s,x):
            a=s.e1(x);b=s.e2(s.p(a));c=s.m(s.p(b));b=s.d2(torch.cat([s.u(c),b],1));a=s.d1(torch.cat([s.u(b),a],1));return s.o(a)
    return U()
def augment(torch,x,y,g):
    k=int(torch.randint(0,4,(1,),generator=g));x=torch.rot90(x,k,(2,3));y=torch.rot90(y,k,(2,3))
    if int(torch.randint(0,2,(1,),generator=g)):x=x.flip(3);y=y.flip(3)
    return x,y
def train(kind,data,seed,steps,log=None):
    """data: synthetic -> (images scaled, targets); blindspot -> list of scaled frames. Returns a state dict on the CPU."""
    import torch
    dev=torch.device('cuda');torch.manual_seed(seed);g=torch.Generator().manual_seed(seed);rng=np.random.default_rng(seed)
    m=net(torch).to(dev);opt=torch.optim.Adam(m.parameters(),1e-3);sched=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=steps)
    if kind=='synthetic':
        X,Y=data;idx=rng.permutation(len(X))[:int(.9*len(X))]          # each member sees its own 90% of the scenes
    for it in range(steps):
        if kind=='synthetic':
            b=rng.choice(idx,48);x=torch.from_numpy(X[b])[:,None];y=torch.from_numpy(Y[b])[:,None];x,y=augment(torch,x,y,g);x,y=x.to(dev),y.to(dev)
            loss=((m(x)-y)**2).mean()
        else:
            P=64;xs=[]
            for _ in range(48):
                f=data[rng.integers(len(data))];i,j=rng.integers(0,f.shape[0]-P),rng.integers(0,f.shape[1]-P);xs.append(f[i:i+P,j:j+P])
            y=torch.from_numpy(np.stack(xs))[:,None];y,_=augment(torch,y,y,g);y=y.to(dev)
            mask=(torch.rand(y.shape,generator=g)<.02).to(dev)
            # hidden pixels take the value of a random neighbour within 2 px, never their own
            dy=torch.randint(-2,3,y.shape,generator=g);dx=torch.randint(-2,3,y.shape,generator=g);z=(dy==0)&(dx==0);dx[z]=1
            ii=(torch.arange(P)[None,None,:,None]+dy).clamp(0,P-1).to(dev);jj=(torch.arange(P)[None,None,None,:]+dx).clamp(0,P-1).to(dev)
            nb=y[torch.arange(y.shape[0],device=dev)[:,None,None,None],0,ii,jj];x=torch.where(mask,nb,y)
            loss=(((m(x)-y)**2)*mask).sum()/mask.sum()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
        if log and (it%500==0 or it==steps-1):log('%s seed %d step %d loss %.5f'%(kind,seed,it,float(loss)))
    return {k:v.detach().cpu() for k,v in m.state_dict().items()}
def load(path):
    import torch
    S=torch.load(path,map_location='cpu',weights_only=True);ms=[]
    for s in S:
        m=net(torch);m.load_state_dict(s);ms.append(m.eval().cuda())
    return ms
def apply(ms,img):
    """member outputs for one frame, shape (members, H, W). The frame is scaled as the starter scales it and padded to a multiple of 4."""
    import torch
    x=scale(img);h,w=x.shape;ph,pw=(-h)%4,(-w)%4;x=np.pad(x,((0,ph),(0,pw)),mode='reflect')
    with torch.no_grad():
        t=torch.from_numpy(x)[None,None].cuda();return np.stack([m(t)[0,0,:h,:w].float().cpu().numpy() for m in ms]).astype(np.float64)
# ---------------------------------------------------------------- scores
def peak(D,p):
    """brightest pixel within WIN px of p=(x,y) in map D, its centre of mass in a 5x5 window, and its height on the map's own 50th-to-99th percentile scale"""
    h,w=D.shape;x0,y0=int(round(p[0])),int(round(p[1]));a,b=max(y0-WIN,0),min(y0+WIN+1,h);c,d=max(x0-WIN,0),min(x0+WIN+1,w);win=D[a:b,c:d]
    i,j=np.unravel_index(win.argmax(),win.shape);yy,xx=a+i,c+j;pos=np.array([xx,yy],float)
    if 2<=xx<w-2 and 2<=yy<h-2:
        q=D[yy-2:yy+3,xx-2:xx+3];q=q-q.min();s=q.sum();gy,gx=np.mgrid[-2:3,-2:3]
        if s>0:pos=np.array([xx+(q*gx).sum()/s,yy+(q*gy).sum()/s])
    return pos,float(D[yy,xx])
def norm(D):
    med,hi=np.percentile(D,[50,99]);return (D-med)/max(hi-med,1e-12)
def read(maps,a,b):
    """from a stack of maps: height at the weaker endpoint in each map, and the spacing in each map"""
    H=[];L=[]
    for D in maps:
        pa,ha=peak(D,a);pb,hb=peak(D,b);H.append(min(ha,hb));L.append(float(np.hypot(*(pa-pb))))
    return np.array(H),np.array(L)
def scores(img,maps,a,b):
    """higher means more trusted. maps are the member outputs, already normalised with norm()."""
    H,L=read(maps,a,b);out=dict(ens_height=float(H.mean()),ens_spread=-float(L.std()),ens_z=float(H.mean()/(H.std()+.02)),single_height=float(H[0]),ens_len=float(L.mean()))
    out['mean_height']=float(read([maps.mean(0)],a,b)[0][0])
    x=scale(img).astype(float);bank=[norm(ndi.gaussian_filter(x,s)) for s in BANK];Hb,Lb=read(bank,a,b)
    out.update(bank_height=float(Hb.mean()),bank_spread=-float(Lb.std()));return out
NEW=('ens_height','ens_spread','ens_z','single_height','mean_height','bank_height','bank_spread')
def block_rows(get,b,ms,first=None):
    """the rows of ranking-118 for one block, unchanged, with the new scores added to the measurable ones; and site-level counts for the denoiser table"""
    C=R.consensus(get,b,first);info=dict(block=b,reference_frames=len(C['ref']),test_frames=len(C['test']),nodes=C['nodes'],confirmed=len(C['cols']))
    info['scored']=bool(len(C['ref'])>=15 and len(C['test'])>=3 and len(C['cols'])>=.95*C['nodes']);rows=[];sites=[]
    if info['scored']:
        for k in C['test']:
            img=C['imgs'][k];maps=np.stack([norm(D) for D in apply(ms,img)]);det=T.detect(img);raw=det['raw']
            for r in K.frame_rows(img,C['shifts'][k],C):
                if r['state']=='measurable':r.update(scores(img,maps,raw[r['i']],raw[r['j']]))
                rows.append(dict(r,block=b,frame=k))
            sites.append(dict(site_table(arms(img,maps,*DET),C['shifts'][k],C),block=b,frame=k))
    return rows,info,sites
def arms(img,maps,cut=.25,vote=0.):
    """detections of the fixed finder on raw, on the starter's Gaussian smoothing, and on the ensemble: peaks of the mean member map above cut,
    kept only if every member shows a peak there of at least vote (on each member's own 50th-to-99th percentile scale)"""
    S=T.starter_fast;xy=np.asarray(S.predict(maps.mean(0),0.,4,cut)['xy'],float).reshape(-1,2)
    if vote>0 and len(xy):xy=xy[[min(peak(D,p)[1] for D in maps)>=vote for p in xy]]
    return dict(raw=S.predict(img,0.,4,T.CUT)['xy'],starter=S.predict(img,1.,4,T.CUT)['xy'],ensemble=xy,
                mean_only=S.predict(maps.mean(0),0.,4,1.)['xy'],single=S.predict(maps[0],0.,4,1.)['xy'])   # two controls without the member vote
def site_table(A,shift,C):
    """for each set of detections: columns of the 20-frame mean found, spurious detections, position error, and lattice-neighbour spacings measured with their error"""
    from scipy.spatial import cKDTree
    out={};cols=C['cols'];m=C['margin'];h,w=C['mean'].shape;inside=~((cols<m).any(1)|(cols[:,0]>w-1-m)|(cols[:,1]>h-1-m));tr=cKDTree(cols)
    d,ix=tr.query(cols,k=5);pairs=sorted({(min(i,int(j)),max(i,int(j))) for i in range(len(cols)) if inside[i] for dd,j in zip(d[i,1:],ix[i,1:]) if dd<=1.05*d[i,1] and inside[int(j)]})
    for name,xy in A.items():
        xy=np.asarray(xy,float).reshape(-1,2);lab,col=R.label_sites(xy,shift,C);found={int(c):n for n,c in enumerate(col) if lab[n]==1}
        p=xy+shift[::-1];perr=[float(np.hypot(*(p[n]-cols[c]))) for c,n in found.items() if inside[c]]
        serr=[abs(float(np.hypot(*(xy[found[i]]-xy[found[j]])))-float(np.hypot(*(cols[i]-cols[j])))) for i,j in pairs if i in found and j in found]
        out[name]=dict(columns=int(inside.sum()),found=int(sum(inside[c] for c in found)),spurious=int((lab==0).sum()),excluded=int((lab<0).sum()),position_error_sum=float(np.sum(perr)),
                       pairs=len(pairs),pairs_measured=len(serr),spacing_error_sum=float(np.sum(serr)))
    return out
