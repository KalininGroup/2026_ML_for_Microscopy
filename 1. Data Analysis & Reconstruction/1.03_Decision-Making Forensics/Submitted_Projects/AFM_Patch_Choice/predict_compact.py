"""A small, self-contained scorer for the 20-option AFM challenge, without microscopy dependencies.
Use the original normalized amplitude patches; do not renormalize every patch independently.
python predict_compact.py --trace 2 --patches candidates.npy
python predict_compact.py --trace 2 --patches candidates.npy --labels selection.npy --save-fit fit.json
Input: npy array (20,20,20) or (N,20,20,20); training labels: (N,) with values 0..19.
Only numpy and scipy are required. No pickle, no network, no GPU.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from scipy.stats import rankdata
from scipy.special import softmax,logsumexp
from scipy.optimize import minimize
TERMS=[['valley_rel','band_purity_rel','ring_fork_3','h_wide_junction','frequency_weighted_peak'],
       ['field_flat_light','center_corner_fine','edge_range','entropy_local','relative_mean','ring_fork_3'],
       ['x_edge_robust','quadrant_coherence','corner_coarse']]
MODE=['rank','z','train']
def g(a,s):return nd.gaussian_filter(a,(0,s,s),mode='reflect')
def avg(a):return a.mean((1,2))
def expd(v):return v[:,None,None]
def highest(a):return a.max((1,2))
def band(mask):
    structure=np.zeros((3,3,3),bool); structure[1]=nd.generate_binary_structure(2,1)
    label,n=nd.label(mask,structure)
    count=np.bincount(label.ravel());count[0]=0
    ix,first=np.unique(label,return_index=True)
    A=np.zeros(len(mask));np.maximum.at(A,first//400,count[ix])
    return A
def fork(b):
    theta=np.arange(24)*np.pi/12.
    shape=np.exp(3j*theta)/len(theta)
    z=np.stack([b[:,3+dy:17+dy,3+dx:17+dx]-b[:,3:17,3:17]
                for dy,dx in zip(np.rint(3*np.sin(theta)).astype(int),np.rint(3*np.cos(theta)).astype(int))],-1)
    return highest(np.maximum(0,z.mean(-1))*abs(z@shape)/np.maximum(.0001,abs(z).mean(-1)))
def periodic(a):
    t=a-expd(avg(a));Y,X=np.indices((20,20));p=np.fft.fftfreq(48)
    fy,fx=np.meshgrid(p,p,indexing='ij');freq=np.hypot(fy,fx)
    keep=(freq>=.10)&(freq<=.38)&((fy>0)|((fy==0)&(fx>0)))
    e=abs(np.fft.fft2(t,s=(48,48),axes=(-2,-1)))[:,keep]**2
    win=e.argmax(1)
    peak=2*e.max(1)/(400*np.sum(t*t,axis=(1,2))+1.e-15)*freq[keep][win]
    wave=np.exp(-2j*np.pi*(expd(fx[keep][win])*X+expd(fy[keep][win])*Y))
    parts=[]
    for y in (0,8):
        for x in (0,8):
            z=t[:,y:y+12,x:x+12];z=z-expd(avg(z))
            h=wave[:,y:y+12,x:x+12]
            parts.append(avg(z*h)/(np.sqrt(avg(z*z))+1.e-10))
    consistency=2*abs(np.mean(parts,axis=0))**2
    return peak,consistency
def corners(b):
    u,v=np.gradient(b,axis=(2,1))
    xx,yy,xy=[g(h,2) for h in (u*u,v*v,u*v)]
    return np.sqrt(np.maximum(0,(xx+yy-np.hypot(xx-yy,2*xy))*.5))
def compute(a,t):
    mu=avg(a);sd=a.std((1,2));r=np.ptp(a,axis=(1,2));mn=a.min((1,2))
    if np.any(sd<=1.e-10):raise ValueError('Constant patches are outside the training distribution.')
    b=g(a,.7)
    if t==0:
        smooth=g(a,.8); mask=(g(smooth,3)-smooth)>.4*expd(sd);area=band(mask)
        val=area*highest(b-a)/np.sqrt(sd)
        pure=area/np.maximum(1,avg(mask)*400)
        xx,yy,xy=[nd.gaussian_filter(a,(0,1.4,1.4),order=(0,u,v)) for u,v in [(0,2),(2,0),(1,1)]]
        j=highest(np.maximum(0,(xx+yy-np.hypot(xx-yy,2*xy))*.5))
        return np.stack([val,pure,fork(b),j,periodic(a)[0]],-1)
    if t==1:
        Y,X=np.indices((20,20))-9.5
        def wt(u,s):
            w=np.exp(-(Y*Y+X*X)/(2*s*s));w/=w.sum()
            return np.sum(u*w,axis=(1,2))
        grad=np.hypot(*np.gradient(b,axis=(2,1)))
        field=wt(grad,7)/np.sqrt(np.maximum(wt(b,7)-mn,1.e-6))
        central=wt(corners(b),4)
        movement=.5*(avg(abs(np.diff(a,axis=1)))+avg(abs(np.diff(a,axis=2))))/r
        h=np.floor((a-expd(mn))/expd(r)*16).astype(int).clip(0,15)
        p=np.stack([avg(h==i) for i in range(16)],axis=-1)
        entropy=-np.sum(p*np.log(np.maximum(p,1.e-20)),1)/np.log(16)
        return np.stack([field,central,movement,entropy,(mu-mn)/r,fork(b)],-1)
    if t==2:
        lo,hi=np.percentile(a,[10,90],axis=(1,2))
        if np.any(hi-lo<1e-10):raise ValueError('Invalid robust contrast for a patch.')
        movement=avg(abs(np.diff(a,axis=2)))/(hi-lo)
        return np.stack([movement,periodic(a)[1],avg(corners(g(a,1.5)))],-1)
    raise ValueError('Trace must be 0, 1, or 2.')
def features(a,t):
    a=np.asarray(a,dtype=float)
    if a.ndim==3:a=a[None]
    if a.ndim!=4 or a.shape[1:]!=(20,20,20) or len(a)==0:raise ValueError("Expected (N,20,20,20) or (20,20,20).")
    if not np.isfinite(a).all() or a.min()<-1.e-6 or a.max()>1+1.e-6:raise ValueError("Expected finite original normalized values in [0,1].")
    z=a.reshape(-1,20,20)
    return np.concatenate([compute(z[j:j+100],t) for j in range(0,len(z),100)]).reshape(len(a),20,-1)
def standard(X,m):
    if m['mode']=='rank':return (rankdata(X,axis=1)-10.5)/np.sqrt(399/12.)
    if m['mode']=='z':return ((X-X.mean(1,keepdims=True))/np.maximum(X.std(1,keepdims=True),1e-9)).clip(-3,3)
    return ((X-np.array(m['mu']))/np.array(m['sigma'])).clip(-4,4)
def train(X,y,t):
    y=np.asarray(y)
    if y.ndim!=1 or y.dtype.kind not in 'iu' or len(y)!=len(X) or y.min()<0 or y.max()>19:raise ValueError('Expected integer winner labels in [0,19], one per round.')
    m={'trace':t,'n_train':len(y),'mode':MODE[t],'terms':TERMS[t]}
    if m['mode']=='train':
        m['mu']=X.mean((0,1)).tolist();m['sigma']=np.maximum(X.std((0,1)),1e-9).tolist()
    z=standard(X,m);target=z[np.arange(len(X)),y].sum(0)
    def loss(w):
        v=z@w
        return (logsumexp(v,axis=1).sum()-target@w+2.5*(w@w),np.einsum('ij,ijk->k',softmax(v,axis=1),z)-target+5*w)
    fit=minimize(loss,np.zeros(z.shape[-1]),jac=True,method='L-BFGS-B',options={'ftol':1e-10,'maxiter':800})
    if not fit.success:raise RuntimeError(fit.message)
    m['weights']=fit.x.tolist()
    return m
def predict(X,m):
    z=standard(X,m);v=z@np.array(m['weights'])
    return v,softmax(v,axis=1)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description='Score 20 original AFM candidates. Candidate IDs are zero-based.')
    ap.add_argument('--trace',type=int,choices=[0,1,2],required=True)
    ap.add_argument('--patches',type=Path,required=True)
    ap.add_argument('--model',type=Path,default=Path(__file__).with_name('compact_weights.json'))
    ap.add_argument('--labels',type=Path)
    ap.add_argument('--save-fit',type=Path)
    arg=ap.parse_args()
    x=features(np.load(arg.patches,allow_pickle=False),arg.trace)
    if arg.labels:
        if not arg.save_fit:ap.error('With --labels provide --save-fit as a new file for the fitted parameters.')
        if arg.save_fit.exists():ap.error('--save-fit must be a new file')
        m=train(x,np.load(arg.labels,allow_pickle=False),arg.trace)
        arg.save_fit.write_text(json.dumps({str(arg.trace):m},indent=2),encoding='utf8')
        print('Saved parameters. Run again without labels on different decisions and pass the new --model.')
    else:
        m=json.loads(arg.model.read_text(encoding='utf-8-sig'))[str(arg.trace)]
        if m['terms']!=TERMS[arg.trace]:raise ValueError('Model does not match feature definitions.')
        s,p=predict(x,m)
        for i,row in enumerate(p):
            print(json.dumps({'round_in_file':i+1,'top3':list(map(int,np.argsort(-row)[:3])),'scores_00_19':np.round(s[i],5).tolist(),'relative_probabilities_00_19':np.round(row,6).tolist()}))

