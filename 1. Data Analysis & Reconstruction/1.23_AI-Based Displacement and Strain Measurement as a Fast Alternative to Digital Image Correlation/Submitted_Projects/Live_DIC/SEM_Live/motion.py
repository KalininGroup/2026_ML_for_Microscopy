"""Two CPU motion estimators. All fields are defined at [0::pitch,0::pitch]."""
from pathlib import Path
import cv2 as cv
import numpy as np

ROOT=Path(__file__).resolve().parent
WEIGHTS=ROOT/'weights'


def coords(shape,pitch=1):
    y,x=np.mgrid[0:shape[0]:pitch,0:shape[1]:pitch]
    return np.stack((x,y),-1).astype('f')


def sample(a,p):
    return cv.remap(a,p.astype('f',copy=False),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)


def resize_grid(a,src_pitch,shape,pitch):
    return sample(a,coords(shape,pitch)/src_pitch)


def clean(a,mask):
    if mask is None:
        return a
    return np.where(mask,a,cv.mean(a,mask=mask.astype('u1'))[0]).astype('f')


def normalize(a):
    s=cv.GaussianBlur(a,(7,7),1.2)
    return ((s-s.mean())/max(s.std(),.01)).astype('f')


def lk_seed(a,b,prior=None):
    def eight(im):
        return np.clip(im*38+127,0,255).astype('u1')
    p=coords(a.shape,16)
    points=p.reshape(-1,2)
    if prior is None and min(a.shape)>=120:
        # A cheap global offset protects LK against locking onto a different
        # period of a repetitive lattice. Keep the seed local if ambiguous.
        h,w=a.shape
        i,j=h//2,w//2
        r=min(160,min(i,j)-40)
        patch=a[i-r:i+r,j-r:j+r]
        search=b[i-r-40:i+r+40,j-r-40:j+r+40]
        scores=cv.matchTemplate(search,patch,cv.TM_CCOEFF_NORMED)
        _,score,_,(x,y)=cv.minMaxLoc(scores)
        if score>.45:
            prior=np.broadcast_to(np.float32([x-40,y-40]),p.shape)
    q,status,_=cv.calcOpticalFlowPyrLK(eight(a),eight(b),points,
           None if prior is None else (p+prior).reshape(-1,2).copy(),winSize=(31,31),
           maxLevel=4 if prior is None else 1,criteria=(3,16,.003),
           flags=0 if prior is None else cv.OPTFLOW_USE_INITIAL_FLOW)
    seed=(q-points).reshape(p.shape)
    ok=status.reshape(p.shape[:2]).astype(bool)&np.isfinite(seed).all(-1)
    seed[~ok]=np.median(seed[ok],axis=0) if ok.any() else 0
    return np.stack([cv.medianBlur(np.ascontiguousarray(seed[:,:,j]),3) for j in (0,1)],-1)


class Encoder:
    """Shared trainable filters and a bounded local cost volume. No LK initialization."""
    def __init__(self):
        import torch
        import torch.nn as nn
        self.torch=torch
        self.net=nn.Sequential(nn.Conv2d(1,16,5,padding=2),nn.SiLU(),
            nn.Conv2d(16,24,5,padding=2),nn.SiLU(),nn.Conv2d(24,32,5,padding=2))
        with np.load(WEIGHTS/'metric.npz') as weights:
            self.net.load_state_dict({k:torch.from_numpy(weights[k]) for k in weights})
        self.net.eval().to(memory_format=torch.channels_last)

    def encode(self,a):
        t=self.torch
        with t.inference_mode():
            x=t.from_numpy(np.ascontiguousarray(a[::4,::4]))[None,None]
            out=t.nn.functional.normalize(self.net(x),dim=1)
            return out[0].permute(1,2,0).contiguous()

    def match(self,ref,cur):
        t=self.torch
        with t.inference_mode():
            h,w,_=ref.shape
            anchor=ref[::4,::4]
            H,W=anchor.shape[:2]
            # Bounded batches avoid a full H x W x candidates x channels tensor.
            base=(np.arange(H)[:,None]*4*(w+18)+np.arange(W)*4).flatten()
            offsets=(np.arange(19)[:,None]*(w+18)+np.arange(19)).flatten()
            search=t.nn.functional.pad(cur,(0,0,9,9,9,9)).view(-1,32)
            parts=[]
            for start in range(0,len(base),768):
                ids=t.from_numpy(base[start:start+768,None]+offsets)
                patches=search.index_select(0,ids.flatten()).view(-1,361,32)
                parts.append(t.bmm(patches,anchor.reshape(-1,32,1)[start:start+768]))
            scores=t.cat(parts).reshape(H,W,361).permute(2,0,1)[None]
            # Pool local evidence to reduce ambiguous periodic matches.
            scores=scores+1.5*t.nn.functional.avg_pool2d(scores,3,1,1,count_include_pad=False)
            idx=scores[0].argmax(0)
            # Local soft decoding reduces jumps from quantizing coarse offsets.
            span=t.arange(361)
            near=((span[:,None,None]%19-idx%19).abs()<=1)&((span[:,None,None]//19-idx//19).abs()<=1)
            weights=t.softmax((scores[0]*5).masked_fill(~near,-1e6),dim=0)
            uv=weights.flatten(1).T @ t.stack((span%19-9,span//19-9),-1).float()
            return (uv.reshape(H,W,2)*4).numpy()


def warp_grid(uv,shape,pitch):
    h,w=shape
    # Pixel-aligned interpolation equivalent to mapping x -> x/pitch.
    dense=cv.resize(np.pad(uv,((0,1),(0,1),(0,0)),mode='edge'),
                    ((uv.shape[1]+1)*pitch,(uv.shape[0]+1)*pitch))
    mid=pitch//2
    dense=dense[mid:mid+h,mid:mid+w]
    if pitch%2==0:
        dense=cv.blur(dense,(2,2),anchor=(1,1))
    dense[:,:,0]+=np.arange(w,dtype='f')[None,:]
    dense[:,:,1]+=np.arange(h,dtype='f')[:,None]
    return dense


def moments(a,b,uv,pitch,window=25):
    """Fixed image features. The two-component update is learned, no linear solve."""
    dense=warp_grid(uv,a.shape,pitch)
    warped=cv.remap(b,dense,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    avg=cv.addWeighted(a,.5,warped,.5,0)
    x=cv.Sobel(avg,cv.CV_32F,1,0,scale=.125)
    y=cv.Sobel(avg,cv.CV_32F,0,1,scale=.125)
    diff=a-warped
    def pool(im):
        return cv.boxFilter(im,-1,(window,window))[::pitch,::pitch].copy()
    xx,xy,yy=pool(x*x),pool(x*y),pool(y*y)
    xt,yt=pool(x*diff),pool(y*diff)
    tt=np.maximum(pool(diff*diff)-pool(diff)**2,0)
    strength=xx+yy+.0001
    va=pool(a*a)-pool(a)**2
    vb=pool(warped*warped)-pool(warped)**2
    corr=(va+vb-tt)/(2*np.sqrt(np.maximum(va*vb,.00001)))
    return np.stack((xt/strength,yt/strength,(xx-yy)/strength,xy/strength,
               np.sqrt(tt/strength),strength,va,vb,corr.clip(-1,1)),axis=-1).clip(-10,10)


class Head:
    def __init__(self,name):
        import torch
        self.torch=torch
        with np.load(WEIGHTS/(name+'.npz')) as file:
            self.weights=[(torch.from_numpy(file[f'w{i}']),torch.from_numpy(file[f'b{i}'])) for i in range(len(file.files)//2)]

    def __call__(self,x):
        t=self.torch
        with t.inference_mode():
            z=t.from_numpy(x)
            for i,(w,b) in enumerate(self.weights):
                z=t.nn.functional.linear(z,w,b)
                if i<len(self.weights)-1:
                    z=t.nn.functional.silu(z,inplace=True)
            return z.numpy()


class Motion:
    def __init__(self,mode,pitch=10):
        if mode not in ('A','B'):
            raise ValueError(mode)
        self.mode,self.pitch=mode,pitch
        self.encoder=Encoder() if mode=='B' else None
        self.head=Head('residual_'+mode)
        self.cached=None

    def reference(self,im,mask=None):
        self.ref=normalize(clean(im,mask))
        if self.encoder:
            self.cached=self.encoder.encode(self.ref)

    def estimate(self,cur,mask=None,history=None,passes=2):
        a,b=self.ref,normalize(clean(cur,mask))
        if a.shape!=b.shape:
            raise ValueError('Reference and target sizes differ')
        if self.encoder:
            seed=self.encoder.match(self.cached,self.encoder.encode(b))
        else:
            prior=None if history is None else resize_grid(history,self.pitch,a.shape,16)
            seed=lk_seed(a,b,prior)
        first=resize_grid(seed,16,a.shape,self.pitch)
        uv=first.copy()
        for _ in range(passes):
            features=moments(a,b,uv,self.pitch)
            uv+=self.head(features).clip(-4,4)
        return uv,first,moments(a,b,uv,self.pitch),b
