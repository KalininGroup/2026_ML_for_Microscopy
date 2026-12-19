"""Synthetic material maps. Pixels are centred at integer (column,row)."""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import hashlib
import json

import cv2 as cv
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'


@dataclass(frozen=True)
class Case:
    seed: int
    motion: str = 'translation'
    texture: str = 'spots'
    size: int = 256
    u: float = .37
    v: float = -.43
    angle: float = .32
    amplitude: float = 3.
    slip: float = 1.
    width: float = 4.
    scale: float = 1.
    noise: float = .006
    artifact: str = 'none'
    offset: float = 0.
    tip: float = 1.
    bits: int = 8


def axes(c):
    co, si = np.cos(c.angle), np.sin(c.angle)
    return np.float32([[co, si], [-si, co]])


def linear(c):
    if c.motion == 'rotation':
        return axes(c).T
    if c.motion == 'stretch':
        return np.float32([[1+c.amplitude, .25*c.amplitude], [0, 1-.3*c.amplitude]])
    return np.eye(2, dtype='f')


def components(c, s, n):
    # Tangential and normal offsets, then derivatives w.r.t. local s,n.
    z = np.zeros_like(s)
    a, w = c.amplitude, c.width
    if c.motion == 'band':
        t = np.tanh(n/w)
        return a*t/2,z,z,a*(1-t*t)/(2*w),z,z
    if c.motion == 'neck':
        t = np.tanh(s/w)
        return a*t,z,a*(1-t*t)/w,z,z,z
    if c.motion == 'wave':
        k = 2*np.pi/w
        return a*np.sin(k*n),z,z,a*k*np.cos(k*n),z,z
    if c.motion == 'bend':
        return z,a*(s/c.size)**2,z,z,2*a*s/c.size**2,z
    if c.motion == 'cut':
        # Linear tip taper; keep the tangential map monotone on each side.
        t = (c.tip*c.size-s)/32
        side = np.where(n>=0, .5, -.5).astype('f')
        f = np.clip(t,0,1)*side
        df = -side*((t>0)&(t<1))/32
        return c.slip*f,a*f,c.slip*df,z,a*df,z
    if c.motion not in ('rotation','stretch','translation'):
        raise ValueError(c.motion)
    return (z,)*6


def local(c,x,y):
    r = axes(c)
    mid = (c.size-1)/2
    x,y = x-mid,y-mid
    return r[0,0]*x+r[0,1]*y, r[1,0]*x+r[1,1]*y-c.offset


def world(c,s,n):
    r = axes(c).T
    mid = (c.size-1)/2
    n = n+c.offset
    return r[0,0]*s+r[0,1]*n+mid, r[1,0]*s+r[1,1]*n+mid


def forward(c,x,y):
    s,n = local(c,x,y)
    ds,dn,*_ = components(c,s,n)
    xp,yp = world(c,s+ds,n+dn)
    f = linear(c)
    mid = (c.size-1)/2
    return (f[0,0]*(xp-mid)+f[0,1]*(yp-mid)+mid+c.u,
            f[1,0]*(xp-mid)+f[1,1]*(yp-mid)+mid+c.v)


def inverse(c,x,y):
    mid = (c.size-1)/2
    f = np.linalg.inv(linear(c))
    dx,dy = x-mid-c.u,y-mid-c.v
    s,n = local(c,f[0,0]*dx+f[0,1]*dy+mid,f[1,0]*dx+f[1,1]*dy+mid)
    ss,nn = s,n
    if c.motion in ('neck','cut'):
        for _ in range(5):
            ds,_,dss,*_ = components(c,ss,n)
            ss = ss-(ss+ds-s)/(1+dss)
        nn = n-components(c,ss,n)[1]
    elif c.motion in ('band','wave','bend'):
        ds,dn,*_ = components(c,s,n)
        ss,nn = s-ds,n-dn
    gap = (nn>=0)!=(n>=0) if c.motion=='cut' else np.zeros_like(x,bool)
    return *world(c,ss,nn),gap


def material(c):
    y,x = np.indices((c.size,c.size),dtype='f')
    s,n = local(c,x,y)
    xp,yp = forward(c,x,y)
    _,_,a,b,d,e = components(c,s,n)
    r = axes(c)
    grad = np.stack((a,b,d,e),-1).reshape(*x.shape,2,2)
    F = linear(c) @ (np.eye(2,dtype='f')+r.T @ grad @ r)
    E = (F.swapaxes(-1,-2) @ F-np.eye(2,dtype='f'))*.5
    strain = E[..., [0,1,0],[0,1,1]]
    links = np.zeros((*x.shape,2),bool)
    active = (c.motion=='cut') & (s<c.tip*c.size) & (abs(c.amplitude)+abs(c.slip)>0)
    for k,axis in enumerate((1,0)):
        i,j = (slice(None),slice(None,-1)) if k==0 else (slice(None,-1),slice(None))
        links[i,j,k] = (np.diff(n>=0,axis=axis) & (active[i,j] | np.roll(active,-1,axis)[i,j]))
    boundary = links.any(-1)
    boundary[:,1:] |= links[:,:-1,0]
    boundary[1:,:] |= links[:-1,:,1]
    strain[boundary] = np.nan
    jump = np.stack((c.amplitude*np.clip((c.tip*c.size-s)/32,0,1),
                     c.slip*np.clip((c.tip*c.size-s)/32,0,1)),axis=-1)
    jump[~boundary] = np.nan
    return dict(uv=np.stack((xp-x,yp-y),-1), strain=strain,
                jump=jump, links=links, boundary=boundary, normal=r[1],
                side=(n>=0).astype('i1') if c.motion=='cut' else np.zeros(x.shape,'i1'))


def texture(c, factor=2):
    """High-resolution texture shared by all frames of one scene."""
    rng = np.random.default_rng(c.seed)
    size = factor*(c.size+160)
    a = rng.standard_normal((size,size),dtype='f')
    def blur(t, sigma):
        return cv.GaussianBlur(t,(0,0),sigma*factor*c.scale)
    def norm(t):
        return (t-t.mean())/(t.std()+1.e-6)
    if c.texture=='grid':
        r = rng.uniform(-1.3,1.3)
        v,u = np.indices(a.shape,dtype='f')/factor
        s = u*np.cos(r)+v*np.sin(r)+norm(blur(a,10))*1.6
        n = v*np.cos(r)-u*np.sin(r)+norm(blur(a,14))*1.4
        period = rng.uniform(12,26)*c.scale
        lines = np.maximum(np.cos(s*2*np.pi/period),np.cos(n*2*np.pi/period))
        t = norm(np.exp(5*(lines-1)))+.58*norm(blur(a,1.7))
    elif c.texture=='spots':
        t = blur((a>2.18).astype('f'),1.45)
        t = -np.tanh(norm(t)*1.3)
    elif c.texture=='rough':
        t = norm(blur(a,2.7))+.6*norm(blur(a,.8))
    else:
        raise ValueError(c.texture)
    return np.clip(.49+.18*norm(t),.04,.96).astype('f')


def render(c, step=1, tex=None):
    f = 2
    if tex is None:
        tex = texture(c,f)
    out = material(c)
    h = c.size
    Y,X = (np.indices((h*f,h*f),dtype='f')+.5)/f-.5
    def read(x,y):
        return cv.remap(tex, (x+80+.5)*f-.5,(y+80+.5)*f-.5,cv.INTER_CUBIC,
                        borderMode=cv.BORDER_REFLECT_101)
    def drift(y):
        if c.artifact=='scan':
            return 2.5*(y>=h*.54)+.45*np.sin(y*.11)
        if c.artifact=='drift':
            return np.full_like(y,4.0)
        return np.zeros_like(y)
    def lost(x,y):
        return ((x-.60*h)**2+(y-.45*h)**2 < (.155*h)**2) & (c.artifact=='loss')
    xi,yi,gap = inverse(c,X-drift(Y).astype('f'),Y)
    reference = read(X,Y)
    target = read(xi,yi)
    target[gap] = .05
    target[lost(X,Y)] = .58
    if c.artifact=='line':
        target[np.abs(local(c,X,Y)[1])<1.6] = .05
    def camera(a, index, blur):
        a = cv.resize(cv.GaussianBlur(a,(0,0),blur*f),(h,h),interpolation=cv.INTER_AREA)
        if index and c.artifact in ('light','noise'):
            a = a*.73+.19+np.linspace(-.08,.08,h,dtype='f')[None]
        rng = np.random.default_rng([c.seed,42,index])
        sensor_noise = c.noise*(1 if not index or c.artifact!='noise' else 5)
        a += sensor_noise*np.sqrt(.25+1.5*np.maximum(0,a))*rng.standard_normal(a.shape,dtype='f')
        return (np.rint(a.clip(0,1)*(2**c.bits-1))/(2**c.bits-1)).astype('f')
    out['ref'] = camera(reference,0,.52)
    out['cur'] = camera(target,step,1.8 if c.artifact=='blur' else .52)
    y,x = np.indices((h,h),dtype='f')
    xp,yp = x+out['uv'][...,0], y+out['uv'][...,1]
    out['acquisition_dx'] = drift(yp).astype('f')
    xp += out['acquisition_dx']
    out['lost'] = lost(xp,yp)
    out['visible'] = (~out['lost']) & (xp>=0)&(xp<=h-1)&(yp>=0)&(yp<=h-1)
    out['gap_target'] = cv.resize(gap.astype('f'),(h,h),interpolation=cv.INTER_AREA)>.5
    return out


def suite():
    for k,(style,scale) in enumerate([('spots',.85),('grid',1.22),('rough',1.4)]):
        base = Case(22000+100*k,texture=style,scale=scale,bits=8 if k!=1 else 16)
        for i,(label,changes) in enumerate([
            ('rest',dict(u=0,v=0)),('subpixel',{}),('large',dict(u=22.4,v=-13.8)),
            ('limit',dict(u=-31.4,v=27.1)),('rotation',dict(motion='rotation',angle=.075)),
            ('stretch',dict(motion='stretch',amplitude=.026)),('bend',dict(motion='bend',amplitude=12)),
            ('wave',dict(motion='wave',width=48,amplitude=.5)),('neck',dict(motion='neck',width=22)),
            ('band',dict(motion='band',width=2)),('open',dict(motion='cut',amplitude=4.,slip=0)),
            ('slide',dict(motion='cut',amplitude=0.,slip=4.)),('tip',dict(motion='cut',tip=.18)),
            ('tiny',dict(motion='cut',amplitude=.5,slip=0)),
            *[(name,dict(artifact=name)) for name in ('line','noise','light','blur','loss','drift','scan')],
            ('mixed',dict(u=12.4,v=-8.2,motion='cut',amplitude=6,artifact='noise',noise=.008))
        ]):
            yield style+'_'+label, replace(base,seed=base.seed+(0 if 9<=i<=14 or label=='scan' else i+1),**changes)


def sequence():
    for i in range(12):
        # Same texture and reference. First narrow a band, then let a cut advance.
        if i<5:
            yield Case(29001,'band',u=i*.67,v=-i*.45,width=18-4*i,amplitude=.5*i)
        else:
            yield Case(29001,'cut',u=i*.67,v=-i*.45,amplitude=.52*i,
                       slip=2.,tip=-.20+.13*(i-5),artifact='loss' if i in (9,10) else 'none')


def load_external():
    d=loadmat(DATA/'external'/'pair.mat')
    y,x=np.indices(d['ref'].shape)
    u,v=d['u'].item(),d['v'].item()
    return dict(ref=d['ref'].astype('f')/255,cur=d['cur'].astype('f')/255,
                uv=np.broadcast_to([u,v],(*x.shape,2)).astype('f'),
                visible=(x+u>=0)&(x+u<=x.shape[1]-1)&(y+v>=0)&(y+v<=x.shape[0]-1),
                strain=np.zeros((*x.shape,3),'f'),boundary=np.zeros_like(x,bool),
                lost=np.zeros_like(x,bool), acquisition_dx=np.zeros_like(x,'f'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    root=DATA/'locked'
    root.mkdir(exist_ok=True,parents=True)
    records={}
    cases=list(suite())+[(f'seq_{i:02}',case) for i,case in enumerate(sequence())]
    for name,c in cases+[('matlab',None)]:
        fields=render(c,int(name[-2:])+1 if name.startswith('seq_') else 1) if c else load_external()
        target=root/(name+'.npz')
        if not target.exists():
            np.savez_compressed(target,**fields)
        else:
            with np.load(target) as old:
                if set(old.files)!=set(fields) or any(not np.array_equal(old[k],v,equal_nan=True) for k,v in fields.items()):
                    raise ValueError(f'Fixture already exists and differs: {name}')
        records[name]=dict(case=asdict(c) if c else None,sha256=sha(target))
    path=DATA/'test_manifest.json'
    if path.exists() and json.loads(path.read_text())!=records:
        raise ValueError("Frozen manifest differs")
    path.write_text(json.dumps(records,indent=2))
    print(len(records),'frozen test pairs',sha(path))


if __name__=='__main__':
    freeze()
