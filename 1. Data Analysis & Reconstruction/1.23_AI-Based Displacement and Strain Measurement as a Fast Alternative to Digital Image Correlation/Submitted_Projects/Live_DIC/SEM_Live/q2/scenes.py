"""Paired synthetic images with separate Kinematic and imaging labels."""
import cv2 as cv
import numpy as np
from s1.scenes import texture, motion, X,Y,C,PAD,TEXTURES,N
from motion import coords

KINDS=('control','control','opening','existing','tip','fine','defocus','motion','replacement','fade')
FAMILIES=TEXTURES+('lines',)
MODES=('rigid','uniform','grains','slip','inclusion','neck_bend','wave')
GRID=coords((N,N))


def plan(start,blocks):
    pairs=[(t,k) for t in FAMILIES for k in KINDS]*blocks
    np.random.default_rng(start).shuffle(pairs)
    for i,(t,k) in enumerate(pairs):
        yield start+i,t,k


def lines(r):
    a=r.uniform(-np.pi,np.pi)
    z=np.zeros_like(X)
    for ang in [a,a+np.pi/2+r.uniform(-.12,.12)]:
        pitch=r.uniform(10,44)
        x=X*np.cos(ang)+Y*np.sin(ang)+r.uniform(0,pitch)+r.uniform(.1,2.5)*np.sin(Y/54+X/23)
        d=(x+pitch/2)%pitch-pitch/2
        z+=np.exp(-.5*(d/r.uniform(.65,2.5))**2)
    z+=r.uniform(.1,.8)*cv.GaussianBlur(r.standard_normal(z.shape,dtype='f'),(0,0),1.2)
    return (.48+r.choice([-1,1])*r.uniform(.06,.17)*(z-z.mean())/z.std()).clip(0,1).astype('f')


def scene(seed,t,k):
    rt,rm,r=map(np.random.default_rng,np.random.SeedSequence(seed).spawn(3))
    rand=r.uniform
    src=lines(rt) if t=='lines' else texture(rt,t)
    m=rm.choice(MODES,p=[.25,.15,.2,.15,.1,.1,.05])
    uv,_,_,mode=motion(rm,m)
    dst=GRID+uv[C]
    pos=GRID+PAD-uv[C]
    for _ in range(7):
        pos=GRID+PAD-cv.remap(uv,pos,None,cv.INTER_LINEAR)
    a=src[C].copy()
    b=cv.remap(src,pos,None,cv.INTER_CUBIC)
    jump=np.zeros((N,N),bool)
    loss=blur=np.zeros_like(jump)
    width=0.
    if k in ('opening','existing','tip','fine'):
        # Split in the continuously deformed plane. The tangential coordinate
        # stays fixed, so the two faces have an explicit inverse.
        theta=rand(-np.pi,np.pi)
        n=np.float32([np.cos(theta),np.sin(theta)])
        tangent=np.float32([-n[1],n[0]])
        center=rand(80,160,2).astype('f')
        phase=rand(0,6.28)
        scale=rand(13,60)
        amp=rand(0,scale*.46)
        width=rand(.55,3.2) if k=='fine' else rand(3,19)
        old=rand(.7,6.) if k=='existing' else 0
        def split(x):
            z=x-center
            s=z@tangent
            d=z@n-amp*np.sin(s/scale+phase)-.9*np.sin(s/7+phase)
            taper=np.clip(.15+s/92,0,1) if k=='tip' else np.clip(.8+s/330,.3,1.3)
            return d,taper
        d,h=split(dst)
        jump=(abs(d)<=10+old*h*.5)&(width*h>.42)
        dst=dst+(.5*width*h*np.sign(d))[...,None]*n
        fg=rand(.002,.19) if rand()<.89 else rand(.84,.99)
        def paint(x,d,w):
            alpha=(w/2+.5-abs(d)).clip(0,1)*(w>0)
            return (1-alpha)*x+fg*alpha
        if old:
            a=paint(a,d,old*h)
        d,h=split(GRID)
        back=GRID-(.5*width*h*np.sign(d))[...,None]*n
        b=cv.remap(b,back,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
        b=paint(b,d,(old+width)*h)
        if rand()<.5:
            b+=rand(.02,.23)*np.exp(-((abs(d)-(old+width)*h/2)/5)**2)*h
    sigma=rand(.002,.065)
    # Different gains and noise floors are ordinary acquisition variation.
    a+=r.standard_normal(a.shape,dtype='f')*sigma
    b=b*rand(.75,1.28)+rand(-.08,.08)
    sy=rand(.001,.065) if rand()<.45 else sigma
    global_effect=False
    if k in ('defocus','motion','replacement','fade'):
        center=rand(54,N-54,2).astype('f')
        radii=rand(24,92,2).astype('f')
        global_effect=k in ('defocus','motion') and rand()<.22
        def region(x):
            return np.ones(x.shape[:2],bool) if global_effect else (((x-center)/radii)**2).sum(-1)<1
        alpha=cv.GaussianBlur(region(GRID).astype('f'),(0,0),rand(.8,3))
        if k in ('defocus','motion'):
            blur=region(dst)
            if k=='defocus':
                width=rand(1.6,5.5)
                alt=cv.GaussianBlur(b,(0,0),width)
            else:
                theta=rand(-np.pi,np.pi)
                width=rand(6,22)
                dx,dy=np.rint(.5*width*np.array([np.cos(theta),np.sin(theta)])).astype(int)
                kernel=np.zeros((25,25),'f')
                cv.line(kernel,(12-dx,12-dy),(12+dx,12+dy),1.)
                alt=cv.filter2D(b,-1,kernel/kernel.sum())
        else:
            loss=region(dst)
            if k=='replacement':
                alt=np.roll(b,74,axis=seed%2)
            else:
                alt=rand(.02,.97)+rand(0,.1)*(b-.5)
        b=alpha*alt+(1-alpha)*b
    b+=r.standard_normal(b.shape,dtype='f')*sy
    def capture(x):
        return np.rint(x*255).clip(0,255).astype('u1')
    masks=[z[::10,::10] for z in [jump,loss,blur]]
    info=dict(seed=seed,texture=t,mode=mode,kind=k,width=width,global_effect=global_effect,
              noise_a=sigma,noise_b=sy)
    return capture(a),capture(b),(dst-GRID)[::10,::10],masks,info
