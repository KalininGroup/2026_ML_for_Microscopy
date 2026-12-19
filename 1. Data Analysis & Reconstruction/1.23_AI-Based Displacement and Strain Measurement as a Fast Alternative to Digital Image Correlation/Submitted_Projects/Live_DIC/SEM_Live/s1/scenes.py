"""Forward displacement in reference pixels. No input files."""
import cv2 as cv
import numpy as np

N, PAD = 240, 24
SHAPE = (N+2*PAD,)*2
Y,X = np.indices(SHAPE,dtype='f')-PAD
C = np.s_[PAD:-PAD,PAD:-PAD]
TEXTURES = ('spray','islands','particles','etched','jittered')
COUNTS = dict(rigid=4,uniform=3,grains=4,slip=3,inclusion=2,neck_bend=2,opening=1,wave=1)


def plan(seed,blocks):
    cases=[(t,m) for t in TEXTURES for m,k in COUNTS.items() for _ in range(k)]*blocks
    np.random.default_rng(seed).shuffle(cases)
    for i,(t,m) in enumerate(cases):
        yield seed+i,t,m


def cells(r,spacing):
    mask=np.ones(SHAPE,'u1')
    mask[tuple(r.integers(0,len(X),(2,int(X.size/spacing**2))))]=0
    return cv.distanceTransformWithLabels(mask,cv.DIST_L2,5,labelType=cv.DIST_LABEL_PIXEL)[1]


def texture(r,t):
    rand=r.uniform
    s=rand(.8,2.4)
    noise=lambda:r.standard_normal(SHAPE,dtype='f')
    blur=lambda z,w:cv.GaussianBlur(z,(0,0),w)
    if t=='spray':
        z=np.zeros(SHAPE,'f')
        n=int(X.size*rand(.09,.27)/s**2)
        for x,y,d,e,v in zip(*r.integers(0,len(X),(2,n)),
                             r.lognormal(np.log(s),.52,n),r.uniform(.45,1,n),r.uniform(.5,1,n)):
            cv.ellipse(z,(int(x),int(y)),(max(1,round(d)),max(1,round(d*e))),x*y%180,0,360,float(v),-1)
    elif t=='islands':
        z=blur(noise(),s)
        z=(z>rand(-.4,.95)*z.std()).astype('f')
    elif t=='particles':
        z=noise()
        z=blur(np.maximum(z-rand(.8,1.9),0),.55*s)*(1+np.tanh(blur(noise(),6)*11))
    elif t=='etched':
        labels=cells(r,5*s)
        z=r.random(labels.max()+1,dtype='f')[labels]
        z-=rand(.3,1.2)*(cv.dilate(z,None)!=cv.erode(z,None))
    else:
        pitch=rand(4,7)*s
        a=rand(0,np.pi)
        z=np.zeros(SHAPE,'f')
        for v in (a,a+np.pi/2):
            d=X*np.cos(v)+Y*np.sin(v)+blur(noise(),5)*rand(8,38)
            z+=((d+pitch/2)%pitch-pitch/2)**2
        z=np.exp(-z/(2*s*s))*(1+blur(noise(),2)*3)
    z=blur(z,rand(.4,1.35)) + rand(.02,.3)*z.std()*blur(noise(),.75)
    return (.5+r.choice([-1,1])*rand(.075,.225)*(z-z.mean())/max(z.std(),1e-6)).clip(0,1).astype('f')


def motion(r,m):
    rand=r.uniform
    a=rand(-np.pi,np.pi)
    c,s=np.cos(a),np.sin(a)
    x,y=X-119.5,Y-119.5
    p,q=c*x+s*y,-s*x+c*y
    h=p-rand(-55,55)
    sign=r.choice([-1.,1.])
    u,v=0*p,0*q
    jump=np.zeros(SHAPE,bool)
    mode=m
    if m=='rigid':
        if r.random()<.5:
            mode='rotation'
            a=rand(-.03,.03)
            u,v=(np.cos(a)-1)*p-np.sin(a)*q,np.sin(a)*p+(np.cos(a)-1)*q
        else:
            mode='translation'
    elif m=='uniform':
        e=sign*10**rand(-3,-1.45)
        u,v=e*p+rand(-.013,.013)*q,-rand(.22,.5)*e*q
    elif m=='grains':
        labels=cells(r,rand(24,62))
        w=rand(4,14)
        def variation():
            z=cv.GaussianBlur(r.uniform(-1,1,labels.max()+1).astype('f')[labels],(0,0),w)
            return z*rand(.16,1.15)
        u,v=p*rand(-.016,.016)+variation(),variation()
    elif m=='slip':
        for _ in range(r.integers(1,4)):
            v+=sign*rand(.14,1.3)*np.tanh((h+rand(-32,32))/rand(3,18))
    elif m=='inclusion':
        k=q-rand(-55,55)
        radius=rand(12,48)
        e=sign*rand(.005,.026)
        factor=rand(-.85,1.7)/(1+(h*h+k*k)/radius**2)
        u,v=e*(p+factor*h),-.35*e*(q+factor*k)
    elif m=='neck_bend':
        if r.random()<.5:
            mode='neck'
            w=rand(14,48)
            e=rand(.012,.056)
            u=.006*p+e*w*np.tanh(h/w)
            v=-.45*q*(.006+e/np.cosh(h/w)**2)
        else:
            mode='bend'
            k=sign*rand(.00004,.00018)
            u,v=-k*p*q,.5*k*p*p
    elif m=='opening':
        width=rand(.6,4)
        u=.5*width*np.sign(h)
        jump=np.abs(h)<10
    elif m=='wave':
        v=sign*rand(.15,1.1)*np.sin(2*np.pi*h/rand(46,185))
    else:
        raise ValueError(m)
    uv=np.stack([u*c-v*s,u*s+v*c],-1).astype('f')
    uv*=min(1,7/max(float(abs(uv).max()),1e-6))
    shift=r.uniform(-5,5,2).astype('f')
    uv+=shift
    gap=(np.abs(h-c*shift[0]-s*shift[1])<width/2) if m=='opening' else np.zeros_like(jump)
    return uv,jump,gap,mode


def scene(seed,t,m):
    tr,mr,r=map(np.random.default_rng,np.random.SeedSequence(seed).spawn(3))
    src=texture(tr,t)
    uv,jump,gap,mode=motion(mr,m)
    grid=np.stack([X[C],Y[C]],-1)+PAD
    inv=grid-uv[C]
    for _ in range(7):
        inv=grid-cv.remap(uv,inv,None,cv.INTER_LINEAR)
    assert inv.min()>4 and inv.max()<len(X)-5
    b=cv.remap(src,inv,None,cv.INTER_CUBIC if r.random()<.7 else cv.INTER_LANCZOS4)
    b[gap[C]]=r.uniform(.03,.24)
    b=b*r.uniform(.88,1.12)+r.uniform(-.05,.05)
    sigma=r.uniform(.001,.025) if r.random()<.7 else r.uniform(.025,.075)
    def capture(z):
        return np.rint(255*(z+sigma*r.standard_normal(z.shape))).clip(0,255).astype('u1')
    a,b=capture(src[C]),capture(b)
    meta=dict(seed=seed,texture=t,motion=m,mode=mode,noise=sigma,contrast=float(src.std()))
    return a,b,uv[C][::10,::10],jump[C][::10,::10],meta
