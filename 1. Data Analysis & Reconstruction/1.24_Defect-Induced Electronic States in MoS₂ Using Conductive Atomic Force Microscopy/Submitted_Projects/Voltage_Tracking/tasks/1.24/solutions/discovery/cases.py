"""Local engineering fixtures only. Positions are native (row, column)."""
import numpy as np
from scipy.ndimage import gaussian_filter

SPECS = [
    ('zero', 5, 0), ('noise', 12, 0), ('stripes', 17, 0),
    ('single', 11, 1), ('mixed', 21, 4), ('moving', 29, 3),
    ('decoy', 25, 2), ('impulse', 18, 0), ('intermittent', 31, 5),
    ('line', 15, 2), ('smooth', 14, 0), ('faint', 14, 3),
]
def make(name, b, k, seed):
    rng = np.random.default_rng(seed)
    n = 2*b
    y,x = np.indices((256,256),dtype='f')
    p=[]
    while len(p)<k:
        q = rng.uniform(40,216,2)
        if all(np.linalg.norm(q-u)>44 for u in p):
            p.append(q)
    p=np.asarray(p).reshape(k,2)
    s=np.linspace(-1,1,n)
    drift = np.c_[6*np.sin(s*3), 5*s] + rng.normal(0,.42,(n,2))
    if name=='moving':
        drift += np.c_[12*s,11*s]
    xy=p+drift[:,None]+np.sin(s[:,None,None]*4+rng.normal(size=(1,k,2)))*1.3
    visible=np.ones((n,k),bool)
    if name in ('mixed','moving','intermittent','decoy'):
        visible[2*(b//2):2*(b//2+2)]=False
        visible[2:6,0]=False
    if name=='intermittent':
        visible[:b//2*2,1]=False
        visible[b//2*2:,2]=False
        visible[9:15,3]=False
    if name=='decoy':
        visible[28:40,1]=False
    out=[]
    widths=rng.uniform(3.4,8.5,k)
    amps=rng.uniform(.44,1,k)*rng.choice([-1,1],size=k)
    def blob(pos,w):
        return np.exp(-.5*((y-pos[0])**2+(x-pos[1])**2)/w**2)
    texture=gaussian_filter(rng.normal(size=x.shape),4)*.43
    for i in range(n):
        if name=='zero':
            out.append(x*0)
            continue
        z=.075*rng.normal(size=x.shape)+.11*rng.normal(size=(1,256))
        z+=.2*np.sin(x/18+i*.06)+.001*y+.03*rng.normal(size=(256,1))
        z+=gaussian_filter(rng.normal(size=x.shape),2)*.17
        if name=='smooth':
            z=.2*np.sin(x/23+y/28)+.15*np.cos(x/44-y/33)
        if name=='stripes':
            z+=texture+.4*np.sin(.25*x+.13*y)+rng.normal(size=(1,256))
        if name=='impulse':
            z+=5*blob([57,96],.65)
            z+=.8*blob(rng.uniform(30,226,2),5)
            if i in (4,5): z+=blob([150,88],5)
        for j,pos in enumerate(xy[i]):
            amp=amps[j]*(-1 if i//2<b//2 else 1)
            if name=='faint': amp*=.36
            if visible[i,j]: z+=amp*blob(pos,widths[j]*rng.uniform(.90,1.10))
            if name=='decoy' and j==1 and (10<=i<20 or 28<=i<40):
                z+=amp*1.35*blob(pos+[13,-8],5.3)
            if name=='mixed' and i%2==0:
                z+=.8*blob(pos+[-18,9],5)
        if name=='line':
            z+=rng.normal(size=(256,1))+.4*rng.normal(size=(1,256))
            z+=1.2*blob([30,31],6) if i<4 else 0
        out.append(z.astype('f'))
    return np.stack(out),xy,visible
