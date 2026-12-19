"""Only the permitted public camera and command API is used for acquisition."""
import numpy as np
from design import lenses,level_one_coils,lens,coils

EXPOSURE=.00013
BINNING=4

def commands(level):
    if level=='L1':
        return ([(-1,0,d,10,1.) for d in range(3)] +
                [(i,.24,d,6,1.) for i in range(4) for d in range(3)] +
                [(i,.14,0,10,1.) for i in range(4)])
    if level!='L2':
        raise ValueError('L1 and L2 supported')
    ops=[(-1,0,d,10,1.) for d in range(4)]
    ops.extend((i,.21,d,7,1.) for i in range(3,7) for d in range(4))
    ops.extend((i,b*f,d,10,1.) for i,b in [(1,.155),(2,.345)] for d in range(2) for f in [.68,1])
    ops.extend((0,b,0,0,c2) for c2 in [1.,1.6,1.9] for b in [.12,.205])
    return ops

def counts(frame):
    a=frame['image']
    y,x=np.nonzero(a)
    if not len(x):raise ValueError('empty image')
    z=frame['pixel_size_m']*1000*((x+.5-a.shape[1]/2)+1j*(a.shape[0]/2-y-.5))
    return z,a[y,x].astype(float)

def vector(frame):
    z,w=counts(frame)
    order=np.argsort(abs(z));z=z[order];w=w[order]
    if len(z)<5:return None
    idx=1+np.argmax(np.diff(abs(z)))
    off=z[idx:];weights=w[idx:]
    fraction=weights.sum()/w.sum()
    sector=np.rint(np.angle(off/off[weights.argmax()])*2/np.pi).astype(int)%4
    if not .20<=fraction<=.30 or len(np.unique(sector))!=4:return None
    point=np.mean([np.average(off[sector==i],weights=weights[sector==i])*(-1j)**i for i in range(4)])
    return dict(x=point.real,y=point.imag,satellite=fraction)

def capture(camera,level,progress=None):
    """Measure one column without ever requesting instrument truth."""
    nom=camera.nominal()
    start=camera.state()['acquisitions']
    camera.set_specimen(False)
    for name in lens:camera.set_lens(name,0.)
    obs=[]
    def frame():
        return camera.acquire(exposure_s=EXPOSURE,binning=BINNING)
    for i,b,d,amp,c2 in commands(level):
        ls,ds=(lenses,level_one_coils) if level=='L1' else (lens,coils)
        if i>=0:camera.set_lens(ls[i],float(b/nom[ls[i]]['peak_field_T_at_1']))
        if level=='L2':camera.set_lens('c2_lens',c2)
        camera.set_deflector(ds[d],amp,0.)
        im=frame()
        z,w=counts(im)
        # L1 retains the original order of pixel-moment summation.
        if level=='L1':
            v=im['image'].astype(float)
            grid=(np.arange(v.shape[0])+.5-v.shape[0]/2)*im['pixel_size_m']*1000
            cx=v.sum(0)@grid/v.sum();cy=-(v.sum(1)@grid)/v.sum()
            rms=np.sqrt(abs((v.sum(0)+v.sum(1))@grid**2/v.sum()-cx**2-cy**2))
        else:
            c=w@z/w.sum();cx,cy=c.real,c.imag
            rms=np.sqrt(w@abs(z-c)**2/w.sum())
        base=[i,b,d,amp]+([c2] if level=='L2' else [])
        obs.append(base+[cx,cy,rms,w.sum()/im['electrons']]+([0.] if level=='L1' else []))
        camera.set_deflector(ds[d],0.,0.)
        if i>=0:camera.set_lens(ls[i],0.)
        if progress:progress(len(obs))
    rec=dict(nom=nom,obs=obs)
    if level=='L2':
        camera.set_specimen(True);camera.set_lens('c2_lens',1.)
        det=[None]*4
        for i in range(3,7):
            camera.set_lens(lens[i],.21/nom[lens[i]]['peak_field_T_at_1'])
            det.append(vector(frame()))
            camera.set_lens(lens[i],0.)
            if progress:progress(34+i-2)
        rec['det']=det
    end=camera.state()['acquisitions']
    if end-start!=dict(L1=19,L2=38)[level]:raise ValueError('camera count mismatch')
    return rec
