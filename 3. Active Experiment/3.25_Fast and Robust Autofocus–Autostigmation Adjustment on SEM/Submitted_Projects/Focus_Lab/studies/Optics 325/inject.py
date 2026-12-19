"""Fixed microscope scene, linear Gaussian transfer. Units are native image pixels, not DAC steps."""
from shared import *
from concurrent.futures import ProcessPoolExecutor
def kernel(n,theta,t,z):
    # t = alpha A / 2 expressed as pixels. z = alpha defocus / 2 expressed as pixels.
    y,x=np.fft.fftfreq(n)[:,None],np.fft.rfftfreq(n)[None,:]
    u=x*np.cos(theta)+y*np.sin(theta)
    v=-x*np.sin(theta)+y*np.cos(theta)
    return np.exp(-2*np.pi**2*((1+(z+t)**2)*u**2+(1+(z-t)**2)*v**2))
def measure(arr):
    return energies(np.ascontiguousarray(arr))[0:2]
def latent(a,theta,t,z):
    return np.fft.irfft2(np.fft.rfft2(a)*kernel(len(a),theta,t,z),s=a.shape)
def limiting():
    n=388;x=np.arange(n)
    out=[]
    for f in (6,12,24):
        l=np.cos(2*np.pi*x*f/n)
        q=l[:,None]+l[None,:]
        for ratio in [1.,.1]:
            q=l[:,None]*ratio+l[None,:]
            ratios=[]
            for z in [0.,1.5,-1.5]:
                y=latent(q,0.,3.,z)
                e=measure(y)
                if z==0:zero=e
                else:
                    obs=np.exp(e-zero)
                    k=(2*np.pi*f/n*3)**2
                    out.append(dict(cycles=f,contrast=ratio,z=z,k=k,weak_ratio=obs[0],trace_ratio=obs[1],
                        ideal_trace_equal=np.exp(-k/4)*np.cosh(k),ideal_weak_equal=np.exp(-1.25*k)))
    return out
def trial(v):
    a=grid(v).image((0,0,0))
    out=[]
    # Reflect to prevent periodic wrap-around. Omit outer 16 pixels for matched filter support.
    base=np.pad(a.astype(float),32,mode='reflect')
    F=np.fft.rfft2(base)
    for ang in [0,45,90,135]:
        for t in (0,3):
            if t==0 and ang!=0:continue
            images=[]
            for z in (0,3,-3):
                x=np.fft.irfft2(F*kernel(len(base),np.deg2rad(ang),t,z),s=base.shape)
                images.append(x[48:-48,48:-48])
            for binning in (1,2):
                for sigma in (0,8):
                    for rep in range(1 if sigma==0 else 3):
                        seq=[]
                        for k,img in enumerate(images):
                            rng=np.random.default_rng([823,VOLS.index(v),rep,k,binning])
                            field=img if binning==1 else cv2.resize(img,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
                            x=field+rng.standard_normal(field.shape)*sigma if sigma else field
                            weak,tr,strong=energies(x)
                            seq.append((weak,tr,strong))
                        for j in (1,2):
                            delta=np.subtract(seq[0],seq[j])
                            out.append(dict(volume=v,date=DATES[v],angle=ang,t=t,side=1 if j==1 else -1,binning=binning,sigma=sigma,rep=rep,
                                weak=delta[0],trace=delta[1],strong=delta[2]))
    return out
if __name__=='__main__':
    validate()
    save('controls.csv',limiting())
    with ProcessPoolExecutor(4)as pool: rows=[r for g in pool.map(trial,VOLS)for r in g]
    assert len(rows)==40*5*2*4*2
    save('injected.csv',rows)
    print(len(rows),'fixed texture contrasts')

