import os, time
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
import candidate

def validate(data):
    before = data.copy()
    p,m,extra = candidate.analyze(data)
    assert np.array_equal(data,before)
    assert p.shape == (len(data),m.shape[1],2) and m.shape == p.shape[:2]
    assert p.dtype.kind=='f' and m.dtype.kind=='b'
    assert np.isfinite(p[m]).all() and ((0<=p[m])&(p[m]<256)).all()
    assert np.isnan(p[~m]).all()
    return p,m,extra

def generate(n,k,seed,mode):
    rng=np.random.default_rng(seed)
    y,x=np.mgrid[:256,:256]
    bg=cv2.GaussianBlur(rng.normal(size=y.shape),(0,0),1.5)
    anchors=[]
    for j in range(k):
        for _ in range(500):
            pt=rng.uniform(45,211,2)
            if all(np.linalg.norm(pt-a)>36 for a in anchors):
                anchors.append(pt)
                break
    anchors=np.array(anchors).reshape(k,2)
    positions=[]; images=[]
    sigma=rng.uniform(2.3,5.6,k)
    for t in range(n):
        shift=np.array([.5*t,3*np.sin(t*.4)])
        if mode in ('jump','texture') and t>=n//2:
            shift+=np.array([-9,7])
        loc=anchors+shift+rng.normal(0,.35,(k,2))
        if mode=='gaps':
            if n//3<=t<n//3+6: loc[0]=np.nan
            if t%5==1: loc[1]=np.nan
            if t<6: loc[2]=np.nan
        f=rng.normal(size=y.shape)*.32+rng.normal(size=(1,256))*.55
        if mode=='texture':
            f+=cv2.warpAffine(bg,np.array([[1.,0.,shift[1]],[0.,1.,shift[0]]]),(256,256))*2.4
        if mode=='artifact':
            f[:,80:86]+=3
            f[160:165,:]-=4
            f[60,90]+=40
        if mode=='decoy' and t in (8,9):
            c,d=loc[0]+[11,0]
            f+=5*np.exp(-((y-c)**2+(x-d)**2)/24)
        for j,(c,d) in enumerate(loc):
            if np.isfinite(c):
                amp=(1 if t//2<n//4 else -1)*(-1)**j*(1.9+.3*np.sin(t))
                f+=amp*np.exp(-((y-c)**2+(x-d)**2)/(2*sigma[j]**2))
        positions.append(loc)
        images.append(f)
    return np.array(images),np.array(positions)

def test(seed,strict=True):
    for mode,n,k in [('flat',8,0),('noise',18,0),('artifact',12,0),('short',2,1),('single',20,1),('gaps',32,4),('decoy',18,2),('jump',20,3),('texture',20,3)]:
        data,truth=generate(n,k,seed,mode)
        if mode=='flat': data.fill(2.3)
        p,m,e=validate(data)
        visible=np.isfinite(truth[:,:,0])
        distance=np.linalg.norm(p[:,:,None,:]-truth[:,None,:,:],axis=3)
        count=(distance<=4).sum(axis=0)
        i,j=linear_sum_assignment(-count)
        good=int(count[i,j].sum())
        false=int(m.sum()-good)
        med=np.nanmedian(distance[:,i,j]) if len(i) else -1
        print(seed,mode,'K',m.shape[1],'within4',good,'/',visible.sum(),'extra',false,'med',round(med,3),'drift',sum(a[-1] for a in e['drift']))
        if strict:
            if mode=='jump':
                assert not (m[:n//2].any(0)&m[n//2:].any(0)).any()
            else:
                assert m.shape[1]==k and good>=.92*visible.sum() and false<=1
    for b in (0,1,7):
        p,m=candidate.predict(np.zeros((2*b,256,256)))
        assert m.shape==(2*b,0) and p.shape==(2*b,0,2)

def real():
    data=np.load(Path(os.environ['PRIOR'])/'trace.npy')
    start=time.monotonic()
    p,m,e=validate(data)
    print('first-field',p.shape,'observed',m.sum(0),'pairs',(m[::2]&m[1::2]).sum(0),'drift',sum(a[-1] for a in e['drift']),'sec',round(time.monotonic()-start,2))
    for k in range(m.shape[1]):
        print(k,np.nanmedian(p[:,k],axis=0),''.join('+' if v else '.' for v in m[:,k]))
    p2,m2=candidate.predict(data.astype(float))
    assert np.allclose(p2,p,equal_nan=True) and np.array_equal(m,m2)

if __name__=='__main__':
    import sys
    real()
    for s in (241,407):
        test(s,'--explore' not in sys.argv)
