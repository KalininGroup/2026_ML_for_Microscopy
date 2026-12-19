"""Local fits in the image coordinate system. Covariance is a fit proxy, not an instrument precision limit."""
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import os,json,csv,hashlib
from concurrent.futures import ProcessPoolExecutor
w=Path(__file__).parent
repo=Path(os.environ['ASROOT'])
prior=repo/'uncertainty/transfer'
obs=repo/'reference-swap/results'
P=15.625
def d(x):return x[...,0,:]-x[...,1:,:].mean(-2)
def size(x):return np.linalg.norm(x,axis=-1)
def rows(path):
    with path.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def write(path,r):
    with path.open('w',newline='',encoding='utf8')as f:
        writer=csv.DictWriter(f,fieldnames=r[0].keys(),lineterminator='\n');writer.writeheader();writer.writerows(r)
def fit(im,points,r=6):
    # Simultaneous damped Gauss-Newton iterations for circular, constant-background peaks.
    loc=np.rint(points).astype(int).clip(r,np.array(im.shape[::-1])-r-1)
    yy,xx=np.mgrid[-r:r+1,-r:r+1].reshape(2,-1)
    y=im[loc[:,1,None]+yy,loc[:,0,None]+xx].astype(float)
    y=(y-y.min(1,keepdims=True))/np.maximum(np.ptp(y,axis=1,keepdims=True),1.e-12)
    z=np.column_stack([points-loc,np.ones(len(y)),np.full(len(y),.4*r),np.zeros(len(y))])
    for step in range(13):
        px,py,A,s,b=z.T[:,:,None]
        dx=xx-px;dy=yy-py
        R=(dx*dx+dy*dy)/s**2
        e=np.exp(-R/2)
        m=e*A
        resid=y-m-b
        J=np.stack([m*dx/s**2,m*dy/s**2,e,m*R/s,np.ones_like(e)],axis=2)
        JT=J.transpose(0,2,1);inv=np.linalg.inv(JT@J+1.e-7*np.eye(5))
        delta=(inv@(JT@resid[...,None]))[:,:,0]
        if step==12:break
        z+=np.clip(delta,-1.,1.)
        z[:,:2]=np.clip(z[:,:2],-r/2,r/2)
        z[:,2]=np.clip(z[:,2],.01,3.)
        z[:,3]=np.clip(z[:,3],.65,r)
    ok=(np.linalg.norm(z[:,:2],axis=1)<.47*r)&(z[:,3]>.66)&(z[:,3]<.91*r)&(z[:,2]>.1)&(np.abs(delta).max(1)<.01)
    var=(resid**2).sum(1)/(resid.shape[1]-5)*np.trace(inv[:,:2,:2],axis1=1,axis2=2)/2
    return loc+z[:,:2],var,ok
def stackfit(t):
    x=np.load(w.parent/'Pm-118/external/stack.npy',mmap_mode='r')[t]
    with np.load(prior/'reference.npz')as f:
        shift=f['shifts'][t];seed=f['pa'][:,:2]-shift;idx=f['ia']
    pos,var,ok=fit(x,seed)
    good=ok[idx].all(1)
    v=d(pos[idx])*P
    return v,good,np.sqrt((var[idx[:,0]]+var[idx[:,1:]].sum(1)/16)*P**2)
def prediction(t,ids):
    # Use the detector proposals only, without knowing which cells pass scoring.
    q=dict(np.load(prior/f'unet-{t}.npz'))
    ix=q['ix'];idx=q['filtered'][ix]
    z=q['v'][idx,:2]
    v=d(z)*P
    assert (idx>=0).all()
    # Find the closest eight valid cells that share no detected column.
    near=cKDTree(z[:,0]).query(z[:,0],k=48)[1]
    overlap=(idx[:,None,:,None]==idx[near][:,:,None,:]).any(axis=(2,3))
    assert ((~overlap).sum(1)>=8).all()
    use=near[np.arange(len(ix))[:,None],np.argsort(overlap,axis=1,kind='stable')[:,:8]]
    around=np.median(v[use],axis=1)
    far=np.roll(around,len(v)//2,axis=0)
    x=np.load(w.parent/'Pm-118/external/stack.npy',mmap_mode='r')[t]
    _,var,ok=fit(x,q['v'][:,:2])
    variance=(var[idx[:,0]]+var[idx[:,1:]].sum(1)/16)*P**2
    use_fit=ok[idx].all(1)
    scale=np.where(use_fit,np.sqrt(variance),np.median(np.sqrt(variance[use_fit])))
    # Isotropic 2D Gaussian radial 90th percentile. Estimate scale from current frame only.
    scale*=np.sqrt(2*np.log(10))
    take=[np.where(ix==i)[0].item()for i in ids]
    return np.column_stack([v,scale,use_fit,size(v-around),size(v-.5*around),size(v-far),q['full']])[take]
def main():
    out=w/'noise'
    out.mkdir(exist_ok=False)
    assert hashlib.sha256(np.load(w.parent/'Pm-118/external/stack.npy').tobytes()).hexdigest()==json.loads((prior/'sealed.json').read_bytes())['stack_hash']
    with ProcessPoolExecutor(max_workers=3)as pool:values=list(pool.map(stackfit,range(25)))
    vect=np.stack([x[0]for x in values]);good=np.stack([x[1]for x in values])
    np.savez_compressed(out/'fits.npz',v=vect,ok=good,sd=np.stack([x[2]for x in values]))
    cells=good.all(0);assert cells.sum()>=100
    v=vect[:,cells]
    law=[]
    for n in (1,2,3,5,10,12):
        # Adjacent windows contrasted with disjoint windows of alternating frames.
        for mode in ('adjacent','alternating'):
            for start in range(26-2*n):
                a=np.arange(start,start+2*n)
                l,r=(a[:n],a[n:])if mode=='adjacent' else (a[::2],a[1::2])
                diff=size(v[l].mean(0)-v[r].mean(0))
                law.append(dict(mode=mode,n=n,start=start,cells=int(cells.sum()),mse=np.mean(diff**2),median=np.median(diff),q90=np.quantile(diff,.9)))
    write(out/'windows.csv',law)
    print('all-frame fit cells',int(cells.sum()),'of 501')
    for mode in ['adjacent','alternating']:
        x=np.array([[np.mean([z[key]for z in law if z['mode']==mode and z['n']==n])for key in ['n','mse','q90']]for n in (1,2,3,5,10,12)])
        slope,floor=np.polyfit(1/x[:,0],x[:,1],1)
        print(mode,'MSE and q90 by N',x.round(2).tolist(),'slope floor fraction',round(slope,3),round(floor,3),round(floor/(slope/10+floor),3))
    old=rows(obs/'paired.csv')
    frames=[]
    for t in (0,5,10,15,20):
        sub=sorted([r for r in old if int(r['image'])==t],key=lambda r:int(r['cell']))
        assert len(sub)==493
        pred=prediction(t,[int(r['center'])for r in sub]);frames.append(pred)
        assert np.allclose(pred[:,[0,1,7,8]],[[float(r[k])for k in ('vx','vy','estimate','bound')]for r in sub],atol=1.e-7)
    pred=np.stack(frames)
    np.savez_compressed(out/'estimates.npz',pred=pred)
    print('valid propagated proxies',pred[:,:,3].sum())
if __name__=='__main__':main()
