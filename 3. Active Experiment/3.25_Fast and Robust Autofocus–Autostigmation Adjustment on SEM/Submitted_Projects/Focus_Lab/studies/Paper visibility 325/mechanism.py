"""Evaluator-only perturbations on archived and new paper sites."""
from base import *
from unittest.mock import patch as replace
import pandas as pd
def generate(site):
    old.lockcheck()
    from locations import Field
    scene=old.Field(3,site) if site<2 else Field(3,site-2)
    t=scene.t
    t.st.mag=500000;t.st.contrast=50-scene.interval
    gain=.3/imaging.reference_level('AsB' if t.st.detector=='aBSD' else t.st.detector,t.st.volts*1e-3)
    orig=imaging._depth_blur
    records=[];geometry=[]
    def blur(raw,wd_true,wd_set,st,column,pixel_m,max_bins=10):
        proof.append(hashlib.sha256(raw.tobytes()).hexdigest())
        if flat:wd_true=np.full_like(wd_true,scene.wd,dtype=float)
        return orig(raw,wd_true,wd_set,st,column,pixel_m,max_bins)
    poses=list(itertools.product([-1,0,1],repeat=3))+[(z,0,0)for z in range(-5,6) if abs(z)>1]
    with replace.object(imaging,'_depth_blur',blur):
        for k,pos in enumerate(poses):
            z,x,y=pos
            proof=[]
            for flat in (False,True):
                seed=3700300+site*1000+k*20
                a,info=frame(t,scene.wd+3e-6*z,scene.sx+6*x,scene.sy+6*y,seed)
                assert info['stub']=='paper'
                ne=info['electrons_per_pixel']
                expected=info['_clean']/ne*gain
                y0=imaging._to8(expected,t.st)
                def record(b,label,rep):
                    q=local(b)
                    for key,(low,high)in q.items():
                        records.append(dict(site=site,flat=int(flat),z=z,x=x,y=y,source=label,rep=rep,window=key,low=low,high=high))
                record(expected,'clean',0)
                record(y0,'quantized',0)
                if pos==(0,0,0) and not flat:
                    depth=(info['_wd_true_m'].astype(float)-scene.wd)*1e6
                    for key in WINDOWS:
                        arr=patch(depth,key)
                        p05,p50,p95=np.percentile(arr,[5,50,95])
                        g=patch(expected,key)
                        noise=np.sqrt(.01**2+gain*float(g.mean())/ne) if ne<5e4 else .01
                        u,v,w=(patch(arr,key).mean() for arr in features(expected))
                        theta2=np.arctan2(2*v,u-w)
                        geometry.append(dict(site=site,window=key,p05=p05,median=p50,p95=p95,span=p95-p05,signal_sd=g.std(),noise_sd=noise,ratio=g.std()/noise,theta2=theta2))
                for rep in range(16):
                    rng=np.random.default_rng(seed+rep)
                    raw=rng.poisson(info['_clean']).astype('float32')/ne*gain if ne<5e4 else expected
                    raw=raw+rng.normal(0,.01,raw.shape).astype('float32')
                    delivered=imaging._to8(raw,t.st)
                    if rep==0:assert np.array_equal(delivered,a)
                    record(delivered,'frame',rep)
            assert len(proof)==2 and proof[0]==proof[1]
    return records,geometry
def report(df):
    rows=[]
    for group,g in df.groupby(['site','window','flat','source']):
        n=g[g[['z','x','y']].abs().sum(axis=1)<=1]
        q=n.pivot(index='rep',columns=['z','x','y'],values='low')
        center=q[0,0,0];other=q.drop(columns=[(0,0,0)])
        centered=other.rsub(center,axis=0)
        f=g[(g.x==0)&(g.y==0)].groupby('z').low.mean()
        peaks=[z for z in range(-4,5)if f[z]>max(f[z-1],f[z+1])]
        rows.append(dict(zip(['site','window','flat','source'],group),max_z=f.idxmax(),peaks=str(peaks),npeaks=len(peaks),
          prominence=(f.max()-f[0])/max(f[0],1e-20),margin=centered.mean().min()/max(f[0],1e-20),peak_rate=(centered.min(axis=1)>0).mean(),
          pair_rate=(centered.gt(0).to_numpy().mean()+.5*centered.eq(0).to_numpy().mean())))
    r=pd.DataFrame(rows)
    r.to_csv(D/'local_peaks.csv',index=False)
    print(r[r.window=='full'].round(4).to_string(index=False))
if __name__=='__main__':
    lockcheck()
    r=[];g=[]
    with ProcessPoolExecutor(3) as pool:
        for i,(t,h) in enumerate(pool.map(generate,range(10))):
            r+=t;g+=h;print('diagnostic site',i,flush=True)
    write('poses.csv',r);write('depth.csv',g)
    print(pd.DataFrame(g).query("window=='full'").round(4).to_string(index=False))
    report(pd.DataFrame(r))

