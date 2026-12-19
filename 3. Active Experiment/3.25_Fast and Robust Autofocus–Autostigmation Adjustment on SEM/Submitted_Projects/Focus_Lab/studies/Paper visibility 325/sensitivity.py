"""Exploratory numerical sensitivity only. Same ten fields and nominal through-focus poses.
Compare native quantile bins with continuous interpolation between fixed depths.
No controller can see these images. Leave both native runs and the protocol unchanged."""
from locations import *
from unittest.mock import patch as replace
import pandas as pd
def scan(site):
    scene=old.Field(3,site) if site<2 else Field(3,site-2)
    t=scene.t
    t.st.mag=500000;t.st.contrast=50-scene.interval
    gain=.3/imaging.reference_level('AsB' if t.st.detector=='aBSD' else t.st.detector,t.st.volts*1e-3)
    orig=imaging._depth_blur
    records=[]
    def blur(raw,wd_true,wd_set,st,column,pixel_m,max_bins=10):
        native=orig(raw,wd_true,wd_set,st,column,pixel_m,max_bins)
        lo,hi=np.percentile(wd_true,[.5,99.5])
        assert hi>lo
        def value(depth):
            su,sv,ang,*_=column.psf(st,wd_set-depth)
            return imaging.blur_ellipse(raw,su/pixel_m,sv/pixel_m,ang)
        series=[value(d)for d in np.linspace(lo,hi,33)]
        def score(arr):
            return local(gain*np.maximum(arr,0))['full'][0]
        def interpolated(k):
            block=np.stack(series[::32//k])
            d=(np.clip((wd_true-lo)/(hi-lo),0.,1.)*k).astype(float)
            left=np.minimum(d.astype(int),k-1)
            y,x=np.indices(d.shape)
            return score(block[left,y,x]*(left+1-d)+block[left+1,y,x]*(d-left))
        records.append(dict(site=site,z=z,native=score(native),linear16=interpolated(16),linear32=interpolated(32)))
        return native
    with replace.object(imaging,'_depth_blur',blur):
        for z in range(-5,6):
            frame(t,scene.wd+3e-6*z,scene.sx,scene.sy,3700300+site*1000)
    return records
if __name__=='__main__':
    lockcheck()
    with ProcessPoolExecutor(2) as pool:
        rows=[r for group in pool.map(scan,range(10))for r in group]
    df=pd.DataFrame(rows)
    g=pd.read_csv(D/'poses.csv')
    g=g[(g.source=='clean')&(g.flat==0)&(g.window=='full')&(g.x==0)&(g.y==0)]
    matched=df.merge(g,on=['site','z'],validate='one_to_one')
    assert len(matched)==110
    np.testing.assert_allclose(matched.native,matched.low,atol=1e-10,rtol=1e-4)
    write('sensitivity.csv',rows)
    print(df.set_index('z').groupby('site')[['native','linear16','linear32']].idxmax())

