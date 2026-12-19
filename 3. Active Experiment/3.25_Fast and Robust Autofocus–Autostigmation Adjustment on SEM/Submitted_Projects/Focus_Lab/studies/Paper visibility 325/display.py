"""Follow-up to the quantized vs clean margin reversal. Separate clipping from rounding."""
from locations import *
import pandas as pd
def sweep(site):
    scene=old.Field(3,site) if site<2 else Field(3,site-2)
    t=scene.t
    t.st.mag=500000;t.st.contrast=50-scene.interval
    gain=.3/imaging.reference_level('AsB' if t.st.detector=='aBSD' else t.st.detector,t.st.volts*1e-3)
    records=[]
    for k,pos in enumerate(itertools.product([-1,0,1],repeat=3)):
        if sum(map(abs,pos))>1:continue
        z,x,y=pos
        _,info=frame(t,scene.wd+3e-6*z,scene.sx+6*x,scene.sy+6*y,3700300+site*1000+k*20)
        expected=info['_clean']/info['electrons_per_pixel']*gain
        raw=0.5+(expected-.4)*.5*1.2
        clipped=np.clip(raw,0.,1.)
        frame8=imaging._to8(expected,t.st)
        assert np.array_equal((clipped*255+.5).astype('uint8'),frame8)
        records.append(dict(site=site,z=z,x=x,y=y,clip_fraction=(raw!=clipped).mean(),clean=local(expected)['full'][0],
                clipped=local(clipped)['full'][0],quantized=local(frame8)['full'][0]))
    return records
if __name__=='__main__':
    lockcheck()
    df=pd.DataFrame([r for site in range(10) for r in sweep(site)])
    g=pd.read_csv(D/'poses.csv')
    g=g[(g.flat==0)&(g.window=='full')&(g.source!='frame')&(g[['z','x','y']].abs().sum(axis=1)<=1)]
    for q in ['clean','quantized']:
        h=df.merge(g[g.source==q],on=['site','z','x','y'],validate='one_to_one')
        assert len(h)==70
        np.testing.assert_allclose(h[q],h.low,atol=1e-11,rtol=1e-5)
    df.to_csv(D/'display.csv',index=False)
    m=[]
    for site,b in df.groupby('site'):
        c=b.iloc[3]
        assert c.x==c.y==c.z==0
        m.append(dict(site=site,clip=c.clip_fraction,**{q:1-b.drop(c.name)[q].max()/c[q] for q in ['clean','clipped','quantized']}))
    print(pd.DataFrame(m).round(5).to_string(index=False))
    pd.DataFrame(m).to_csv(D/'display_margin.csv',index=False)

